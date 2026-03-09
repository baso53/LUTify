#!/usr/bin/env python3
"""
Generate an identity 8-bit HALD CLUT TIFF with an embedded ICC profile
for Rec.709 primaries + Rec.709 OETF.

Default output:
    identity_hald_level8_rec709.tiff

Requirements:
    pip install pillow numpy

Notes:
- "HALD level" defaults to 8, which produces a 512x512 image.
- The ICC profile is generated in this script; no external .icc file is used.
- The profile is a matrix/TRC RGB display profile:
    primaries: Rec.709
    white:     D65 (chromatically adapted to D50 for ICC PCS)
    TRC:       sampled inverse of the Rec.709 OETF
"""

from __future__ import annotations

import argparse
import struct
from datetime import datetime, timezone

import numpy as np
from PIL import Image


# ----------------------------
# ICC helpers
# ----------------------------

def s15fixed16(value: float) -> int:
    return int(round(value * 65536.0))


def u16(value: int) -> bytes:
    return struct.pack(">H", value)


def u32(value: int) -> bytes:
    return struct.pack(">I", value)


def sig4(s: str) -> bytes:
    if len(s) != 4:
        raise ValueError(f"ICC signature must be 4 chars, got {s!r}")
    return s.encode("ascii")


def pad4(data: bytes) -> bytes:
    return data + (b"\x00" * ((4 - (len(data) % 4)) % 4))


def xyz_number(x: float, y: float, z: float) -> bytes:
    return struct.pack(">iii", s15fixed16(x), s15fixed16(y), s15fixed16(z))


def make_desc_tag(text: str) -> bytes:
    """
    ICC descType (legacy, but broadly accepted).
    """
    ascii_bytes = text.encode("ascii", "replace") + b"\x00"
    payload = (
        sig4("desc") +
        b"\x00\x00\x00\x00" +
        u32(len(ascii_bytes)) +
        ascii_bytes +
        u32(0) +          # Unicode language code
        u32(0) +          # Unicode count
        u16(0) +          # ScriptCode
        u8_bytes(67)      # Mac string placeholder
    )
    return pad4(payload)


def u8_bytes(n: int) -> bytes:
    return b"\x00" * n


def make_text_tag(text: str) -> bytes:
    """
    ICC textType.
    """
    payload = sig4("text") + b"\x00\x00\x00\x00" + text.encode("ascii", "replace") + b"\x00"
    return pad4(payload)


def make_xyz_tag(xyz_values: list[tuple[float, float, float]]) -> bytes:
    payload = sig4("XYZ ") + b"\x00\x00\x00\x00"
    for x, y, z in xyz_values:
        payload += xyz_number(x, y, z)
    return pad4(payload)


def make_curve_tag_from_u16(values: np.ndarray) -> bytes:
    """
    ICC curveType with sampled 16-bit entries.
    """
    values = np.asarray(values, dtype=np.uint16)
    payload = sig4("curv") + b"\x00\x00\x00\x00" + u32(values.size) + values.astype(">u2").tobytes()
    return pad4(payload)


def build_icc_profile_rec709() -> bytes:
    """
    Build a minimal ICC v4 RGB display profile:
      - Rec.709 primaries
      - D65 source white, adapted to D50 PCS
      - sampled TRC implementing inverse Rec.709 OETF
    """

    # Rec.709 / sRGB primaries
    xr, yr = 0.64, 0.33
    xg, yg = 0.30, 0.60
    xb, yb = 0.15, 0.06
    xw, yw = 0.3127, 0.3290  # D65

    def xy_to_xyz(x: float, y: float) -> np.ndarray:
        return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)

    # RGB -> XYZ matrix at D65
    Xr, Yr, Zr = xy_to_xyz(xr, yr)
    Xg, Yg, Zg = xy_to_xyz(xg, yg)
    Xb, Yb, Zb = xy_to_xyz(xb, yb)
    M = np.array([[Xr, Xg, Xb],
                  [Yr, Yg, Yb],
                  [Zr, Zg, Zb]], dtype=np.float64)

    white_d65 = xy_to_xyz(xw, yw)
    S = np.linalg.solve(M, white_d65)
    M_rgb_to_xyz_d65 = M * S  # columns scaled by channel factors

    # Bradford adaptation D65 -> D50
    d65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    d50 = np.array([0.96422, 1.00000, 0.82521], dtype=np.float64)
    bradford = np.array([
        [ 0.8951,  0.2664, -0.1614],
        [-0.7502,  1.7135,  0.0367],
        [ 0.0389, -0.0685,  1.0296],
    ], dtype=np.float64)
    bradford_inv = np.linalg.inv(bradford)
    src_lms = bradford @ d65
    dst_lms = bradford @ d50
    adapt = bradford_inv @ np.diag(dst_lms / src_lms) @ bradford

    M_rgb_to_xyz_d50 = adapt @ M_rgb_to_xyz_d65

    # Channel colorants for rXYZ/gXYZ/bXYZ
    rXYZ = tuple(M_rgb_to_xyz_d50[:, 0].tolist())
    gXYZ = tuple(M_rgb_to_xyz_d50[:, 1].tolist())
    bXYZ = tuple(M_rgb_to_xyz_d50[:, 2].tolist())

    # mediaWhitePoint must be D50 in ICC
    wtpt = (0.96422, 1.0, 0.82521)

    # chromatic adaptation matrix tag
    chad = tuple(adapt.reshape(-1).tolist())

    # Build sampled inverse Rec.709 OETF as curveType
    # ICC shaper curves linearize device values, so this is encoded -> linear.
    n = 4096
    encoded = np.linspace(0.0, 1.0, n, dtype=np.float64)
    linear = np.where(
        encoded < 0.081,
        encoded / 4.5,
        np.power((encoded + 0.099) / 1.099, 1.0 / 0.45),
    )
    linear = np.clip(np.round(linear * 65535.0), 0, 65535).astype(np.uint16)

    tags: list[tuple[bytes, bytes]] = [
        (sig4("desc"), make_desc_tag("Rec.709 + Rec.709 OETF")),
        (sig4("cprt"), make_text_tag("Generated by Python")),
        (sig4("wtpt"), make_xyz_tag([wtpt])),
        (sig4("chad"), make_s15fixed16_array_tag("sf32", chad)),
        (sig4("rXYZ"), make_xyz_tag([rXYZ])),
        (sig4("gXYZ"), make_xyz_tag([gXYZ])),
        (sig4("bXYZ"), make_xyz_tag([bXYZ])),
        (sig4("rTRC"), make_curve_tag_from_u16(linear)),
        (sig4("gTRC"), make_curve_tag_from_u16(linear)),
        (sig4("bTRC"), make_curve_tag_from_u16(linear)),
    ]

    # ICC header
    now = datetime.now(timezone.utc)
    dt = struct.pack(
        ">6H",
        now.year, now.month, now.day,
        now.hour, now.minute, now.second
    )

    tag_count = len(tags)
    tag_table_size = 4 + tag_count * 12
    data_offset = 128 + tag_table_size

    tag_entries = []
    tag_data = b""
    offset = data_offset

    for signature, data in tags:
        tag_entries.append((signature, offset, len(data)))
        tag_data += data
        offset += len(data)

    profile_size = 128 + tag_table_size + len(tag_data)

    header = b"".join([
        u32(profile_size),          # profile size
        sig4("pyAI"),               # preferred CMM
        u32(0x04300000),            # version 4.3.0.0
        sig4("mntr"),               # display profile
        sig4("RGB "),               # data colour space
        sig4("XYZ "),               # PCS
        dt,                         # creation date/time
        sig4("acsp"),               # magic
        sig4("APPL"),               # platform
        u32(0),                     # flags
        u32(0),                     # manufacturer
        u32(0),                     # model
        b"\x00" * 8,                # attributes
        u32(0),                     # perceptual intent
        xyz_number(0.96422, 1.0, 0.82521),  # D50 illuminant
        sig4("pyAI"),               # creator
        b"\x00" * 16,               # profile ID
        b"\x00" * 28,               # reserved
    ])
    assert len(header) == 128

    tag_table = u32(tag_count)
    for signature, tag_offset, tag_len in tag_entries:
        tag_table += signature + u32(tag_offset) + u32(tag_len)

    return header + tag_table + tag_data


def make_s15fixed16_array_tag(type_sig: str, values: tuple[float, ...]) -> bytes:
    """
    sf32Type tag for CHAD.
    """
    if type_sig != "sf32":
        raise ValueError("Only sf32 supported here")
    payload = sig4("sf32") + b"\x00\x00\x00\x00"
    for v in values:
        payload += struct.pack(">i", s15fixed16(v))
    return pad4(payload)


# ----------------------------
# HALD generation
# ----------------------------

def make_identity_hald(level: int) -> np.ndarray:
    """
    Generate an identity HALD CLUT image.

    HALD level L:
      cube side = L^2
      image side = L^3
    """
    if level < 2:
        raise ValueError("HALD level must be >= 2")

    cube = level * level
    side = level * level * level

    y, x = np.mgrid[0:side, 0:side]

    r = x % cube
    g = y % cube
    b = (x // cube) + level * (y // cube)

    if b.max() != cube - 1:
        raise RuntimeError("Unexpected HALD indexing bug")

    scale = 255.0 / (cube - 1)
    img = np.stack([
        np.round(r * scale),
        np.round(g * scale),
        np.round(b * scale),
    ], axis=-1).astype(np.uint8)

    return img


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an identity 8-bit HALD CLUT TIFF with embedded Rec.709 ICC profile."
    )
    parser.add_argument(
        "-l", "--level",
        type=int,
        default=8,
        help="HALD level (default: 8). Level 8 => 512x512 image."
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output TIFF filename"
    )
    parser.add_argument(
        "--compression",
        default="tiff_lzw",
        choices=["raw", "tiff_lzw", "tiff_adobe_deflate"],
        help="TIFF compression (default: tiff_lzw)"
    )
    args = parser.parse_args()

    out = args.output or f"identity_hald_level{args.level}_rec709.tiff"

    hald = make_identity_hald(args.level)
    icc = build_icc_profile_rec709()

    im = Image.fromarray(hald, mode="RGB")
    save_kwargs = {"icc_profile": icc}
    if args.compression != "raw":
        save_kwargs["compression"] = args.compression

    im.save(out, format="TIFF", **save_kwargs)

    print(f"Wrote: {out}")
    print(f"Size: {im.size[0]}x{im.size[1]}")
    print("Embedded ICC: Rec.709 primaries + Rec.709 OETF")


if __name__ == "__main__":
    main()
