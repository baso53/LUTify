import argparse
import os
import re

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image
except ImportError:
    Image = None


parser = argparse.ArgumentParser(
    description="Useful script to resize, combine LUTs, or convert your HALD images to CUBE format and vice versa"
)

parser.add_argument("--input", "-i", help="set input image or CUBE file", type=str, default="")
parser.add_argument("--combine", "-c", help="set 2nd LUT to combine with input", type=str, default="")
parser.add_argument("--mixer", "-x", help="optional: mix amount from lut1(0) to lut2(100)", type=int, default=50)
parser.add_argument("--preserve", "-p", help="optional: preserve max size when combining LUTs", action="store_true")
parser.add_argument("--output", "-o", help="set output image or CUBE file", type=str, default="")
parser.add_argument("--format", "-f", help='output: choose type of HALD between "hald" and "square"', choices=["hald", "square"])
parser.add_argument("--identity", "-id", help="optional: generate an identity HALD", action="store_true")
parser.add_argument("--size", "-s", help="optional: override default output size", type=int)
parser.add_argument("--method", "-m", help='optional: method of interpolation between "tetrahedral" and "nearest"', choices=["nearest", "tetrahedral"], default="tetrahedral")
parser.add_argument("--rows", "-r", help="optional: number of rows for square format", type=int, default=0)
parser.add_argument("--flip", "-ud", help="optional: flip upside down RGB values", action="store_true")
parser.add_argument("--png-depth", help='optional: PNG output depth between "auto", "8", and "16"', choices=["auto", "8", "16"], default="auto")

args = parser.parse_args()

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
CUBE_EXTS = (".cube",)


def clamp01(array):
    return np.clip(array, 0.0, 1.0)


def ensure_lut_shape(array, lut_size):
    array = np.asarray(array)
    if array.ndim == 4:
        expected = (lut_size, lut_size, lut_size, 3)
        if array.shape != expected:
            raise ValueError(f"Expected LUT shape {expected}, got {array.shape}")
        return array
    if array.ndim == 1 and array.size == lut_size ** 3 * 3:
        return array.reshape(lut_size, lut_size, lut_size, 3)
    raise ValueError("LUT array must be either flat or shaped as (size, size, size, 3)")


def normalize_raster(array):
    array = np.asarray(array)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        if info.max <= 255:
            return array.astype(np.float64) / 255.0, 8
        return array.astype(np.float64) / float(info.max), 16
    if np.issubdtype(array.dtype, np.floating):
        return clamp01(array.astype(np.float64)), 16
    raise ValueError(f"Unsupported raster dtype: {array.dtype}")


def quantize_raster(array, bit_depth):
    array = clamp01(np.asarray(array, dtype=np.float64))
    if bit_depth == 16:
        return np.rint(array * 65535.0).astype(np.uint16)
    return np.rint(array * 255.0).astype(np.uint8)


def load_raster(path):
    ext = os.path.splitext(path)[1].lower()

    if cv2 is not None:
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)

        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

        normalized, bit_depth = normalize_raster(image)
        if ext == ".png" and bit_depth not in (8, 16):
            raise ValueError("Only 8-bit and 16-bit PNGs are supported")
        return normalized, bit_depth

    if Image is None:
        raise RuntimeError("Reading images requires Pillow or OpenCV")

    image = Image.open(path).convert("RGB")
    array = np.array(image, dtype=np.uint8)
    normalized, bit_depth = normalize_raster(array)
    return normalized, bit_depth


def save_raster(path, array, bit_depth):
    ext = os.path.splitext(path)[1].lower()
    array = quantize_raster(array, 16 if bit_depth == 16 else 8)

    if cv2 is not None:
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Output image must have shape (height, width, 3)")
        bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        params = []
        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, 100]
        ok = cv2.imwrite(path, bgr, params)
        if not ok:
            raise ValueError(f"Failed to save image: {path}")
        return

    if Image is None:
        raise RuntimeError("Writing images requires Pillow or OpenCV")

    if array.dtype == np.uint16 and ext == ".png":
        raise RuntimeError("16-bit RGB PNG output requires OpenCV (opencv-python)")
    Image.fromarray(array).save(path, quality=100)


def parse_title_from_path(path):
    return os.path.splitext(os.path.basename(path))[0]


def load_cube(path):
    title = parse_title_from_path(path)
    lut_size = None
    values = []

    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            upper = line.upper()
            if upper.startswith("TITLE"):
                match = re.match(r'''TITLE\s+["']?(.*?)["']?\s*$''', line, re.IGNORECASE)
                if match and match.group(1):
                    title = match.group(1)
                continue

            if upper.startswith("LUT_3D_SIZE"):
                parts = line.split()
                if len(parts) >= 2:
                    lut_size = int(parts[-1])
                continue

            if upper.startswith("DOMAIN_MIN") or upper.startswith("DOMAIN_MAX") or upper.startswith("LUT_1D_SIZE"):
                continue

            parts = line.replace(",", " ").split()
            if len(parts) < 3:
                continue

            try:
                values.extend(float(part) for part in parts[:3])
            except ValueError:
                continue

    if lut_size is None:
        raise ValueError("CUBE file is missing LUT_3D_SIZE")

    values = np.array(values, dtype=np.float64)
    expected_values = lut_size ** 3 * 3
    if values.size != expected_values:
        raise ValueError(f"CUBE data length mismatch: expected {expected_values} values, got {values.size}")

    return ensure_lut_shape(values, lut_size), lut_size, title


def save_cube(path, lut, lut_size, title):
    lut = ensure_lut_shape(lut, lut_size)
    lut = clamp01(lut)
    header = (
        f'TITLE "{title}"\n'
        "DOMAIN_MIN 0 0 0\n"
        "DOMAIN_MAX 1 1 1\n"
        f"LUT_3D_SIZE {lut_size}"
    )
    np.savetxt(path, lut.reshape((-1, 3)), fmt="%.9f", header=header, comments="")


def identity(hald_level):
    lut_size = hald_level ** 2
    values = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    blue, green, red = np.meshgrid(values, values, values, indexing="ij")
    return np.stack((red, green, blue), axis=-1)


def detect_hald_or_square(image, hald_level):
    if image.shape[0] > hald_level and image[0, 0, 1] < image[hald_level - 1, 0, 1] > image[hald_level, 0, 1]:
        return "hald"
    return "square"


def square_unwrap(array, hald_level):
    lut_size = hald_level ** 2
    lut = np.empty((lut_size, lut_size, lut_size, 3), dtype=array.dtype)
    cube_index = 0
    for y in range(array.shape[0]):
        for x in range(array.shape[1]):
            i_r = cube_index % lut_size
            i_g = y % lut_size
            i_b = int(x / lut_size) + (int(y / lut_size) * int(array.shape[0] / lut_size))
            lut[i_b, i_g, i_r] = array[y, x]
            cube_index += 1
    return lut


def wrapper(standard, array, hald_level, rows=0, flip=False):
    lut_size = hald_level ** 2
    array = ensure_lut_shape(array, lut_size)

    if standard == "hald":
        image = array.reshape(hald_level ** 3, hald_level ** 3, 3)
    else:
        row_count = hald_level
        if 0 < rows < hald_level and hald_level % rows == 0:
            row_count = rows
        image = array.reshape((row_count, int(lut_size / row_count + 0.5), lut_size, lut_size, 3))
        image = np.concatenate([np.concatenate(image[row], axis=1) for row in range(row_count)])

    return np.flipud(image) if flip else image


def coord_bounds(value, max_index):
    lower = min(max(int(value), 0), max_index)
    upper = min(lower + 1, max_index)
    frac = float(value) - lower
    return lower, upper, frac


def sample_nearest_from_coords(lut, c0, c1, c2):
    max_index = lut.shape[0] - 1

    l0, u0, _f0 = coord_bounds(c0, max_index)
    l1, u1, _f1 = coord_bounds(c1, max_index)
    l2, u2, _f2 = coord_bounds(c2, max_index)

    i0 = u0 if (u0 - c0) < (c0 - l0) else l0
    i1 = u1 if (u1 - c1) < (c1 - l1) else l1
    i2 = u2 if (u2 - c2) < (c2 - l2) else l2
    return lut[i0, i1, i2]


def sample_tetrahedral_from_coords(lut, c0, c1, c2):
    max_index = lut.shape[0] - 1

    l0, u0, f0 = coord_bounds(c0, max_index)
    l1, u1, f1 = coord_bounds(c1, max_index)
    l2, u2, f2 = coord_bounds(c2, max_index)

    if f1 >= f2 >= f0:
        return (1 - f1) * lut[l0, l1, l2] + (f1 - f2) * lut[l0, u1, l2] + (f2 - f0) * lut[l0, u1, u2] + f0 * lut[u0, u1, u2]
    if f2 > f0 > f1:
        return (1 - f2) * lut[l0, l1, l2] + (f2 - f0) * lut[l0, l1, u2] + (f0 - f1) * lut[u0, l1, u2] + f1 * lut[u0, u1, u2]
    if f2 > f1 >= f0:
        return (1 - f2) * lut[l0, l1, l2] + (f2 - f1) * lut[l0, l1, u2] + (f1 - f0) * lut[l0, u1, u2] + f0 * lut[u0, u1, u2]
    if f0 >= f1 > f2:
        return (1 - f0) * lut[l0, l1, l2] + (f0 - f1) * lut[u0, l1, l2] + (f1 - f2) * lut[u0, u1, l2] + f2 * lut[u0, u1, u2]
    if f1 > f0 >= f2:
        return (1 - f1) * lut[l0, l1, l2] + (f1 - f0) * lut[l0, u1, l2] + (f0 - f2) * lut[u0, u1, l2] + f2 * lut[u0, u1, u2]
    return (1 - f0) * lut[l0, l1, l2] + (f0 - f2) * lut[u0, l1, l2] + (f2 - f1) * lut[u0, l1, u2] + f1 * lut[u0, u1, u2]


def array_resize(array, lut_size, new_lut_size, method):
    array = ensure_lut_shape(array, lut_size)

    if new_lut_size == lut_size:
        return array.copy()

    if new_lut_size < 2:
        raise ValueError("LUT size must be at least 2")

    resized = np.empty((new_lut_size, new_lut_size, new_lut_size, 3), dtype=np.float64)
    ratio = float(lut_size - 1) / float(new_lut_size - 1)
    sampler = sample_tetrahedral_from_coords if method == "tetrahedral" else sample_nearest_from_coords

    for c0 in range(new_lut_size):
        src0 = c0 * ratio
        for c1 in range(new_lut_size):
            src1 = c1 * ratio
            for c2 in range(new_lut_size):
                src2 = c2 * ratio
                resized[c0, c1, c2] = sampler(array, src0, src1, src2)

    return clamp01(resized)


def blend_with_identity(lut, alpha):
    lut = lut.copy()
    lut_size = lut.shape[0]
    scale = lut_size - 1.0

    for blue in range(lut_size):
        blue_identity = blue / scale
        for green in range(lut_size):
            green_identity = green / scale
            for red in range(lut_size):
                red_identity = red / scale
                lut[blue, green, red, 0] = (1 - alpha) * lut[blue, green, red, 0] + alpha * red_identity
                lut[blue, green, red, 1] = (1 - alpha) * lut[blue, green, red, 1] + alpha * green_identity
                lut[blue, green, red, 2] = (1 - alpha) * lut[blue, green, red, 2] + alpha * blue_identity

    return clamp01(lut)


def combine(lut1, lut2, lut_size, mixer):
    lut1 = ensure_lut_shape(lut1, lut_size).astype(np.float64, copy=True)
    lut2 = ensure_lut_shape(lut2, lut_size).astype(np.float64, copy=True)

    alpha = (np.clip(mixer / 100.0, 0.0, 1.0) - 0.5) * 2.0

    if alpha < 0:
        lut2 = blend_with_identity(lut2, -alpha)
    elif alpha > 0:
        lut1 = blend_with_identity(lut1, alpha)

    combined = np.empty_like(lut1)
    scale = lut_size - 1.0
    sampler = sample_tetrahedral_from_coords

    for blue in range(lut_size):
        for green in range(lut_size):
            for red in range(lut_size):
                rgb = lut1[blue, green, red]
                src_blue = rgb[2] * scale
                src_green = rgb[1] * scale
                src_red = rgb[0] * scale
                combined[blue, green, red] = sampler(lut2, src_blue, src_green, src_red)

    return clamp01(combined)


def luts_combine(lut1, lut2, lut_size, mixer):
    lut1 = ensure_lut_shape(lut1, lut_size).astype(np.float64, copy=False)
    lut2 = ensure_lut_shape(lut2, lut_size).astype(np.float64, copy=False)
    return combine(lut1, lut2, lut_size, mixer)


def choose_png_output_depth(requested_depth, source_depth):
    if requested_depth == "16":
        return 16
    if requested_depth == "8":
        return 8
    return 16 if source_depth == 16 else 8


def load_input_lut(path, allow_flip_toggle=False):
    ext = os.path.splitext(path)[1].lower()
    title = parse_title_from_path(path)

    if ext in CUBE_EXTS:
        lut, lut_size, title = load_cube(path)
        hald_level = int(round(lut_size ** 0.5))
        guessed_format = None
        raster_bit_depth = None
        return lut, lut_size, hald_level, guessed_format, title, raster_bit_depth

    if ext not in IMAGE_EXTS:
        raise ValueError("Unsupported input format")

    image, raster_bit_depth = load_raster(path)
    hald_level = int(round((image.shape[0] * image.shape[1]) ** (1.0 / 6.0)))
    lut_size = hald_level ** 2

    if image[0, 0, 1] > image[hald_level - 1, 0, 1]:
        image = np.flipud(image)
        if allow_flip_toggle:
            args.flip = not args.flip

    guessed_format = detect_hald_or_square(image, hald_level)
    if guessed_format == "square":
        image = square_unwrap(image, hald_level)
    else:
        image = image.reshape(lut_size, lut_size, lut_size, 3)

    return image, lut_size, hald_level, guessed_format, title, raster_bit_depth


def save_identity():
    hald_level = args.size if args.size else 8
    standard = args.format if args.format else "hald"
    lut = identity(hald_level)
    image = wrapper(standard, lut, hald_level, rows=args.rows, flip=args.flip)
    output_depth = choose_png_output_depth(args.png_depth, None)
    save_raster(f"Identity_{standard}.png", image, output_depth)


if args.identity:
    save_identity()


if args.input.lower().endswith(CUBE_EXTS + IMAGE_EXTS) and args.output.lower().endswith(CUBE_EXTS + IMAGE_EXTS):
    try:
        o_array, lut_size, hald_level, guess_format, title, source_bit_depth = load_input_lut(args.input, allow_flip_toggle=True)

        if args.combine.lower().endswith(CUBE_EXTS + IMAGE_EXTS):
            o_array2, lut_size2, hald_level2, _guess_format2, title2, source_bit_depth2 = load_input_lut(args.combine, allow_flip_toggle=False)

            if lut_size != lut_size2:
                resize_first = bool(lut_size < lut_size2 and args.preserve) ^ bool(lut_size > lut_size2 and not args.preserve)
                if resize_first:
                    o_array = array_resize(o_array, lut_size, lut_size2, args.method)
                    lut_size = lut_size2
                    hald_level = hald_level2
                else:
                    o_array2 = array_resize(o_array2, lut_size2, lut_size, args.method)

            o_array = luts_combine(o_array, o_array2, lut_size, args.mixer)
            title = f"LUTs combined {title} and {title2}"
            if source_bit_depth is None:
                source_bit_depth = source_bit_depth2

        if args.output.lower().endswith(CUBE_EXTS):
            if args.size:
                if args.size > 3 and args.size != lut_size:
                    o_array = array_resize(o_array, lut_size, args.size, args.method)
                    lut_size = args.size
            save_cube(args.output, o_array, lut_size, title)

        else:
            ext = os.path.splitext(args.output)[1].lower()
            to_resize = False

            if args.input.lower().endswith(CUBE_EXTS):
                standard = "hald"
                to_resize = int(round(lut_size ** 0.5)) ** 2 != lut_size
            else:
                standard = "square" if guess_format == "square" else "hald"

            if args.format:
                standard = args.format

            if args.size or to_resize:
                if args.size and args.size > 1 and args.size != hald_level:
                    hald_level = args.size
                    o_array = array_resize(o_array, lut_size, hald_level ** 2, args.method)
                    lut_size = hald_level ** 2
                elif to_resize:
                    o_array = array_resize(o_array, lut_size, hald_level ** 2, args.method)
                    lut_size = hald_level ** 2

            output_image = wrapper(standard, o_array, hald_level, rows=args.rows, flip=args.flip)
            output_name = os.path.basename(args.output)
            output_dir = os.path.dirname(args.output)
            output_path = os.path.join(output_dir, f"{standard}_{output_name}")

            if ext == ".png":
                output_depth = choose_png_output_depth(args.png_depth, source_bit_depth)
            else:
                output_depth = 8

            save_raster(output_path, output_image, output_depth)

    except FileNotFoundError:
        print("Please check paths")
    except ValueError as exc:
        print(exc)
    except RuntimeError as exc:
        print(exc)
