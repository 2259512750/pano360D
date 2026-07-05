from __future__ import annotations

import argparse
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:  # Keep --help usable in minimal environments.
    Image = None
    ImageDraw = None
    ImageFont = None


DEFAULT_INPUTS = [
    "/workspace/ywz/pano360D/tmp/qualitative/matterport3d/figures/08_EU6Fwq7SyZv_pano_skybox_color_6dca0100bfd447c09f97e3cbfec92683.png",
    "/workspace/ywz/pano360D/tmp/qualitative/stanford2d3d/figures/05_area_5a_rgb__camera_2d2e8d7e14e2417cb8798898c54b6c4a_office_38_frame_equirectangular_domain_rgb.png",
    "/workspace/ywz/pano360D/tmp/qualitative/holicity/figures/02_pan512_val_2019-05_b47LtcvmMzAPysw7EohayQ.png",
]
DEFAULT_LABELS = ["Matterport3D", "Stanford2D3D", "HoliCity"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stack selected qualitative comparison figures vertically and export a "
            "paper-ready PNG/PDF matched to the thesis text width."
        )
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=DEFAULT_INPUTS,
        help="Input figure paths. Defaults to the three selected qualitative figures.",
    )
    parser.add_argument(
        "--output",
        default="/workspace/ywz/pano360D/tmp/qualitative/paper_qualitative_three_datasets.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--pdf-output",
        default="",
        help="Optional PDF output path. Defaults to the PNG path with .pdf suffix.",
    )
    parser.add_argument(
        "--textwidth-cm",
        type=float,
        default=15.4,
        help="LaTeX text width in cm. main.tex uses A4 with 2.8 cm margins, so 15.4 cm.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI metadata.")
    parser.add_argument(
        "--gap-mm",
        type=float,
        default=1.0,
        help="Vertical gap between stacked figures in millimeters.",
    )
    parser.add_argument(
        "--background",
        default="white",
        choices=["white", "transparent"],
        help="Canvas background.",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=[],
        help="Optional left row labels. Use --labels Matterport3D Stanford2D3D HoliCity.",
    )
    parser.add_argument(
        "--label-width-mm",
        type=float,
        default=8.0,
        help="Reserved left label width when --labels is enabled.",
    )
    parser.add_argument(
        "--font-size-pt",
        type=float,
        default=8.0,
        help="Label font size in points when --labels is enabled.",
    )
    parser.add_argument(
        "--font-path",
        default="",
        help="Optional TrueType/OpenType font path for labels.",
    )
    parser.add_argument(
        "--trim-white",
        action="store_true",
        help="Trim outer white margins from each input before stacking.",
    )
    parser.add_argument(
        "--trim-threshold",
        type=int,
        default=248,
        help="Pixels >= threshold in all channels are treated as white for trimming.",
    )
    return parser.parse_args()


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / 25.4 * dpi))


def cm_to_px(cm: float, dpi: int) -> int:
    return int(round(cm / 2.54 * dpi))


def load_font(font_path: str, size_px: int) -> ImageFont.ImageFont:
    if font_path:
        return ImageFont.truetype(font_path, size_px)
    for candidate in (
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size_px)
    return ImageFont.load_default()


def trim_white_margin(image: Image.Image, threshold: int) -> Image.Image:
    rgb = image.convert("RGB")
    pixels = rgb.load()
    width, height = rgb.size
    left, top = width, height
    right, bottom = -1, -1

    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            if not (r >= threshold and g >= threshold and b >= threshold):
                left = min(left, x)
                top = min(top, y)
                right = max(right, x)
                bottom = max(bottom, y)

    if right < left or bottom < top:
        return image
    pad = 2
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(width - 1, right + pad)
    bottom = min(height - 1, bottom + pad)
    return image.crop((left, top, right + 1, bottom + 1))


def resize_to_width(image: Image.Image, target_width: int) -> Image.Image:
    if image.width == target_width:
        return image
    target_height = int(round(image.height * target_width / image.width))
    return image.resize((target_width, target_height), Image.Resampling.LANCZOS)


def draw_rotated_label(
    canvas: Image.Image,
    label: str,
    x0: int,
    y0: int,
    width: int,
    height: int,
    font: ImageFont.ImageFont,
) -> None:
    label_layer = Image.new("RGBA", (height, width), (255, 255, 255, 0))
    draw = ImageDraw.Draw(label_layer)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(
        ((height - text_w) // 2, (width - text_h) // 2 - bbox[1]),
        label,
        fill=(0, 0, 0, 255),
        font=font,
    )
    rotated = label_layer.rotate(90, expand=True)
    canvas.alpha_composite(rotated, (x0 + (width - rotated.width) // 2, y0 + (height - rotated.height) // 2))


def stack_figures(args: argparse.Namespace) -> Image.Image:
    if Image is None:
        raise ModuleNotFoundError("Pillow is required. Install it with: pip install pillow")

    input_paths = [Path(p) for p in args.inputs]
    missing = [str(p) for p in input_paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing input figure(s):\n" + "\n".join(missing))

    figures = []
    for path in input_paths:
        image = Image.open(path).convert("RGBA")
        if args.trim_white:
            image = trim_white_margin(image, args.trim_threshold)
        figures.append(image)

    labels = args.labels
    if labels and len(labels) != len(figures):
        raise ValueError(f"--labels count ({len(labels)}) must match input count ({len(figures)}).")

    full_width = cm_to_px(args.textwidth_cm, args.dpi)
    label_width = mm_to_px(args.label_width_mm, args.dpi) if labels else 0
    figure_width = full_width - label_width
    gap = mm_to_px(args.gap_mm, args.dpi)
    resized = [resize_to_width(image, figure_width) for image in figures]

    total_height = sum(image.height for image in resized) + gap * (len(resized) - 1)
    background = (255, 255, 255, 255) if args.background == "white" else (255, 255, 255, 0)
    canvas = Image.new("RGBA", (full_width, total_height), background)
    font_size_px = max(1, int(round(args.font_size_pt / 72.0 * args.dpi)))
    font = load_font(args.font_path, font_size_px)

    y = 0
    for idx, image in enumerate(resized):
        canvas.alpha_composite(image, (label_width, y))
        if labels:
            draw_rotated_label(canvas, labels[idx], 0, y, label_width, image.height, font)
        y += image.height + gap
    return canvas


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = stack_figures(args)

    if args.background == "white":
        save_image = canvas.convert("RGB")
    else:
        save_image = canvas
    save_image.save(output, dpi=(args.dpi, args.dpi))

    pdf_output = Path(args.pdf_output) if args.pdf_output else output.with_suffix(".pdf")
    save_image.convert("RGB").save(pdf_output, "PDF", resolution=args.dpi)

    width_cm = canvas.width / args.dpi * 2.54
    height_cm = canvas.height / args.dpi * 2.54
    print(f"Saved PNG: {output}")
    print(f"Saved PDF: {pdf_output}")
    print(f"Output pixels: {canvas.width} x {canvas.height}")
    print(f"Paper size at {args.dpi} DPI: {width_cm:.2f} cm x {height_cm:.2f} cm")
    print("LaTeX usage: \\includegraphics[width=\\textwidth]{figures/" + output.name + "}")


if __name__ == "__main__":
    main()
