from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


DEFAULT_PATTERNS = (
    "tmp/model_cost/*.csv",
    "baseline/result/model_cost/*.csv",
)

MODEL_ORDER = {
    "fixed_panocrf": 0,
    "searched_panocrf": 0,
    "hybrid_panocrf": 0,
    "crf360d": 1,
    "panoformer": 2,
    "bifuse": 3,
    "unifuse": 4,
    "newcrfs": 4,
    "omnifusion": 5,
    "distortion-aware": 6,
    "distortion_aware": 6,
    "distortionaware": 6,
}

DISPLAY_NAMES = {
    "fixed_panocrf": "Ours",
    "searched_panocrf": "Ours",
    "hybrid_panocrf": "Ours",
    "crf360d": "CRF360D",
    "panoformer": "PanoFormer",
    "bifuse": "BiFuse",
    "unifuse": "UniFuse",
    "newcrfs": "NeWCRFs",
    "omnifusion": "OmniFusion",
    "distortion-aware": "Distortion-Aware",
    "distortion_aware": "Distortion-Aware",
    "distortionaware": "Distortion-Aware",
}

BASE_COLUMNS = (
    ("method", "Method"),
    ("dataset", "Dataset"),
    ("input_size", "Input"),
    ("params_m", "Params (M)"),
    ("macs_g", "MACs (G)"),
    ("flops_g", "FLOPs (G)"),
    ("latency_ms", "Latency (ms)"),
    ("fps", "FPS"),
)


def collect_paths(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        pattern_path = Path(pattern)
        if pattern_path.is_absolute():
            paths.extend(sorted(pattern_path.parent.glob(pattern_path.name)))
        else:
            paths.extend(sorted(root.glob(pattern)))
    seen = set()
    unique_paths = []
    for path in paths:
        resolved = path.resolve()
        if path.stem == "model_cost_summary":
            continue
        if resolved not in seen and path.is_file():
            seen.add(resolved)
            unique_paths.append(path)
    return unique_paths


def read_latest_row(path: Path) -> dict[str, str] | None:
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if any(row.values())]
    if not rows:
        return None
    row = rows[-1]
    row["source"] = str(path)
    model = row.get("model", "")
    row["method"] = DISPLAY_NAMES.get(model.lower(), model)
    return row


def is_number(value: str | None) -> bool:
    if value in (None, "", "nan", "NaN", "None"):
        return False
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def fmt_number(value: str | None, digits: int = 4) -> str:
    if not is_number(value):
        return "-"
    return f"{float(value):.{digits}f}"


def format_row(row: dict[str, str], columns: list[tuple[str, str]]) -> dict[str, str]:
    formatted = {}
    for key, _ in columns:
        value = row.get(key, "")
        if key in {"params_m", "macs_g", "flops_g", "latency_ms", "fps"}:
            formatted[key] = fmt_number(value)
        else:
            formatted[key] = value if value not in (None, "") else "-"
    return formatted


def sort_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    def sort_key(row: dict[str, str]):
        model = row.get("model", "").lower()
        dataset = row.get("dataset", "")
        input_size = row.get("input_size", "")
        return (MODEL_ORDER.get(model, 99), dataset, input_size, model)

    return sorted(rows, key=sort_key)


def render_markdown(rows: list[dict[str, str]], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        formatted = format_row(row, columns)
        lines.append("| " + " | ".join(formatted[key] for key, _ in columns) + " |")
    return "\n".join(lines)


def render_delimited(rows: list[dict[str, str]], columns: list[tuple[str, str]], delimiter: str) -> str:
    output = []
    output.append(delimiter.join(label for _, label in columns))
    for row in rows:
        formatted = format_row(row, columns)
        output.append(delimiter.join(formatted[key] for key, _ in columns))
    return "\n".join(output)


def build_columns(include_status: bool, include_source: bool) -> list[tuple[str, str]]:
    columns = list(BASE_COLUMNS)
    if include_status:
        columns.extend(
            [
                ("flops_status", "FLOPs Status"),
                ("latency_status", "Latency Status"),
            ]
        )
    if include_source:
        columns.append(("source", "Source"))
    return columns


def main():
    parser = argparse.ArgumentParser(
        description="Summarize the latest pano360D/baseline model-cost CSV results into a table."
    )
    parser.add_argument("--root", default=".", help="Project root. Defaults to the current directory.")
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=list(DEFAULT_PATTERNS),
        help="Glob patterns for cost CSV files, relative to --root unless absolute.",
    )
    parser.add_argument("--format", choices=["markdown", "csv", "tsv"], default="markdown")
    parser.add_argument("--output", default="", help="Optional file path to save the rendered table.")
    parser.add_argument("--include-status", action="store_true")
    parser.add_argument("--include-source", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    paths = collect_paths(root, args.patterns)
    rows = []
    for path in paths:
        row = read_latest_row(path)
        if row is not None:
            rows.append(row)
    if not rows:
        pattern_text = ", ".join(args.patterns)
        raise RuntimeError(f"No model-cost rows found under {root} with patterns: {pattern_text}")

    rows = sort_rows(rows)
    columns = build_columns(args.include_status, args.include_source)
    if args.format == "markdown":
        table = render_markdown(rows, columns)
    elif args.format == "csv":
        table = render_delimited(rows, columns, ",")
    else:
        table = render_delimited(rows, columns, "\t")

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table + "\n", encoding="utf-8")
        print(f"Saved model-cost table to: {output_path}")
    else:
        print(table)


if __name__ == "__main__":
    main()
