#!/usr/bin/env python3
"""Build main comparison tables for Matterport3D, Stanford2D3D, and Holicity."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


METRIC_KEYS = ("abs_rel", "sq_rel", "rmse", "d1", "d2", "d3")
COST_KEYS = ("params_m", "latency_ms")

DATASET_LABELS = {
    "matterport3d": "Matterport3D",
    "stanford2d3d": "Stanford2D3D",
    "holicity": "HoliCity",
}

METRIC_LABELS_MD = {
    "abs_rel": "Abs Rel ↓",
    "sq_rel": "Sq Rel ↓",
    "rmse": "RMSE ↓",
    "d1": "δ1 ↑",
    "d2": "δ2 ↑",
    "d3": "δ3 ↑",
}

METRIC_LABELS_TEX = {
    "abs_rel": "Abs Rel$\\downarrow$",
    "sq_rel": "Sq Rel$\\downarrow$",
    "rmse": "RMSE$\\downarrow$",
    "d1": "$\\delta_1\\uparrow$",
    "d2": "$\\delta_2\\uparrow$",
    "d3": "$\\delta_3\\uparrow$",
}

METHOD_ALIASES = {
    "ours": "Ours",
    "fixedpanocrf": "Ours",
    "searchedpanocrf": "Ours",
    "hybridpanocrf": "Ours",
    "panocrf": "Ours",
    "crf360d": "CRF360D",
    "360crf": "CRF360D",
    "360crfd": "CRF360D",
    "bifuse": "BiFuse",
    "unifuse": "UniFuse",
    "hohonet": "HoHoNet",
    "newcrfs": "NeWCRFs",
    "s2net": "S2Net",
    "omnifusion": "OmniFusion",
    "panoformer": "PanoFormer",
    "hrdfuse": "HRDFuse",
    "distortionaware": "Distortion-Aware",
}

TABLE_METHODS = ("BiFuse", "UniFuse", "PanoFormer", "OmniFusion", "360CRFD", "Distortion-Aware")

# CRF360D Table I values. For CRF360D rows, this uses the aligned group by default.
PAPER_ROWS = {
    "stanford2d3d": [
        ("BiFuse", 0.1209, None, 0.4142, 86.60, 95.80, 98.60),
        ("UniFuse", 0.1114, None, 0.3691, 87.11, 96.64, 98.82),
        ("HoHoNet", 0.1014, None, 0.3834, 90.54, 96.93, 98.86),
        ("OmniFusion", 0.0950, 0.0491, 0.3474, 89.88, 97.69, 99.24),
        ("PanoFormer", 0.1131, 0.0723, 0.3557, 88.08, 96.23, 98.55),
        ("HRDFuse", 0.0935, 0.0508, 0.3106, 91.40, 97.98, 99.27),
        ("CRF360D", 0.0845, 0.0431, 0.2932, 92.53, 98.38, 99.44),
    ],
    "matterport3d": [
        ("BiFuse", 0.2048, None, 0.6259, 84.52, 93.19, 96.32),
        ("UniFuse", 0.1063, None, 0.4941, 88.97, 96.23, 98.31),
        ("HoHoNet", 0.1488, None, 0.5138, 87.86, 95.19, 97.71),
        ("NeWCRFs", 0.0906, None, 0.4778, 91.97, 97.61, 99.09),
        ("S2Net", 0.0911, None, 0.4280, 91.90, None, None),
        ("OmniFusion", 0.1007, 0.0969, 0.4435, 91.43, 96.66, 98.44),
        ("PanoFormer", 0.0904, 0.0764, 0.4470, 88.16, 96.61, 98.78),
        ("HRDFuse", 0.0967, 0.0936, 0.4433, 91.62, 96.69, 98.44),
        ("CRF360D", 0.0744, 0.0551, 0.3836, 93.63, 98.34, 99.45),
    ],
}

HOLICITY_METHODS = TABLE_METHODS

# Distortion-Aware Table I reports Holicity results with MRE/MAE/RMSE/delta1/delta2.
# We map MRE to Abs Rel and leave Sq Rel / delta3 blank because they are not reported.
HOLICITY_PAPER_ROWS = {
    "BiFuse": (0.659, None, 14.431, 32.10, 36.00, None),
    "UniFuse": (1.007, None, 4.958, 72.10, 90.10, None),
    "PanoFormer": (1.800, None, 4.489, 67.70, 87.20, None),
    "OmniFusion": (None, None, None, None, None, None),
    "CRF360D": (None, None, None, None, None, None),
    "Distortion-Aware": (0.455, None, 2.293, 75.80, 91.00, None),
}
HOLICITY_FORCE_PAPER_METHODS = {"UniFuse"}

DEFAULT_COST_PATTERNS = (
    "tmp/model_cost/model_cost_summary.md",
    "tmp/model_cost/model_cost_summary.csv",
    "tmp/model_cost/*.csv",
    "baseline/result/model_cost/*.csv",
)

PAPER_COST_ROWS = {
    # Original-paper complexity numbers. These are fallback values used when
    # no local model-cost CSV/Markdown entry exists for the method.
    ("unifuse", "matterport3d"): {"params_m": 30.26, "latency_ms": 24.10},
    ("s2net", "matterport3d"): {"params_m": 53.20, "latency_ms": 111.20},
    ("hrdfuse", "matterport3d"): {"params_m": 53.77, "latency_ms": 1000.0 / 5.52},
}

LOCAL_METRIC_OVERRIDES = {
    # BiFuse papers did not report Sq Rel on these two datasets in the table we use,
    # so prefer our own matched-protocol test result for this metric only.
    ("bifuse", "matterport3d"): ("sq_rel",),
    ("bifuse", "stanford2d3d"): ("sq_rel",),
}

LOCAL_FULL_METRIC_METHODS = {
    ("distortionaware", "matterport3d"),
    ("distortionaware", "stanford2d3d"),
}

DEFAULT_OURS_RESULTS = {
    "matterport3d": "tmp/eval_matterport3d/result.txt",
    "stanford2d3d": "tmp/eval_stanford2d3d/result.txt",
    "holicity": "tmp/eval_holicity/result.txt",
}

# Keep these aligned with baseline/pano360d_eval.default_result_dir():
# baseline/result/<model>-<dataset>/{result.txt,test.csv}.  Do not scan
# baseline/*/results recursively; those folders may contain training CSVs.
DEFAULT_RESULT_PATTERNS = (
    "baseline/result/distortion-aware-{dataset}/result.txt",
    "baseline/result/distortion-aware-{dataset}/test.csv",
    "baseline/result/*-{dataset}/result.txt",
    "baseline/result/*-{dataset}/test.csv",
    "baseline/result/*_{dataset}/result.txt",
    "baseline/result/*_{dataset}/test.csv",
    "baseline/*/result/*-{dataset}/result.txt",
    "baseline/*/results/*-{dataset}/result.txt",
)


def normalize_name(value: str | None) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(value or "").lower())


def canonical_method(value: str | None) -> str:
    key = normalize_name(value)
    return METHOD_ALIASES.get(key, str(value or "").strip())


def canonical_metric_key(value: str | None) -> str:
    method = canonical_method(value)
    if normalize_name(method) == "crf360d":
        return "360crfd"
    return normalize_name(method)


def is_blank(value) -> bool:
    return value is None or str(value).strip() in {"", "-", "nan", "NaN", "None", "null"}


def to_float(value):
    if is_blank(value):
        return None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def normalize_delta(value):
    value = to_float(value)
    if value is None:
        return None
    return value * 100.0 if 0.0 <= value <= 1.0 else value


def metric_dict(values) -> dict[str, float | None]:
    return {key: (normalize_delta(v) if key in {"d1", "d2", "d3"} else to_float(v)) for key, v in zip(METRIC_KEYS, values)}


def row(method: str, metrics: dict[str, float | None] | None = None, source: str = "") -> dict:
    return {
        "method": method,
        "params_m": None,
        "latency_ms": None,
        "metrics": metrics or {key: None for key in METRIC_KEYS},
        "source": source,
    }


def rows_from_paper(dataset: str) -> list[dict]:
    paper_by_method = {canonical_metric_key(method): values for method, *values in PAPER_ROWS.get(dataset, [])}
    output = []
    for method in TABLE_METHODS:
        values = paper_by_method.get(canonical_metric_key(method))
        output.append(row(method, metric_dict(values) if values is not None else None, "CRF360D Table I" if values is not None else ""))
    return output


def parse_result_txt(path: Path) -> dict[str, float | None]:
    text = path.read_text(encoding="utf-8")
    metric_line = ""
    for line in reversed(text.splitlines()):
        if line.lstrip().startswith("&"):
            metric_line = line
            break
    values = [float(v) for v in re.findall(r"[-+]?(?:\d+\.\d+|\d+)", metric_line)]
    if len(values) != 9:
        raise ValueError(f"Cannot parse result metrics from: {path}")
    return metric_dict(
        (
            values[1],
            values[2],
            values[3],
            values[6],
            values[7],
            values[8],
        )
    )


def parse_result_csv(path: Path) -> dict[str, float | None]:
    rows = [
        row_data
        for row_data in csv.DictReader(path.open("r", newline="", encoding="utf-8"))
        if any(not is_blank(value) for value in row_data.values())
    ]
    if not rows:
        raise ValueError(f"Cannot parse result metrics from empty CSV: {path}")
    row_data = rows[-1]
    return metric_dict(
        (
            first_nonblank(row_data, ("abs_rel", "Abs Rel", "mre", "MRE")),
            first_nonblank(row_data, ("sq_rel", "Sq Rel")),
            first_nonblank(row_data, ("rms", "rmse", "RMSE")),
            first_nonblank(row_data, ("a1", "delta1", "d1")),
            first_nonblank(row_data, ("a2", "delta2", "d2")),
            first_nonblank(row_data, ("a3", "delta3", "d3")),
        )
    )


def parse_result_file(path: Path) -> dict[str, float | None]:
    if path.suffix.lower() == ".csv":
        return parse_result_csv(path)
    return parse_result_txt(path)


def first_nonblank(row_data: dict[str, str], keys: tuple[str, ...]):
    for key in keys:
        value = row_data.get(key)
        if not is_blank(value):
            return value
    return None


def parse_cost_row(row_data: dict[str, str]) -> tuple[str, str, dict[str, float | None]]:
    method = canonical_method(
        first_nonblank(row_data, ("Method", "method", "model", "Model"))
    )
    dataset = str(first_nonblank(row_data, ("Dataset", "dataset", "data")) or "").strip().lower()
    costs = {
        "params_m": to_float(first_nonblank(row_data, ("Params (M)", "params_m", "params", "param_m"))),
        "latency_ms": to_float(first_nonblank(row_data, ("Latency (ms)", "latency_ms", "latency", "Latency"))),
    }
    return method, dataset, costs


def parse_markdown_table_rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    table_lines = [line.strip() for line in lines if line.strip().startswith("|") and line.strip().endswith("|")]
    if len(table_lines) < 3:
        return []
    headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    rows = []
    for line in table_lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != len(headers):
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


def expand_paths(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    seen = set()
    for pattern in patterns:
        pattern_path = Path(pattern)
        matches = sorted(pattern_path.parent.glob(pattern_path.name)) if pattern_path.is_absolute() else sorted(root.glob(pattern))
        for path in matches:
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            paths.append(path)
    return paths


def iter_cost_rows(path: Path):
    if path.suffix.lower() == ".md":
        yield from parse_markdown_table_rows(path)
        return
    with path.open("r", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def load_costs(root: Path, patterns: list[str]) -> dict[tuple[str, str], dict[str, float | None]]:
    costs: dict[tuple[str, str], dict[str, float | None]] = {}
    for path in expand_paths(root, patterns):
        try:
            for row_data in iter_cost_rows(path):
                method, dataset, row_costs = parse_cost_row(row_data)
                if not method or not dataset:
                    continue
                if not any(value is not None for value in row_costs.values()):
                    continue
                # Earlier patterns have higher priority. By default this means
                # tmp/model_cost/model_cost_summary.md wins, while raw CSVs are fallback.
                costs.setdefault((canonical_metric_key(method), dataset), row_costs)
        except UnicodeDecodeError:
            continue
    for key, row_costs in PAPER_COST_ROWS.items():
        costs.setdefault(key, row_costs)
    return costs


def apply_costs(rows: list[dict], dataset: str, costs: dict[tuple[str, str], dict[str, float | None]]) -> None:
    for item in rows:
        key = (canonical_metric_key(item["method"]), dataset)
        if key not in costs:
            continue
        item.update({k: v for k, v in costs[key].items() if v is not None})


def apply_local_metric_overrides(
    rows: list[dict],
    root: Path,
    dataset: str,
    result_patterns: list[str],
) -> None:
    result_files = discover_result_files(root, dataset, result_patterns)
    for item in rows:
        method_key = canonical_metric_key(item["method"])
        override_keys = LOCAL_METRIC_OVERRIDES.get((method_key, dataset))
        if not override_keys or method_key not in result_files:
            continue
        try:
            local_metrics = parse_result_file(result_files[method_key])
        except ValueError:
            continue
        for metric_key in override_keys:
            if local_metrics.get(metric_key) is not None:
                item["metrics"][metric_key] = local_metrics[metric_key]
        source = item.get("source", "")
        item["source"] = f"{source}; {result_files[method_key]} ({', '.join(override_keys)})".strip("; ")


def apply_local_full_metric_rows(
    rows: list[dict],
    root: Path,
    dataset: str,
    result_patterns: list[str],
) -> None:
    result_files = discover_result_files(root, dataset, result_patterns)
    for item in rows:
        method_key = canonical_metric_key(item["method"])
        if (method_key, dataset) not in LOCAL_FULL_METRIC_METHODS or method_key not in result_files:
            continue
        try:
            item["metrics"] = parse_result_file(result_files[method_key])
        except ValueError:
            continue
        item["source"] = str(result_files[method_key])


def discover_result_files(root: Path, dataset: str, patterns: list[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern.format(dataset=dataset))):
            if not path.is_file():
                continue
            path_key = normalize_name(str(path))
            if "distortionaware" in path_key:
                method_name = "Distortion-Aware"
                found.setdefault(canonical_metric_key(method_name), path)
                continue
            folder = path.parent.name
            if folder.lower() in {"result", "results"}:
                folder = path.parent.parent.name
            method_name = folder
            for suffix in (f"-{dataset}", f"_{dataset}"):
                if method_name.lower().endswith(suffix):
                    method_name = method_name[: -len(suffix)]
                    break
            method = canonical_method(method_name)
            found.setdefault(canonical_metric_key(method), path)
    return found


def load_local_metric_rows(
    root: Path,
    dataset: str,
    methods: tuple[str, ...],
    result_patterns: list[str],
) -> list[dict]:
    result_files = discover_result_files(root, dataset, result_patterns)
    output = []
    for method in methods:
        key = canonical_metric_key(method)
        paper_values = HOLICITY_PAPER_ROWS.get(method)
        metrics = metric_dict(paper_values) if paper_values is not None else None
        source = "Distortion-Aware Table I" if paper_values is not None else ""
        if key in result_files and method not in HOLICITY_FORCE_PAPER_METHODS:
            try:
                metrics = parse_result_file(result_files[key])
                source = str(result_files[key])
            except ValueError:
                pass
        output.append(row(method, metrics, source))
    return output


def add_ours_row(rows: list[dict], root: Path, dataset: str, ours_result: str | None) -> None:
    metrics = None
    source = ""
    if ours_result:
        path = Path(ours_result)
        if not path.is_absolute():
            path = root / path
        if path.is_file():
            metrics = parse_result_txt(path)
            source = str(path)
    rows.append(row("Ours", metrics, source))


def build_rows(args, dataset: str, costs: dict[tuple[str, str], dict[str, float | None]]) -> list[dict]:
    root = Path(args.root).resolve()
    if dataset == "holicity":
        rows = load_local_metric_rows(root, dataset, HOLICITY_METHODS, args.result_patterns)
    else:
        rows = rows_from_paper(dataset)
        apply_local_full_metric_rows(rows, root, dataset, args.result_patterns)
        apply_local_metric_overrides(rows, root, dataset, args.result_patterns)
    add_ours_row(rows, root, dataset, args.ours_result.get(dataset, ""))
    apply_costs(rows, dataset, costs)
    return rows


def fmt_cost(value) -> str:
    value = to_float(value)
    return "-" if value is None else f"{value:.2f}"


def fmt_metric(key: str, value) -> str:
    value = normalize_delta(value) if key in {"d1", "d2", "d3"} else to_float(value)
    if value is None:
        return "-"
    return f"{value:.2f}" if key in {"d1", "d2", "d3"} else f"{value:.4f}"


def best_values(rows: list[dict]) -> dict[str, float | None]:
    best = {}
    for key in METRIC_KEYS:
        values = [row["metrics"].get(key) for row in rows if row["metrics"].get(key) is not None]
        if not values:
            best[key] = None
        elif key in {"d1", "d2", "d3"}:
            best[key] = max(values)
        else:
            best[key] = min(values)
    return best


def maybe_bold(text: str, value, best, enabled: bool) -> str:
    if not enabled or value is None or best is None:
        return text
    if abs(float(value) - float(best)) < 1e-9:
        return f"**{text}**"
    return text


def include_cost_columns(dataset: str) -> bool:
    return dataset == "matterport3d"


def render_markdown_table(dataset: str, rows: list[dict], bold_best: bool) -> str:
    headers = ["Method"]
    if include_cost_columns(dataset):
        headers += ["Params (M)", "Latency (ms)"]
    headers += [METRIC_LABELS_MD[k] for k in METRIC_KEYS]
    lines = [
        f"### {DATASET_LABELS[dataset]}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    best = best_values(rows)
    for item in rows:
        if item["method"].lower() == "ours":
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
        values = [item["method"]]
        if include_cost_columns(dataset):
            values += [fmt_cost(item.get("params_m")), fmt_cost(item.get("latency_ms"))]
        for key in METRIC_KEYS:
            metric_value = item["metrics"].get(key)
            values.append(maybe_bold(fmt_metric(key, metric_value), metric_value, best[key], bold_best))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def latex_escape(text: str) -> str:
    for old, new in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        text = text.replace(old, new)
    return text


def maybe_bold_tex(text: str, value, best, enabled: bool) -> str:
    if not enabled or value is None or best is None:
        return text
    if abs(float(value) - float(best)) < 1e-9:
        return f"\\textbf{{{text}}}"
    return text


def render_latex_table(dataset: str, rows: list[dict], bold_best: bool) -> str:
    caption = f"Quantitative comparison on the {DATASET_LABELS[dataset]} dataset."
    label = f"tab:comparison_{dataset}"
    headers = ["Method"]
    if include_cost_columns(dataset):
        headers += ["Params (M)", "Latency (ms)"]
    headers += [METRIC_LABELS_TEX[k] for k in METRIC_KEYS]
    columns = "l" + "c" * (len(headers) - 1)
    best = best_values(rows)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for item in rows:
        if item["method"].lower() == "ours":
            lines.append("\\midrule")
        method = "\\textbf{Ours}" if item["method"].lower() == "ours" else latex_escape(item["method"])
        values = [method]
        if include_cost_columns(dataset):
            values += [fmt_cost(item.get("params_m")), fmt_cost(item.get("latency_ms"))]
        for key in METRIC_KEYS:
            metric_value = item["metrics"].get(key)
            values.append(maybe_bold_tex(fmt_metric(key, metric_value), metric_value, best[key], bold_best))
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def write_output(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def parse_key_value(items: list[str]) -> dict[str, str]:
    output = {}
    for item in items:
        if "=" not in item:
            raise ValueError("Expected DATASET=PATH, e.g. holicity=tmp/eval_holicity/result.txt")
        key, value = item.split("=", 1)
        output[key.strip().lower()] = value.strip()
    return output


def main():
    parser = argparse.ArgumentParser(description="Build main comparison tables for pano360D experiments.")
    parser.add_argument("--root", default=".", help="Project root.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["matterport3d", "stanford2d3d", "holicity"],
        choices=["matterport3d", "stanford2d3d", "holicity"],
    )
    parser.add_argument("--cost-patterns", nargs="+", default=list(DEFAULT_COST_PATTERNS))
    parser.add_argument("--result-patterns", nargs="+", default=list(DEFAULT_RESULT_PATTERNS))
    parser.add_argument(
        "--ours-result",
        action="append",
        default=[],
        help="Override final Ours result: DATASET=/path/to/result.txt. Can be passed multiple times.",
    )
    parser.add_argument("--markdown-output", default="tmp/comparison_tables.md")
    parser.add_argument("--latex-output", default="tmp/comparison_tables.tex")
    parser.add_argument("--no-bold-best", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    ours_result = dict(DEFAULT_OURS_RESULTS)
    ours_result.update(parse_key_value(args.ours_result))
    args.ours_result = ours_result

    costs = load_costs(root, args.cost_patterns)
    all_rows = {dataset: build_rows(args, dataset, costs) for dataset in args.datasets}
    bold_best = not args.no_bold_best

    markdown = "\n\n".join(render_markdown_table(dataset, rows, bold_best) for dataset, rows in all_rows.items())
    latex = "\n\n".join(render_latex_table(dataset, rows, bold_best) for dataset, rows in all_rows.items())

    if args.markdown_output:
        output = Path(args.markdown_output)
        if not output.is_absolute():
            output = root / output
        write_output(output, markdown)
        print(f"Wrote markdown table: {output}")
    else:
        print(markdown)

    if args.latex_output:
        output = Path(args.latex_output)
        if not output.is_absolute():
            output = root / output
        write_output(output, latex)
        print(f"Wrote LaTeX table: {output}")


if __name__ == "__main__":
    main()
