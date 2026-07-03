#!/usr/bin/env python3
"""Build Matterport3D ablation tables from paper presets and local results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path


DEFAULT_OURS_RESULT = "/workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt"
METRIC_KEYS = ("abs_rel", "sq_rel", "rmse", "d1", "d2", "d3")
COST_KEYS = ("params_m", "latency_ms")
COST_LABELS = {
    "params_m": "Params (M)",
    "latency_ms": "Latency (ms)",
}
COST_METHOD_ALIASES = {
    "bifuse": ("fusion_bifuse",),
    "unifuse": ("fusion_unifuse",),
    "distortion_aware": ("fusion_distortion_aware",),
    "distortion-aware": ("fusion_distortion_aware",),
    "distortionaware": ("fusion_distortion_aware",),
    "glpanodepth": ("fusion_glpanodepth",),
    "gl_pano_depth": ("fusion_glpanodepth",),
    "glpano_depth": ("fusion_glpanodepth",),
    "newcrfs": ("decoder_newcrfs",),
    "panoformer": ("decoder_panoformer",),
    "elite360d": ("decoder_elite360d",),
    "elite_360d": ("decoder_elite360d",),
    "crf360d": ("decoder_360crf",),
    "360crf": ("decoder_360crf",),
    "ours": ("encoder_ours", "branch_ours", "fusion_ours", "decoder_ours"),
    "fixed_panocrf": ("encoder_ours", "branch_ours", "fusion_ours", "decoder_ours"),
    "hybrid_panocrf": ("encoder_ours", "branch_ours", "fusion_ours", "decoder_ours"),
    "searched_panocrf": ("encoder_ours", "branch_ours", "fusion_ours", "decoder_ours"),
}
METRIC_LABELS = {
    "abs_rel": "Abs Rel$\\downarrow$",
    "sq_rel": "Sq Rel$\\downarrow$",
    "rmse": "RMSE$\\downarrow$",
    "d1": "$\\delta_1\\uparrow$",
    "d2": "$\\delta_2\\uparrow$",
    "d3": "$\\delta_3\\uparrow$",
}
TABLE_TEXT_COLUMNS = {
    "encoder": (
        ("setting", "Setting"),
        ("cnn_branch", "CNN Branch"),
        ("transformer_branch", "Transformer Branch"),
    ),
    "branch": (
        ("setting", "Setting"),
        ("cnn_branch", "CNN Branch"),
        ("transformer_branch", "Transformer Branch"),
    ),
}


def is_blank(value):
    return value is None or str(value).strip() in {"", "-", "nan", "NaN", "None", "null"}


def to_float(value):
    if is_blank(value):
        return None
    return float(str(value).strip())


def get_first(row, keys):
    for key in keys:
        if key in row and not is_blank(row.get(key)):
            return row.get(key)
    return None


def normalize_delta(value):
    value = to_float(value)
    if value is None:
        return None
    if 0.0 <= value <= 1.0:
        return value * 100.0
    return value


def normalize_metrics(metrics):
    output = {}
    for key in METRIC_KEYS:
        value = metrics.get(key)
        output[key] = normalize_delta(value) if key in {"d1", "d2", "d3"} else to_float(value)
    return output


def normalize_costs(row):
    return {
        "params_m": to_float(get_first(row, ("params_m", "Params (M)", "params", "param_m"))),
        "latency_ms": to_float(get_first(row, ("latency_ms", "Latency (ms)", "latency", "Latency"))),
    }


def fmt_metric(key, value):
    if value is None:
        return "-"
    if key in {"d1", "d2", "d3"}:
        return f"{value:.2f}"
    return f"{value:.4f}"


def fmt_cost(key, value):
    if value is None:
        return "-"
    if key == "params_m":
        if 0.0 < abs(value) < 0.01:
            return f"{value:.3f}"
        return f"{value:.2f}"
    if key == "latency_ms":
        return f"{value:.2f}"
    return f"{value:.4f}"


def load_presets(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for table in data["tables"]:
        for row in table["rows"]:
            row["metrics"] = normalize_metrics(row.get("metrics", {}))
            row["costs"] = normalize_costs(row.get("costs", {}))
    return data


def load_results_csv(path):
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    results = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row.get("key") or row.get("row_key") or "").strip()
            if not key:
                continue
            metrics = normalize_metrics(row)
            if any(value is not None for value in metrics.values()):
                results[key] = metrics
    return results


def normalize_key(value):
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def expand_cost_paths(paths):
    expanded = []
    seen = set()
    for raw in paths:
        if not raw:
            continue
        for part in str(raw).split(","):
            part = part.strip()
            if not part:
                continue
            path = Path(part)
            matches = sorted(path.parent.glob(path.name)) if any(ch in part for ch in "*?[]") else [path]
            for match in matches:
                resolved = match.resolve()
                if match.is_file() and resolved not in seen:
                    seen.add(resolved)
                    expanded.append(match)
    return expanded


def load_cost_csv(path):
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    if not path.is_file():
        return {}
    costs = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exact_key = (
                row.get("key")
                or row.get("row_key")
                or row.get("variant")
                or Path(row.get("config", "")).stem
            )
            values = normalize_costs(row)
            if not any(value is not None for value in values.values()):
                continue

            exact_key = str(exact_key or "").strip()
            if exact_key:
                costs[exact_key] = values

            method_key = normalize_key(row.get("Method") or row.get("method") or row.get("model"))
            for alias_key in COST_METHOD_ALIASES.get(method_key, ()):
                costs.setdefault(alias_key, values)
    return costs


def load_costs(paths):
    costs = {}
    for path in expand_cost_paths(paths):
        costs.update(load_cost_csv(path))
    return costs


def parse_result_txt(path):
    text = Path(path).read_text(encoding="utf-8")
    metric_line = ""
    for line in reversed(text.splitlines()):
        if line.lstrip().startswith("&"):
            metric_line = line
            break
    values = [float(v) for v in re.findall(r"[-+]?(?:\d+\.\d+|\d+)", metric_line)]
    # result.txt metric line contains: abs_, abs_rel, sq_rel, rms, rms_log, log10, a1, a2, a3.
    if len(values) != 9:
        raise ValueError(f"Cannot parse evaluator result file: {path}")
    return normalize_metrics(
        {
            "abs_rel": values[1],
            "sq_rel": values[2],
            "rmse": values[3],
            "d1": values[6],
            "d2": values[7],
            "d3": values[8],
        }
    )


def load_result_txt_overrides(items):
    overrides = {}
    for item in items:
        if "=" not in item:
            raise ValueError("--result must use key=/path/to/result.txt")
        key, path = item.split("=", 1)
        overrides[key.strip()] = parse_result_txt(path.strip())
    return overrides


def load_ours_result(path):
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    metrics = parse_result_txt(path)
    return {
        "encoder_ours": dict(metrics),
        "branch_ours": dict(metrics),
        "fusion_ours": dict(metrics),
        "decoder_ours": dict(metrics),
    }


def apply_overrides(data, overrides):
    if not overrides:
        return
    known = {row["key"] for table in data["tables"] for row in table["rows"]}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise KeyError(f"Unknown ablation row key(s): {', '.join(unknown)}")
    for table in data["tables"]:
        for row in table["rows"]:
            key = row["key"]
            if key in overrides:
                updated = dict(row["metrics"])
                updated.update({k: v for k, v in overrides[key].items() if v is not None})
                row["metrics"] = updated
                row["source"] = "local"


def apply_sources(data, sources):
    if not sources:
        return
    for table in data["tables"]:
        for row in table["rows"]:
            key = row["key"]
            if key in sources:
                row["source"] = sources[key]


def apply_costs(data, costs):
    if not costs:
        return
    known = {row["key"] for table in data["tables"] for row in table["rows"]}
    unknown = sorted(set(costs) - known)
    if unknown:
        print(f"Warning: ignoring cost rows with unknown keys: {', '.join(unknown)}")
    for table in data["tables"]:
        for row in table["rows"]:
            key = row["key"]
            if key in costs:
                updated = dict(row.get("costs", {}))
                updated.update({k: v for k, v in costs[key].items() if v is not None})
                row["costs"] = updated


def table_cost_keys(table):
    return COST_KEYS if table.get("key") in {"fusion", "decoder"} else ()


def table_text_columns(table):
    return TABLE_TEXT_COLUMNS.get(table.get("key"), (("method", "Method"),))


def render_markdown_table(table, include_source=False):
    cost_keys = table_cost_keys(table)
    text_columns = table_text_columns(table)
    headers = (
        [label for _, label in text_columns]
        + [COST_LABELS[key] for key in cost_keys]
        + [label.replace("$", "") for label in METRIC_LABELS.values()]
    )
    if include_source:
        headers.append("Source")
    lines = [
        f"### {table['caption']}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in table["rows"]:
        if row.get("separator_before"):
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
        values = [str(row.get(key, row.get("method", "-"))) for key, _ in text_columns]
        values.extend(fmt_cost(key, row.get("costs", {}).get(key)) for key in cost_keys)
        values.extend(fmt_metric(key, row["metrics"].get(key)) for key in METRIC_KEYS)
        if include_source:
            values.append(row.get("source", "-"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def latex_escape(text):
    replacements = {
        "&": "\\&",
        "%": "\\%",
        "_": "\\_",
        "#": "\\#",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def render_latex_table(table, include_source=False):
    cost_keys = table_cost_keys(table)
    text_columns = table_text_columns(table)
    columns = "l" * len(text_columns) + "c" * (len(cost_keys) + len(METRIC_KEYS)) + ("l" if include_source else "")
    header = [label for _, label in text_columns] + [COST_LABELS[key] for key in cost_keys] + [METRIC_LABELS[key] for key in METRIC_KEYS]
    if include_source:
        header.append("Source")

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{latex_escape(table['caption'])}}}",
        f"\\label{{{table['label']}}}",
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for row in table["rows"]:
        if row.get("separator_before"):
            lines.append("\\midrule")
        values = []
        for key, _ in text_columns:
            value = latex_escape(str(row.get(key, row.get("method", "-"))))
            if row["method"].lower() == "ours" and value == "Ours":
                value = "\\textbf{Ours}"
            values.append(value)
        values.extend(fmt_cost(key, row.get("costs", {}).get(key)) for key in cost_keys)
        values.extend(fmt_metric(key, row["metrics"].get(key)) for key in METRIC_KEYS)
        if include_source:
            values.append(latex_escape(row.get("source", "-")))
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def render_tables(data, fmt, include_source=False):
    renderer = render_latex_table if fmt == "latex" else render_markdown_table
    return "\n\n".join(renderer(table, include_source=include_source) for table in data["tables"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="configs/ablation_matterport3d/preset_metrics.json")
    parser.add_argument(
        "--trained-csv",
        default="",
        help="CSV with columns: key,params_m,latency_ms,abs_rel,sq_rel,rmse,d1,d2,d3",
    )
    parser.add_argument(
        "--cost-csv",
        action="append",
        default=[],
        help=(
            "Optional CSV or glob from cost measurement. Can be passed multiple times. "
            "Cost columns are rendered in the fusion and decoder tables."
        ),
    )
    parser.add_argument(
        "--ours-result",
        default=DEFAULT_OURS_RESULT,
        help=(
            "Evaluator result.txt for the final Ours model. The same metrics are "
            "used for encoder_ours, fusion_ours, and decoder_ours rows if the file exists."
        ),
    )
    parser.add_argument(
        "--result",
        action="append",
        default=[],
        help=(
            "Override one row from an evaluator result.txt, e.g. "
            "fusion_add_conv=/workspace/ywz/pano360D/tmp/eval_fusion_add_conv/result.txt"
        ),
    )
    parser.add_argument("--format", choices=["latex", "markdown"], default="latex")
    parser.add_argument("--include-source", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    data = load_presets(args.preset)
    ours_overrides = load_ours_result(args.ours_result)
    explicit_overrides = load_result_txt_overrides(args.result)
    overrides = {}
    overrides.update(load_results_csv(args.trained_csv))
    overrides.update(ours_overrides)
    overrides.update(explicit_overrides)
    apply_overrides(data, overrides)
    source_overrides = {key: args.ours_result for key in ours_overrides}
    source_overrides.update({key: "local" for key in explicit_overrides})
    apply_sources(data, source_overrides)
    apply_costs(data, load_cost_csv(args.trained_csv))
    apply_costs(data, load_costs(args.cost_csv))
    rendered = render_tables(data, args.format, include_source=args.include_source)

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote {output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
