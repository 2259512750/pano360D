#!/usr/bin/env python3
"""Build a NAS ablation table from search arch files and evaluator results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - local lightweight fallback.
    yaml = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_DIR = PROJECT_ROOT / "tmp" / "search_matterport3d"
DEFAULT_OUTPUT = PROJECT_ROOT / "tmp" / "nas_ablation_table.tex"

METRIC_KEYS = ("abs_rel", "sq_rel", "rmse", "d1", "d2", "d3")
OBJECTIVE_KEYS = ("abs_rel", "latency_ms", "params_m")


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        return str(path)


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fmt_metric(value: float | None, digits: int = 3) -> str:
    value = to_float(value)
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def fmt_cost(value: float | None) -> str:
    value = to_float(value)
    if value is None:
        return "-"
    return f"{value:.2f}"


def normalize_key(value: Any) -> str:
    value = "" if value is None else str(value)
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def parse_result_txt(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    metric_line = ""
    for line in reversed(text.splitlines()):
        if line.lstrip().startswith("&"):
            metric_line = line
            break
    values = [float(v) for v in re.findall(r"[-+]?(?:\d+\.\d+|\d+)", metric_line)]
    if len(values) != 9:
        raise ValueError(f"Cannot parse evaluator result file: {path}")
    # result.txt line: abs_, abs_rel, sq_rel, rms, rms_log, log10, a1, a2, a3.
    return {
        "abs_rel": values[1],
        "sq_rel": values[2],
        "rmse": values[3],
        "d1": values[6],
        "d2": values[7],
        "d3": values[8],
    }


def load_yaml(path: Path) -> Any:
    if yaml is None:
        raise ImportError("PyYAML is required to read yaml arch files.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def candidate_resource(cand: dict[str, Any], key: str) -> float | None:
    return to_float((cand.get("metrics") or {}).get(key))


def select_representative_from_pareto(pareto: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    usable = [cand for cand in pareto if candidate_resource(cand, "latency_ms") is not None]
    if not usable:
        usable = [cand for cand in pareto if candidate_resource(cand, "params_m") is not None]
        resource_key = "params_m"
    else:
        resource_key = "latency_ms"
    if not usable:
        return {}
    usable = sorted(usable, key=lambda c: candidate_resource(c, resource_key) or float("inf"))
    n = len(usable)
    buckets = {
        "small": usable[: max(1, math.ceil(n / 3))],
        "base": usable[n // 3: max(n // 3 + 1, math.ceil(2 * n / 3))],
        "large": usable[max(0, (2 * n) // 3):],
    }
    reps = {}
    for key, group in buckets.items():
        selected = min(group or usable, key=lambda c: candidate_resource(c, "abs_rel") or float("inf"))
        reps[key] = {
            "arch": selected.get("cfg") or {},
            "metrics": selected.get("metrics") or {},
            "source": "search_results.json",
        }
    return reps


def load_candidate_arch(path: Path) -> dict[str, Any]:
    payload = load_yaml(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid arch yaml: {path}")
    if "arch" in payload:
        return {
            "arch": payload.get("arch") or {},
            "metrics": payload.get("metrics") or {},
            "source": path,
        }
    # Also accept a raw arch mapping.
    return {"arch": payload, "metrics": {}, "source": path}


def load_representative_archs(search_dir: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    rep_path = search_dir / "representative_archs.yaml"
    if rep_path.exists() and yaml is not None:
        reps = load_yaml(rep_path) or {}
        for key in ("small", "base", "large"):
            if key in reps:
                item = reps[key] or {}
                rows[key] = {
                    "arch": item.get("arch") or {},
                    "metrics": item.get("metrics") or {},
                    "source": rep_path,
                }

    for key in ("small", "base", "large"):
        path = search_dir / f"arch_{key}.yaml"
        if path.exists() and yaml is not None:
            rows[key] = load_candidate_arch(path)

    if not rows:
        results_path = search_dir / "search_results.json"
        if results_path.exists():
            data = json.loads(results_path.read_text(encoding="utf-8"))
            pareto = data.get("pareto") or []
            rows.update(select_representative_from_pareto(pareto))
            for item in rows.values():
                item["source"] = results_path
    return rows


def default_manual_arch() -> dict[str, dict[str, Any]]:
    return {
        "layer3": {"dim": 1024, "depth": 2, "heads": 64, "ffn_type": "mlp"},
        "layer2": {"dim": 512, "depth": 2, "heads": 32, "ffn_type": "mlp"},
        "layer1": {"dim": 256, "depth": 2, "heads": 16, "ffn_type": "mlp"},
        "layer0": {"dim": 128, "depth": 2, "heads": 8, "ffn_type": "mlp"},
    }


def arch_summary(arch: dict[str, Any]) -> str:
    layers = ["layer3", "layer2", "layer1", "layer0"]
    dims, depths, heads, ffns = [], [], [], []
    for layer in layers:
        cfg = arch.get(layer) or {}
        dims.append(str(cfg.get("dim", "-")))
        depths.append(str(cfg.get("depth", "-")))
        heads.append(str(cfg.get("heads", "-")))
        ffn = str(cfg.get("ffn_type", "-"))
        ffns.append({"mlp": "M", "convffn": "C", "gated_mlp": "G"}.get(ffn, ffn))
    return (
        f"Dims {'/'.join(dims)}; "
        f"Depths {'/'.join(depths)}; "
        f"Heads {'/'.join(heads)}; "
        f"FFN {'/'.join(ffns)}"
    )


def candidate_result_paths(key: str) -> list[Path]:
    aliases = {
        "manual": [
            "eval_matterport3d_pano360d",
            "eval_matterport3d_crf360",
            "eval_crf360_matterport3d",
            "eval_crf360d_matterport3d",
            "eval_manual_matterport3d",
        ],
        "small": [
            "eval_matterport3d_small",
            "eval_matterport3d_arch_small",
            "eval_arch_small",
            "eval_small",
            "eval_search_small",
        ],
        "base": [
            "eval_matterport3d",
            "eval_matterport3d_base",
            "eval_matterport3d_arch_base",
            "eval_arch_base",
            "eval_base",
            "eval_search_base",
        ],
        "large": [
            "eval_matterport3d_large",
            "eval_matterport3d_arch_large",
            "eval_arch_large",
            "eval_large",
            "eval_search_large",
        ],
    }
    return [PROJECT_ROOT / "tmp" / name / "result.txt" for name in aliases.get(key, [])]


def find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def parse_result_overrides(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError("--result must use key=/path/to/result.txt")
        key, path = item.split("=", 1)
        out[normalize_key(key)] = Path(path)
    return out


def csv_get(row: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in row and str(row[name]).strip():
            return row[name]
    lower = {normalize_key(k): v for k, v in row.items()}
    for name in names:
        value = lower.get(normalize_key(name))
        if value is not None and str(value).strip():
            return value
    return None


def load_costs(paths: list[Path]) -> dict[str, dict[str, float]]:
    costs: dict[str, dict[str, float]] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                params = to_float(csv_get(row, ("params_m", "Params (M)", "params", "param_m")))
                latency = to_float(csv_get(row, ("latency_ms", "Latency (ms)", "latency", "Latency")))
                values = {"params_m": params, "latency_ms": latency}
                keys = [
                    csv_get(row, ("key", "row_key")),
                    csv_get(row, ("variant",)),
                    csv_get(row, ("model", "Method", "method")),
                ]
                for key in keys:
                    norm = normalize_key(key)
                    if norm:
                        costs[norm] = values
    return costs


def lookup_cost(costs: dict[str, dict[str, float]], aliases: list[str]) -> dict[str, float]:
    for alias in aliases:
        values = costs.get(normalize_key(alias))
        if values:
            return values
    return {}


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    search_dir = args.search_dir if args.search_dir.is_absolute() else PROJECT_ROOT / args.search_dir
    result_overrides = parse_result_overrides(args.result)
    cost_paths = [p if p.is_absolute() else PROJECT_ROOT / p for p in args.cost_csv]
    costs = load_costs(cost_paths)

    rows: list[dict[str, Any]] = []

    manual_result = result_overrides.get("manual") or find_first_existing(candidate_result_paths("manual"))
    manual_cost = lookup_cost(costs, ["manual", "pano360d", "crf360d", "crf360_b5", "hybrid_panocrf", "crf360_manual_matterport3d"])
    manual_metrics = parse_result_txt(manual_result) if manual_result and manual_result.exists() else {}
    rows.append(
        {
            "key": "manual",
            "method": "Handcrafted-Pano360D",
            "arch": default_manual_arch(),
            "arch_source": "model defaults",
            "result_source": rel_path(manual_result) if manual_result else "",
            "metrics": manual_metrics,
            "objectives": manual_cost,
            "abs_rel_source": args.abs_rel_source,
        }
    )

    reps = load_representative_archs(search_dir)
    for key in ("base",):
        if key not in reps:
            continue
        item = reps[key]
        arch_metrics = dict(item.get("metrics") or {})
        result_path = result_overrides.get(key) or find_first_existing(candidate_result_paths(key))
        test_metrics = parse_result_txt(result_path) if result_path and result_path.exists() else {}
        rows.append(
            {
                "key": key,
                "method": "NAS-Pano360D",
                "arch": item.get("arch") or {},
                "arch_source": rel_path(Path(item["source"])),
                "result_source": rel_path(result_path) if result_path else "",
                "metrics": test_metrics,
                "objectives": arch_metrics,
                "abs_rel_source": args.abs_rel_source,
            }
        )
    return rows


def row_value(row: dict[str, Any], key: str) -> float | None:
    metrics = row.get("metrics") or {}
    objectives = row.get("objectives") or {}
    if key == "abs_rel":
        if row.get("abs_rel_source") == "search":
            return to_float(objectives.get("abs_rel", metrics.get("abs_rel")))
        return to_float(metrics.get("abs_rel", objectives.get("abs_rel")))
    if key in {"latency_ms", "params_m"}:
        return to_float(objectives.get(key, metrics.get(key)))
    return to_float(metrics.get(key))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "key",
        "method",
        "architecture",
        "abs_rel",
        "latency_ms",
        "params_m",
        "sq_rel",
        "rmse",
        "d1",
        "d2",
        "d3",
        "arch_source",
        "result_source",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "key": row["key"],
                    "method": row["method"],
                    "architecture": arch_summary(row.get("arch") or {}),
                    "abs_rel": row_value(row, "abs_rel"),
                    "latency_ms": row_value(row, "latency_ms"),
                    "params_m": row_value(row, "params_m"),
                    "sq_rel": row_value(row, "sq_rel"),
                    "rmse": row_value(row, "rmse"),
                    "d1": row_value(row, "d1"),
                    "d2": row_value(row, "d2"),
                    "d3": row_value(row, "d3"),
                    "arch_source": row.get("arch_source", ""),
                    "result_source": row.get("result_source", ""),
                }
            )


def render_markdown(rows: list[dict[str, Any]]) -> str:
    headers = ["Method", "Architecture", "Abs Rel↓", "Latency↓", "Params↓", "Sq Rel↓", "RMSE↓", "δ1↑", "δ2↑", "δ3↑"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["method"],
                    arch_summary(row.get("arch") or {}),
                    fmt_metric(row_value(row, "abs_rel")),
                    fmt_cost(row_value(row, "latency_ms")),
                    fmt_cost(row_value(row, "params_m")),
                    fmt_metric(row_value(row, "sq_rel")),
                    fmt_metric(row_value(row, "rmse")),
                    fmt_metric(row_value(row, "d1")),
                    fmt_metric(row_value(row, "d2")),
                    fmt_metric(row_value(row, "d3")),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def render_latex(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{ll|ccc|ccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Architecture} & \\multicolumn{3}{c|}{\\textbf{Search Objectives}} & \\multicolumn{5}{c}{\\textbf{Test Metrics}} \\\\",
        " &  & Abs Rel$\\downarrow$ & Latency$\\downarrow$ & Params$\\downarrow$ & Sq Rel$\\downarrow$ & RMSE$\\downarrow$ & $\\delta_1\\uparrow$ & $\\delta_2\\uparrow$ & $\\delta_3\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in rows:
        values = [
            latex_escape(row["method"]),
            latex_escape(arch_summary(row.get("arch") or {})),
            fmt_metric(row_value(row, "abs_rel")),
            fmt_cost(row_value(row, "latency_ms")),
            fmt_cost(row_value(row, "params_m")),
            fmt_metric(row_value(row, "sq_rel")),
            fmt_metric(row_value(row, "rmse")),
            fmt_metric(row_value(row, "d1")),
            fmt_metric(row_value(row, "d2")),
            fmt_metric(row_value(row, "d3")),
        ]
        if row["key"] == "base":
            lines.append("\\midrule")
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", type=Path, default=DEFAULT_SEARCH_DIR)
    parser.add_argument(
        "--result",
        action="append",
        default=[],
        help="Override evaluator result path as key=/path/to/result.txt. Keys: manual, small, base, large.",
    )
    parser.add_argument(
        "--cost-csv",
        type=Path,
        action="append",
        default=[
            PROJECT_ROOT / "tmp" / "model_cost" / "pano360d_matterport3d.csv",
            PROJECT_ROOT / "tmp" / "model_cost" / "crf360_manual_matterport3d.csv",
            PROJECT_ROOT / "tmp" / "model_cost" / "model_cost_summary.csv",
        ],
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--abs-rel-source",
        choices=("test", "search"),
        default="test",
        help="Use test result abs_rel by default; set to search to use arch-file search abs_rel for NAS rows.",
    )
    parser.add_argument("--caption", default="NAS ablation study on the Matterport3D dataset.")
    parser.add_argument("--label", default="tab:nas_ablation_matterport3d")
    args = parser.parse_args()

    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    rows = build_rows(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_latex(rows, args.caption, args.label), encoding="utf-8")
    output.with_suffix(".md").write_text(render_markdown(rows), encoding="utf-8")
    write_csv(output.with_suffix(".csv"), rows)

    print(f"Saved LaTeX table: {output}")
    print(f"Saved Markdown preview: {output.with_suffix('.md')}")
    print(f"Saved data CSV: {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
