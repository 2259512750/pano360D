from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable


DEFAULT_METRICS = ("abs_rel", "params_m", "latency_ms")


def _load_results(path: Path):
    if path.is_dir():
        path = path / "search_results.json"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find search_results.json: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f), path


def _metric_value(candidate: dict, metric: str):
    metrics = candidate.get("metrics", {}) or {}
    if metric in metrics:
        value = metrics[metric]
    elif metric.startswith("objective_"):
        idx = int(metric.split("_", 1)[1])
        value = candidate.get("objectives", [])[idx]
    else:
        value = None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _points(candidates: Iterable[dict], metric_names: tuple[str, ...]):
    rows = []
    for candidate in candidates or []:
        values = [_metric_value(candidate, metric) for metric in metric_names]
        if all(value is not None for value in values):
            rows.append((candidate, values))
    return rows


def _non_dominated(candidates: list[dict], metric_names: tuple[str, ...]):
    """Compute a minimization Pareto front for fallback final-population plotting."""
    rows = _points(candidates, metric_names)
    front = []
    for idx, (cand, values) in enumerate(rows):
        dominated = False
        for jdx, (_, other) in enumerate(rows):
            if idx == jdx:
                continue
            no_worse = all(o <= v for o, v in zip(other, values))
            strictly_better = any(o < v for o, v in zip(other, values))
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(cand)
    return front


def _label(metric: str):
    labels = {
        "abs_rel": "Abs Rel ↓",
        "params_m": "Params (M) ↓",
        "latency_ms": "Latency (ms) ↓",
        "decoder_params_m": "Decoder Params (M) ↓",
        "sq_rel": "Sq Rel ↓",
        "rmse": "RMSE ↓",
        "rms": "RMSE ↓",
    }
    return labels.get(metric, metric)


def _import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "This script requires matplotlib. Install it in the active environment, "
            "for example: pip install matplotlib"
        ) from exc
    return plt


def _save_2d(fig, ax, out_file: Path):
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    print(f"Saved: {out_file}")


def plot_2d(results: dict, metric_names: tuple[str, ...], out_file: Path, title: str, show_final: bool):
    plt = _import_pyplot()

    history = _points(results.get("history", []), metric_names)
    pareto = _points(results.get("pareto", []), metric_names)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    if history:
        xs = [values[0] for _, values in history]
        ys = [values[1] for _, values in history]
        ax.scatter(xs, ys, s=14, c="#b8b8b8", alpha=0.35, linewidths=0, label=f"Evaluated ({len(history)})")

    if pareto:
        pareto_sorted = sorted(pareto, key=lambda row: (row[1][0], row[1][1]))
        xs = [values[0] for _, values in pareto_sorted]
        ys = [values[1] for _, values in pareto_sorted]
        ax.plot(xs, ys, color="#d62728", linewidth=1.8, alpha=0.9, label="Global Pareto line")
        ax.scatter(xs, ys, s=34, c="#d62728", edgecolors="white", linewidths=0.5, label=f"Global Pareto ({len(pareto)})")

    if show_final:
        final = results.get("final_pareto") or _non_dominated(results.get("population", []), metric_names)
        final_rows = _points(final, metric_names)
        if final_rows:
            xs = [values[0] for _, values in final_rows]
            ys = [values[1] for _, values in final_rows]
            ax.scatter(xs, ys, s=46, c="#1f77b4", marker="x", linewidths=1.4, label=f"Final-gen Pareto ({len(final_rows)})")

    ax.set_xlabel(_label(metric_names[0]))
    ax.set_ylabel(_label(metric_names[1]))
    ax.set_title(title)
    _save_2d(fig, ax, out_file)


def plot_3d(results: dict, metric_names: tuple[str, ...], out_file: Path, title: str, show_final: bool, surface: bool):
    plt = _import_pyplot()

    history = _points(results.get("history", []), metric_names)
    pareto = _points(results.get("pareto", []), metric_names)

    fig = plt.figure(figsize=(8.2, 6.4))
    ax = fig.add_subplot(111, projection="3d")

    if history:
        xs = [values[0] for _, values in history]
        ys = [values[1] for _, values in history]
        zs = [values[2] for _, values in history]
        ax.scatter(xs, ys, zs, s=10, c="#b8b8b8", alpha=0.22, depthshade=False, label=f"Evaluated ({len(history)})")

    if pareto:
        xs = [values[0] for _, values in pareto]
        ys = [values[1] for _, values in pareto]
        zs = [values[2] for _, values in pareto]
        if surface and len(pareto) >= 4:
            try:
                ax.plot_trisurf(xs, ys, zs, color="#d62728", alpha=0.18, linewidth=0.2, edgecolor="#d62728")
            except Exception as exc:
                print(f"Warning: failed to draw trisurf ({exc}); fallback to scatter only.")
        ax.scatter(xs, ys, zs, s=36, c="#d62728", edgecolors="white", linewidths=0.45, depthshade=False, label=f"Global Pareto ({len(pareto)})")

    if show_final:
        final = results.get("final_pareto") or _non_dominated(results.get("population", []), metric_names)
        final_rows = _points(final, metric_names)
        if final_rows:
            xs = [values[0] for _, values in final_rows]
            ys = [values[1] for _, values in final_rows]
            zs = [values[2] for _, values in final_rows]
            ax.scatter(xs, ys, zs, s=52, c="#1f77b4", marker="x", linewidths=1.4, depthshade=False, label=f"Final-gen Pareto ({len(final_rows)})")

    ax.set_xlabel(_label(metric_names[0]))
    ax.set_ylabel(_label(metric_names[1]))
    ax.set_zlabel(_label(metric_names[2]))
    ax.set_title(title)
    ax.view_init(elev=24, azim=-55)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    print(f"Saved: {out_file}")


def plot_summary(results: dict, out_file: Path, title: str):
    plt = _import_pyplot()

    summary = results.get("summary", []) or []
    rows = [
        (
            int(item.get("generation", idx)),
            int(item.get("pareto_size", 0)),
            item.get("best", {}).get("abs_rel"),
        )
        for idx, item in enumerate(summary)
    ]
    rows = [(g, s, float(a)) for g, s, a in rows if a is not None and math.isfinite(float(a))]
    if not rows:
        return

    generations = [row[0] for row in rows]
    pareto_sizes = [row[1] for row in rows]
    best_abs = [row[2] for row in rows]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.8))
    ax1.plot(generations, best_abs, color="#d62728", linewidth=1.8, label="Best Abs Rel")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Best Abs Rel ↓", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.grid(True, alpha=0.25, linewidth=0.8)

    ax2 = ax1.twinx()
    ax2.plot(generations, pareto_sizes, color="#1f77b4", linewidth=1.4, alpha=0.9, label="Pareto Size")
    ax2.set_ylabel("Pareto Size", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    print(f"Saved: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Plot NSGA-II Pareto front from search_results.json.")
    parser.add_argument(
        "--input",
        default="./tmp/search_matterport3d",
        help="Search output directory or path to search_results.json.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        help="Two or three metric keys to plot. Default: abs_rel params_m latency_ms.",
    )
    parser.add_argument("--output", default=None, help="Output image path. Default: <search_dir>/pareto_front.png.")
    parser.add_argument("--title", default=None, help="Figure title.")
    parser.add_argument("--no-final", action="store_true", help="Do not overlay final-generation Pareto points.")
    parser.add_argument("--no-surface", action="store_true", help="Disable translucent trisurf for 3D plots.")
    parser.add_argument("--summary", action="store_true", help="Also save generation summary curve.")
    args = parser.parse_args()

    metric_names = tuple(args.metrics)
    if len(metric_names) not in {2, 3}:
        raise ValueError("--metrics must contain either 2 or 3 metric names.")

    results, input_path = _load_results(Path(args.input))
    out_file = Path(args.output) if args.output else input_path.with_name("pareto_front.png")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    title = args.title or f"Pareto Front: {input_path.parent.name}"
    if len(metric_names) == 2:
        plot_2d(results, metric_names, out_file, title, show_final=not args.no_final)
    else:
        plot_3d(
            results,
            metric_names,
            out_file,
            title,
            show_final=not args.no_final,
            surface=not args.no_surface,
        )

    if args.summary:
        plot_summary(results, out_file.with_name(out_file.stem + "_summary.png"), title=f"Search Summary: {input_path.parent.name}")


if __name__ == "__main__":
    main()
