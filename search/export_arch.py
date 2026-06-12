from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml

from .genotype import config_to_flat_dict, normalize_config
import numpy as np
import torch

def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        return obj.detach().cpu().tolist()
    else:
        return obj

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def export_candidate_yaml(candidate: Mapping, out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": normalize_config(candidate["cfg"]),
        "metrics": dict(candidate["metrics"]),
        "objectives": list(candidate.get("objectives", [])),
        "rank": candidate.get("rank"),
        "crowding": candidate.get("crowding"),
        "generation": candidate.get("generation"),
        "meta": dict(candidate.get("meta", {})),
    }
    payload = to_builtin(payload)
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def export_representative_archs(representatives: Mapping[str, Mapping], out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name, cand in representatives.items():
        payload[name] = {
            "arch": normalize_config(cand["cfg"]),
            "metrics": dict(cand["metrics"]),
            "objectives": list(cand.get("objectives", [])),
            "rank": cand.get("rank"),
            "crowding": cand.get("crowding"),
            "generation": cand.get("generation"),
            "selection": dict(cand.get("selection", {})),
        }
    payload = to_builtin(payload)
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def export_json(data, out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def export_csv(candidates: Sequence[Mapping], out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cand in candidates:
        row = {}
        row.update(config_to_flat_dict(cand["cfg"]))
        row.update(cand["metrics"])
        row["rank"] = cand.get("rank")
        row["crowding"] = cand.get("crowding")
        row["generation"] = cand.get("generation")
        rows.append(row)

    fieldnames = []
    if rows:
        fieldnames = list(rows[0].keys())
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _finite_metric(cand: Mapping, metric_key: str):
    value = cand.get("metrics", {}).get(metric_key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(value):
        return value
    return None


def _resource_metric_key(candidates: Sequence[Mapping], preferred: str = "auto") -> str:
    if preferred != "auto":
        if any(_finite_metric(cand, preferred) is not None for cand in candidates):
            return preferred
        raise ValueError(f"Requested representative_resource_key={preferred!r}, but no finite values were found.")
    for key in ("latency_ms", "params_m"):
        if any(_finite_metric(cand, key) is not None for cand in candidates):
            return key
    return "params_m"


def _best_by_accuracy(candidates: Sequence[Mapping]):
    return min(candidates, key=lambda c: float(c.get("metrics", {}).get("abs_rel", float("inf"))))


def select_representative_archs(candidates: Sequence[Mapping], resource_key: str = "auto"):
    candidates = list(candidates)
    if not candidates:
        return {}

    metric_key = _resource_metric_key(candidates, resource_key)
    usable = [cand for cand in candidates if _finite_metric(cand, metric_key) is not None]
    if not usable:
        usable = list(candidates)

    usable.sort(key=lambda c: (_finite_metric(c, metric_key) if _finite_metric(c, metric_key) is not None else float("inf")))
    n = len(usable)
    bins = {
        "small": usable[: max(1, math.ceil(n / 3))],
        "base": usable[n // 3: max(n // 3 + 1, math.ceil(2 * n / 3))],
        "large": usable[max(0, (2 * n) // 3):],
    }

    representatives = {}
    seen_keys = set()
    for name, group in bins.items():
        if not group:
            group = usable
        selected = _best_by_accuracy(group)
        cand = dict(selected)
        resource_values = [_finite_metric(x, metric_key) for x in group]
        resource_values = [x for x in resource_values if x is not None]
        cand["selection"] = {
            "bucket": name,
            "resource_metric": metric_key,
            "resource_min": min(resource_values) if resource_values else None,
            "resource_max": max(resource_values) if resource_values else None,
            "rule": "lowest abs_rel within the resource tercile",
        }
        representatives[name] = cand
        seen_keys.add(json.dumps(config_to_flat_dict(cand["cfg"]), sort_keys=True, default=str))

    return representatives


def export_search_bundle(
    results: Mapping,
    out_dir,
    top_k: int = 5,
    export_representatives: bool = True,
    representative_resource_key: str = "auto",
):
    out_dir = ensure_dir(out_dir)
    export_json(results, out_dir / "search_results.json")
    export_csv(results.get("pareto", []), out_dir / "pareto_front.csv")
    export_csv(results.get("final_pareto", []), out_dir / "final_pareto_front.csv")
    export_csv(results.get("population", []), out_dir / "final_population.csv")
    export_csv(results.get("history", []), out_dir / "all_evaluated.csv")

    pareto = list(results.get("pareto", []))
    for idx, cand in enumerate(pareto[: int(top_k)]):
        export_candidate_yaml(cand, out_dir / f"arch_rank_{idx + 1}.yaml")

    representatives = select_representative_archs(pareto, representative_resource_key) if export_representatives else {}
    if representatives:
        export_representative_archs(representatives, out_dir / "representative_archs.yaml")
        for name, cand in representatives.items():
            export_candidate_yaml(cand, out_dir / f"arch_{name}.yaml")
