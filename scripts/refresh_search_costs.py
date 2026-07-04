#!/usr/bin/env python3
"""Refresh params/latency metrics for an existing NAS search archive.

This does not re-run validation accuracy.  It reads search_results.json,
recomputes architecture cost metrics from saved candidate configs, and exports
a new search bundle with refreshed arch_rank_*.yaml and arch_small/base/large.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import torch

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networks  # noqa: F401,E402
import networks.supernet_panocrf  # noqa: F401,E402
from networks.models import make  # noqa: E402
from search.engine import Candidate, NSGA2Engine  # noqa: E402
from search.evo_search import load_search_config  # noqa: E402
from search.export_arch import export_search_bundle  # noqa: E402
from search.genotype import config_key, normalize_config  # noqa: E402
from search.latency import measure_latency_ms  # noqa: E402
from search.objectives import build_param_counter  # noqa: E402


def disable_pretrained_downloads() -> None:
    """Avoid network access when constructing the supernet for cost refresh."""
    try:
        import timm

        original_create_model = timm.create_model

        def create_model_no_pretrained(*args, **kwargs):
            kwargs["pretrained"] = False
            return original_create_model(*args, **kwargs)

        timm.create_model = create_model_no_pretrained
    except Exception:
        pass

    original_hub_load = torch.hub.load

    def hub_load_no_pretrained(repo_or_dir, model, *args, **kwargs):
        kwargs["pretrained"] = False
        try:
            import timm

            if isinstance(repo_or_dir, str) and "gen-efficientnet" in repo_or_dir:
                return timm.create_model(model, pretrained=False)
        except Exception:
            pass
        return original_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = hub_load_no_pretrained


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def unique_by_config(candidates: Iterable[dict]) -> list[dict]:
    unique = {}
    for cand in candidates:
        key = config_key(cand["cfg"])
        unique[key] = cand
    return list(unique.values())


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    return torch.device(name)


def build_cost_model(config: dict, device: torch.device):
    model = make(config["model"]).to(device).eval()
    return model


def candidate_to_engine_candidate(cand: dict, objective_keys: list[str]) -> Candidate:
    cfg = normalize_config(cand["cfg"])
    metrics = dict(cand.get("metrics", {}))
    objectives = tuple(float(metrics.get(key, float("inf"))) for key in objective_keys)
    return Candidate(
        cfg=cfg,
        metrics=metrics,
        objectives=objectives,
        key=config_key(cfg),
        rank=cand.get("rank"),
        crowding=float(cand.get("crowding", 0.0) or 0.0),
        generation=int(cand.get("generation", 0) or 0),
        meta=dict(cand.get("meta", {})),
    )


def rank_and_export(candidates: list[dict], objective_keys: list[str]) -> list[dict]:
    engine_candidates = [candidate_to_engine_candidate(c, objective_keys) for c in candidates]
    fronts = NSGA2Engine.non_dominated_sort(engine_candidates)
    for front in fronts:
        NSGA2Engine.assign_crowding(front)
    return [c.to_dict() for c in engine_candidates]


def pareto_from(candidates: list[dict], objective_keys: list[str]) -> list[dict]:
    engine_candidates = [candidate_to_engine_candidate(c, objective_keys) for c in candidates]
    fronts = NSGA2Engine.non_dominated_sort(engine_candidates)
    for front in fronts:
        NSGA2Engine.assign_crowding(front)
    pareto = fronts[0] if fronts else []
    pareto = sorted(pareto, key=lambda c: tuple(c.objectives))
    return [c.to_dict() for c in pareto]


def refresh_candidates(
    candidates: list[dict],
    count_params_fn,
    model,
    device: torch.device,
    input_shape,
    warmup: int,
    iters: int,
    use_amp: bool,
    skip_latency: bool,
) -> list[dict]:
    cache: dict[str, dict] = {}
    iterator = candidates
    if tqdm is not None:
        iterator = tqdm(candidates, desc="Refresh costs", dynamic_ncols=True)

    refreshed = []
    for cand in iterator:
        cfg = normalize_config(cand["cfg"])
        key = config_key(cfg)
        if key not in cache:
            costs = dict(count_params_fn(cfg))
            if not skip_latency:
                costs.update(
                    measure_latency_ms(
                        model,
                        cfg,
                        input_shape=input_shape,
                        device=device,
                        warmup=warmup,
                        iters=iters,
                        use_amp=use_amp,
                    )
                )
            cache[key] = costs

        new_cand = copy.deepcopy(cand)
        metrics = dict(new_cand.get("metrics", {}))
        metrics.update(cache[key])
        new_cand["cfg"] = cfg
        new_cand["metrics"] = metrics
        refreshed.append(new_cand)
    return refreshed


def remap_candidates(original: list[dict], refreshed_by_key: dict[str, dict]) -> list[dict]:
    out = []
    for cand in original:
        key = config_key(cand["cfg"])
        out.append(copy.deepcopy(refreshed_by_key.get(key, cand)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh NAS search params/latency from saved architectures.")
    parser.add_argument("--config", required=True, help="Search yaml, e.g. configs/search_matterport3d/search.yaml")
    parser.add_argument("--search-dir", default=None, help="Directory containing search_results.json. Default: search.save_dir")
    parser.add_argument("--output-dir", default=None, help="Where to write refreshed bundle. Default: <search-dir>_refreshed_costs")
    parser.add_argument("--scope", choices=("pareto", "history"), default="pareto",
                        help="pareto is fast and refreshes current archive; history refreshes all evaluated candidates.")
    parser.add_argument("--skip-latency", action="store_true", help="Only refresh parameter metrics.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--amp", action="store_true", help="Use AMP for latency measurement.")
    parser.add_argument("--allow-pretrained-download", action="store_true")
    parser.add_argument("--export-top-k", type=int, default=None)
    args = parser.parse_args()

    if not args.allow_pretrained_download:
        disable_pretrained_downloads()

    config = load_search_config(args.config)
    search_cfg = dict(config.get("search", {}) or {})
    search_dir = Path(args.search_dir or search_cfg.get("save_dir", "./tmp/search_results"))
    results_path = search_dir / "search_results.json"
    results = load_json(results_path)

    output_dir = Path(args.output_dir or f"{search_dir}_refreshed_costs")
    objective_keys = list(search_cfg.get("objective_keys", ["abs_rel", "params_m", "latency_ms"]))

    device = resolve_device(args.device)
    model = build_cost_model(config, device)
    count_params_fn = build_param_counter(model)

    val_args = config.get("val_dataset", {}).get("args", {}) or {}
    batch_size = int(args.batch_size or search_cfg.get("latency_batch_size", 1))
    height = int(args.height or val_args.get("height", 512))
    width = int(args.width or val_args.get("width", 1024))
    warmup = int(args.warmup if args.warmup is not None else search_cfg.get("latency_warmup", 20))
    iters = int(args.iters if args.iters is not None else search_cfg.get("latency_iters", 50))
    use_amp = bool(args.amp or search_cfg.get("amp", True)) and device.type == "cuda"
    input_shape = (batch_size, 3, height, width)

    if args.scope == "history":
        source = unique_by_config(results.get("history", []))
    else:
        source = unique_by_config(results.get("pareto", []))
    if not source:
        raise ValueError(f"No candidates found for scope={args.scope!r} in {results_path}")

    refreshed_source = refresh_candidates(
        source,
        count_params_fn=count_params_fn,
        model=model,
        device=device,
        input_shape=input_shape,
        warmup=warmup,
        iters=iters,
        use_amp=use_amp,
        skip_latency=bool(args.skip_latency),
    )
    refreshed_by_key = {config_key(c["cfg"]): c for c in refreshed_source}

    new_results = copy.deepcopy(results)
    if args.scope == "history":
        history = rank_and_export(refreshed_source, objective_keys)
        population = rank_and_export(remap_candidates(results.get("population", []), refreshed_by_key), objective_keys)
        new_results["history"] = history
        new_results["population"] = population
        new_results["final_pareto"] = pareto_from(population, objective_keys)
        new_results["pareto"] = pareto_from(history, objective_keys)
    else:
        # Fast path for paper-table/representative refresh.  It keeps the old
        # archive membership and refreshes the costs of those architectures.
        pareto = rank_and_export(refreshed_source, objective_keys)
        new_results["pareto"] = sorted(pareto, key=lambda c: tuple(c.get("objectives", [])))
        new_results["final_pareto"] = remap_candidates(results.get("final_pareto", []), refreshed_by_key)
        new_results["population"] = remap_candidates(results.get("population", []), refreshed_by_key)
        new_results["history"] = remap_candidates(results.get("history", []), refreshed_by_key)

    new_results["cost_refresh"] = {
        "source": str(results_path),
        "scope": args.scope,
        "skip_latency": bool(args.skip_latency),
        "input_shape": list(input_shape),
        "warmup": warmup,
        "iters": iters,
        "amp": use_amp,
        "note": "Validation accuracy was not recomputed.",
    }

    export_search_bundle(
        new_results,
        output_dir,
        top_k=int(args.export_top_k if args.export_top_k is not None else search_cfg.get("export_top_k", 10)),
        export_representatives=bool(search_cfg.get("export_representatives", True)),
        representative_resource_key=search_cfg.get("representative_resource_key", "auto"),
    )
    print(f"Refreshed search bundle saved to: {output_dir}")


if __name__ == "__main__":
    main()
