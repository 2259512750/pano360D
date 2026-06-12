from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch
import yaml

from search.engine import NSGA2Engine
from search.export_arch import export_search_bundle
from search.objectives import build_dataset_and_loader, build_param_counter, evaluate_candidate


_LATENCY_OBJECTIVE_KEYS = {
    "latency_ms",
    "latency_ms_median",
    "latency_ms_min",
    "latency_ms_max",
}


def deep_update(base: Dict[str, Any], updates: Mapping[str, Any]) -> Dict[str, Any]:
    for k, v in updates.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


class SearchRunner:
    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        self.search_cfg = dict(self.config.get("search", {}))
        self.seed = int(self.search_cfg.get("random_seed", 3407))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(self.search_cfg.get("amp", True) and self.device.type == "cuda")
        self.use_latency = bool(self.search_cfg.get("use_latency", True))
        self.depth_min = float(self.config["model"]["args"].get("min_depth", 0.1))
        self.depth_max = float(self.config["model"]["args"].get("max_depth", 10.0))
        self.eval_depth_cfg = dict(self.config.get("eval_depth", {}) or {})
        self.eval_align_cfg = dict(self.config.get("eval_align", {}) or {})
        self.eval_median_align = bool(self.eval_align_cfg.get("enabled", self.config.get("median_align", True)))
        self.eval_align_mode = str(self.eval_align_cfg.get("mode", "scale_shift" if self.eval_median_align else "none"))
        self.eval_align_fit_min_depth = self.eval_align_cfg.get("fit_min_depth", None)
        self.eval_align_fit_max_depth = self.eval_align_cfg.get("fit_max_depth", None)
        if self.eval_align_fit_min_depth is not None:
            self.eval_align_fit_min_depth = float(self.eval_align_fit_min_depth)
        if self.eval_align_fit_max_depth is not None:
            self.eval_align_fit_max_depth = float(self.eval_align_fit_max_depth)
        self.metric_min_depth = float(self.eval_depth_cfg.get("min_depth", self.depth_min))
        self.metric_max_depth = float(self.eval_depth_cfg.get("max_depth", self.depth_max))
        raw_objective_keys = list(self.search_cfg.get("objective_keys", ["abs_rel", "params_m", "latency_ms"]))
        self.objective_keys = self._sanitize_objective_keys(raw_objective_keys)

        self.val_dataset, self.val_loader = build_dataset_and_loader(self.config)
        self.model, self.model_ref = self._build_model()
        self.count_params_fn = build_param_counter(self.model_ref)
        self.eval_cache: Dict[str, Dict] = {}

    def _sanitize_objective_keys(self, objective_keys):
        deduped = []
        seen = set()
        for key in objective_keys:
            if key not in seen:
                deduped.append(key)
                seen.add(key)

        if self.use_latency:
            return deduped

        filtered = [k for k in deduped if k not in _LATENCY_OBJECTIVE_KEYS]
        removed = [k for k in deduped if k in _LATENCY_OBJECTIVE_KEYS]
        if removed:
            print(
                f"[Search] use_latency=False, removed latency objectives from objective_keys: {removed}",
                flush=True,
            )

        if not filtered:
            filtered = ["abs_rel", "params_m"]
            print(
                "[Search] objective_keys became empty after removing latency objectives; "
                "falling back to ['abs_rel', 'params_m']",
                flush=True,
            )
        return filtered

    def _build_model(self):
        from networks.models import make

        model = make(self.config["model"])
        model.to(self.device)

        ckpt_path = self.config.get("supernet_checkpoint") or self.config.get("load_weights_dir")
        if ckpt_path is None:
            raise ValueError("Please provide 'supernet_checkpoint' in the search config.")
        self._load_checkpoint(model, ckpt_path)

        # Accuracy evaluation can optionally use DataParallel if multiple GPUs are visible.
        use_dp = bool(self.search_cfg.get("use_data_parallel", False) and torch.cuda.device_count() > 1)
        if use_dp:
            print(f"[Search] Using DataParallel on {torch.cuda.device_count()} GPUs for validation evaluation.")
            model = torch.nn.DataParallel(model)
            model_ref = model.module
        else:
            model_ref = model
        return model, model_ref

    def _resolve_ckpt_file(self, ckpt_path: str) -> str:
        p = Path(os.path.expanduser(ckpt_path))
        if p.is_dir():
            maybe = p / "model.pth"
            if not maybe.exists():
                raise FileNotFoundError(f"Could not find model.pth under checkpoint dir: {p}")
            return str(maybe)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
        return str(p)

    def _load_checkpoint(self, model, ckpt_path: str):
        ckpt_file = self._resolve_ckpt_file(ckpt_path)
        print(f"[Search] Loading supernet checkpoint from: {ckpt_file}")
        state = torch.load(ckpt_file, map_location="cpu")
        if not isinstance(state, dict):
            raise TypeError(f"Unexpected checkpoint type: {type(state)}")
        state = {k: v for k, v in state.items() if k != "epoch"}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[Search] load_state_dict done. missing={len(missing)}, unexpected={len(unexpected)}")
        allow_partial = bool(self.search_cfg.get("allow_partial_checkpoint", False))
        if (missing or unexpected) and not allow_partial:
            raise RuntimeError(
                "Search checkpoint is incompatible with the current supernet. "
                f"missing={len(missing)}, unexpected={len(unexpected)}. "
                f"First missing: {missing[:20]}. First unexpected: {unexpected[:20]}. "
                "Set search.allow_partial_checkpoint=true only if this is intentional."
            )
        model.eval()

    def evaluate_fn(self, cfg, cache=None):
        cache = self.eval_cache if cache is None else cache
        latency_batch = int(self.search_cfg.get("latency_batch_size", 1))
        height = int(self.config["val_dataset"]["args"]["height"])
        width = int(self.config["val_dataset"]["args"]["width"])
        return evaluate_candidate(
            model=self.model,
            model_ref=self.model_ref,
            loader=self.val_loader,
            cfg=cfg,
            device=self.device,
            count_params_fn=self.count_params_fn,
            cache=cache,
            max_eval_batches=self.search_cfg.get("max_eval_batches", None),
            use_amp=self.use_amp,
            depth_min=self.metric_min_depth,
            depth_max=self.metric_max_depth,
            use_latency=self.use_latency,
            latency_input_shape=(latency_batch, 3, height, width),
            latency_warmup=int(self.search_cfg.get("latency_warmup", 30)),
            latency_iters=int(self.search_cfg.get("latency_iters", 80)),
            median_align=self.eval_median_align,
            align_mode=self.eval_align_mode,
            align_fit_min_depth=self.eval_align_fit_min_depth,
            align_fit_max_depth=self.eval_align_fit_max_depth,
        )

    def run(self):
        engine = NSGA2Engine(
            model_ref=self.model_ref,
            evaluate_fn=self.evaluate_fn,
            objective_keys=self.objective_keys,
            population_size=int(self.search_cfg.get("population_size", 48)),
            generations=int(self.search_cfg.get("generations", 50)),
            crossover_prob=float(self.search_cfg.get("crossover_prob", 0.9)),
            mutation_prob=float(self.search_cfg.get("mutation_prob", 0.1)),
            tournament_size=int(self.search_cfg.get("tournament_size", 2)),
            seed=self.seed,
            keep_initial_extremes=bool(self.search_cfg.get("keep_initial_extremes", True)),
        )
        results = engine.run()
        out_dir = self.search_cfg.get("save_dir", "./tmp/search_results")
        export_search_bundle(
            results,
            out_dir,
            top_k=int(self.search_cfg.get("export_top_k", 5)),
            export_representatives=bool(self.search_cfg.get("export_representatives", True)),
            representative_resource_key=self.search_cfg.get("representative_resource_key", "auto"),
        )
        print(f"[Search] Results exported to: {out_dir}")
        return results


def load_search_config(path: str) -> Dict[str, Any]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise TypeError(f"Search config must be a mapping, got {type(cfg)}")

    if "base_config" in cfg and cfg["base_config"]:
        base_path = (path.parent / cfg["base_config"]).resolve()
        with open(base_path, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f)
        if not isinstance(base_cfg, dict):
            raise TypeError(f"Base config must be a mapping, got {type(base_cfg)}")
        merged = deep_update(copy.deepcopy(base_cfg), {k: v for k, v in cfg.items() if k != "base_config"})
        cfg = merged

    return cfg


def run_search(config_or_path):
    cfg = load_search_config(config_or_path) if isinstance(config_or_path, (str, os.PathLike)) else dict(config_or_path)
    runner = SearchRunner(cfg)
    return runner.run()
