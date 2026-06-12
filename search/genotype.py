from __future__ import annotations

import copy
import json
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence


LAYER_ORDER = ("layer3", "layer2", "layer1", "layer0")
FIELD_ORDER = ("dim", "depth", "heads", "ffn_type")


def normalize_config(cfg: Mapping) -> OrderedDict:
    out = OrderedDict()
    for layer in LAYER_ORDER:
        if layer not in cfg:
            raise KeyError(f"Missing layer '{layer}' in candidate config.")
        layer_cfg = cfg[layer]
        out[layer] = OrderedDict(
            [
                ("dim", int(layer_cfg["dim"])),
                ("depth", int(layer_cfg["depth"])),
                ("heads", int(layer_cfg["heads"])),
                ("ffn_type", str(layer_cfg.get("ffn_type", "mlp"))),
            ]
        )
    return out


def clone_config(cfg: Mapping) -> OrderedDict:
    return normalize_config(copy.deepcopy(cfg))


def encode_config(cfg: Mapping) -> List[Any]:
    cfg = normalize_config(cfg)
    vec: List[Any] = []
    for layer in LAYER_ORDER:
        for field in FIELD_ORDER:
            if field == "ffn_type":
                vec.append(str(cfg[layer][field]))
            else:
                vec.append(int(cfg[layer][field]))
    return vec


def decode_vector(vector: Sequence[Any]) -> OrderedDict:
    if len(vector) != len(LAYER_ORDER) * len(FIELD_ORDER):
        raise ValueError(
            f"Expected vector length {len(LAYER_ORDER) * len(FIELD_ORDER)}, got {len(vector)}."
        )
    out = OrderedDict()
    idx = 0
    for layer in LAYER_ORDER:
        out[layer] = OrderedDict()
        for field in FIELD_ORDER:
            if field == "ffn_type":
                out[layer][field] = str(vector[idx])
            else:
                out[layer][field] = int(vector[idx])
            idx += 1
    return out


def config_key(cfg: Mapping) -> str:
    return json.dumps(encode_config(cfg), separators=(",", ":"))


def config_to_flat_dict(cfg: Mapping) -> OrderedDict:
    cfg = normalize_config(cfg)
    flat = OrderedDict()
    for layer in LAYER_ORDER:
        for field in FIELD_ORDER:
            if field == "ffn_type":
                flat[f"{layer}_{field}"] = str(cfg[layer][field])
            else:
                flat[f"{layer}_{field}"] = int(cfg[layer][field])
    return flat


def config_from_flat_dict(flat: Mapping[str, Any]) -> OrderedDict:
    out = OrderedDict()
    for layer in LAYER_ORDER:
        out[layer] = OrderedDict()
        for field in FIELD_ORDER:
            key = f"{layer}_{field}"
            if field == "ffn_type":
                out[layer][field] = str(flat[key])
            else:
                out[layer][field] = int(flat[key])
    return out


def pretty_config(cfg: Mapping) -> str:
    cfg = normalize_config(cfg)
    chunks = []
    for layer in LAYER_ORDER:
        c = cfg[layer]
        chunks.append(f"{layer}(d={c['dim']},dep={c['depth']},h={c['heads']},ffn={c['ffn_type']})")
    return " | ".join(chunks)
