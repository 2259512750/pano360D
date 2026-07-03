from __future__ import annotations

ERP_ONLY_MODEL_NAMES = {
    "fixed_panocrf",
    "searched_panocrf",
    "hybrid_panocrf",
    "ablation_hybrid_panocrf",
    "supernet_panocrf",
    "supernet_hybrid_panocrf",
}


def resolve_roll_shifts(eval_tta_cfg, width: int):
    eval_tta_cfg = eval_tta_cfg or {}
    if not bool(eval_tta_cfg.get("enabled", False)):
        return [0]

    raw_shifts = eval_tta_cfg.get("roll_shifts", [0.0, 0.25, 0.5, 0.75])
    shifts = []
    for shift in raw_shifts:
        value = float(shift)
        if abs(value) < 1.0:
            pixels = int(round(value * width))
        else:
            pixels = int(round(value))
        pixels = pixels % width
        if pixels not in shifts:
            shifts.append(pixels)

    return shifts or [0]


def _forward_model(model, model_name: str, equi_inputs, cube_inputs=None, config=None):
    if config is not None:
        return model(equi_inputs, config=config)
    if model_name == "hybrid_panocrf":
        return model(equi_inputs)
    return model(equi_inputs, cube_inputs)


def forward_roll_tta_with_fn(forward_fn, equi_inputs, shifts=None, postprocess_fn=None):
    import torch

    shifts = shifts or [0]
    preds = []
    for shift in shifts:
        if shift == 0:
            rolled_equi = equi_inputs
        else:
            rolled_equi = torch.roll(equi_inputs, shifts=shift, dims=-1)

        outputs = forward_fn(rolled_equi)
        if postprocess_fn is not None:
            outputs = postprocess_fn(outputs, shift, rolled_equi)
        pred = outputs["pred_depth"]
        if shift != 0:
            pred = torch.roll(pred, shifts=-shift, dims=-1)
        preds.append(pred)

    if len(preds) == 1:
        return {"pred_depth": preds[0]}
    return {"pred_depth": torch.stack(preds, dim=0).mean(dim=0)}


def forward_roll_tta(
    model,
    model_name: str,
    equi_inputs,
    cube_inputs=None,
    shifts=None,
    config=None,
    postprocess_fn=None,
):
    shifts = shifts or [0]
    if len(shifts) > 1 and model_name not in ERP_ONLY_MODEL_NAMES:
        raise ValueError(
            f"Roll TTA is only enabled for ERP-only models, got model_name={model_name!r}. "
            "Cube-input models need cube views regenerated after each panorama roll."
        )

    return forward_roll_tta_with_fn(
        lambda rolled_equi: _forward_model(model, model_name, rolled_equi, cube_inputs=None, config=config),
        equi_inputs,
        shifts=shifts,
        postprocess_fn=postprocess_fn,
    )
