from .stanford2d3d import Stanford2D3D
from .matterport3d import Matterport3D
from .structured3d import Structured3D
from .holicity import Holicity


DATASET_REGISTRY = {
    "stanford2d3d": Stanford2D3D,
    "matterport3d": Matterport3D,
    "structured3d": Structured3D,
    "holicity": Holicity,
}


def build_dataset_from_config(dataset_cfg, is_training=False, model_args=None):
    """Build a dataset while forwarding dataset-specific optional args."""
    name = dataset_cfg["name"]
    if name not in DATASET_REGISTRY:
        raise KeyError(f"Unsupported dataset {name!r}. Available: {sorted(DATASET_REGISTRY)}")

    args = dict(dataset_cfg.get("args", {}) or {})
    model_args = dict(model_args or {})
    for key in ("min_depth", "max_depth"):
        if key not in args and key in model_args:
            args[key] = model_args[key]

    height = args.pop("height", 512)
    width = args.pop("width", 1024)
    augment_color = args.pop("augment_color", args.pop("color_augmentation", True))
    augment_flip = args.pop("augment_flip", args.pop("LR_filp_augmentation", True))
    augment_rotation = args.pop("augment_rotation", args.pop("yaw_rotation_augmentation", True))
    repeat = args.pop("repeat", 1)

    return DATASET_REGISTRY[name](
        dataset_cfg["root_path"],
        dataset_cfg["list_path"],
        height,
        width,
        augment_color,
        augment_flip,
        augment_rotation,
        repeat=repeat,
        is_training=is_training,
        **args,
    )
