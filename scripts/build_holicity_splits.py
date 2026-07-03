from __future__ import annotations

import argparse
from pathlib import Path


def _depth_candidates_for_rgb(root: Path, rgb_rel: Path):
    parts = list(rgb_rel.parts)
    if not parts or parts[0] != "pan512":
        raise ValueError(f"Unexpected Holicity RGB path: {rgb_rel}")
    parts[0] = "panorama-depth"
    stem = Path(parts[-1]).stem
    candidates = []
    for quality in ("LD", "HD"):
        candidate_parts = list(parts)
        candidate_parts[-1] = f"{stem}_{quality}_dpth.npz"
        candidates.append(root / Path(*candidate_parts))
    return candidates


def _depth_path_for_rgb(root: Path, rgb_rel: Path) -> Path | None:
    for depth_path in _depth_candidates_for_rgb(root, rgb_rel):
        if depth_path.is_file():
            return depth_path
    return None


def collect_pairs(root: Path, source_splits):
    pairs = []
    for split in source_splits:
        rgb_root = root / "pan512" / split
        if not rgb_root.is_dir():
            print(f"[Warn] Missing RGB split folder: {rgb_root}")
            continue
        for rgb_path in sorted(rgb_root.rglob("*.jpg")):
            rgb_rel = rgb_path.relative_to(root)
            depth_path = _depth_path_for_rgb(root, rgb_rel)
            if depth_path is not None:
                pairs.append((rgb_rel.as_posix(), depth_path.relative_to(root).as_posix()))
            else:
                candidates = ", ".join(path.as_posix() for path in _depth_candidates_for_rgb(root, rgb_rel))
                print(f"[Warn] Missing depth for {rgb_rel}. Tried: {candidates}")
    return pairs


def write_list(path: Path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rgb_rel, depth_rel in pairs:
            f.write(f"{rgb_rel} {depth_rel}\n")


def main():
    parser = argparse.ArgumentParser(description="Build Holicity split lists from source train/val folders.")
    parser.add_argument("--root", default="/workspace/datasets/holicity", help="Holicity dataset root.")
    parser.add_argument("--out-dir", default="datasets", help="Output directory for split txt files.")
    parser.add_argument("--prefix", default="holicity", help="Output file prefix.")
    parser.add_argument("--train-source", default="train", help="Source folder under pan512/ for training samples.")
    parser.add_argument("--val-source", default="val", help="Source folder under pan512/ for validation/test samples.")
    parser.add_argument(
        "--source-splits",
        nargs="+",
        default=None,
        help=(
            "Deprecated compatibility option. If set, randomly splitting is no longer performed; "
            "the first value is used as train-source and the second value, if present, as val-source."
        ),
    )
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    if args.source_splits:
        args.train_source = args.source_splits[0]
        args.val_source = args.source_splits[1] if len(args.source_splits) > 1 else args.val_source

    train_pairs = collect_pairs(root, [args.train_source])
    val_pairs = collect_pairs(root, [args.val_source])
    if not train_pairs:
        raise RuntimeError(f"No paired Holicity train samples found under {root / 'pan512' / args.train_source}")
    if not val_pairs:
        raise RuntimeError(f"No paired Holicity val samples found under {root / 'pan512' / args.val_source}")

    write_list(out_dir / f"{args.prefix}_train.txt", train_pairs)
    write_list(out_dir / f"{args.prefix}_val.txt", val_pairs)
    write_list(out_dir / f"{args.prefix}_test.txt", val_pairs)

    print("=== Holicity split summary ===")
    print(f"root: {root}")
    print(f"train_source: {args.train_source}")
    print(f"val/test_source: {args.val_source}")
    print(f"train/val/test: {len(train_pairs)} / {len(val_pairs)} / {len(val_pairs)}")
    print(f"outputs: {out_dir / (args.prefix + '_*.txt')}")


if __name__ == "__main__":
    main()
