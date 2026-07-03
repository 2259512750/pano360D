from __future__ import annotations

import argparse
from pathlib import Path


def collect_files(root: Path, subdir: str, suffix: str) -> set[str]:
    base = root / subdir
    if not base.is_dir():
        return set()
    return {
        str(path.relative_to(base))
        for path in base.rglob(f"*{suffix}")
        if path.is_file()
    }


def depth_keys_from_rgb_rel(rgb_rel: str) -> list[str]:
    path = Path(rgb_rel)
    stem = path.stem
    return [
        str(path.with_name(f"{stem}_LD_dpth.npz")),
        str(path.with_name(f"{stem}_HD_dpth.npz")),
    ]


def find_depth_key_for_rgb(rgb_rel: str, depth_files: set[str]) -> str | None:
    for depth_key in depth_keys_from_rgb_rel(rgb_rel):
        if depth_key in depth_files:
            return depth_key
    return None


def count_split(root: Path, split: str, show_unmatched: int = 0):
    rgb_subdir = f"pan512/{split}"
    depth_subdir = f"panorama-depth/{split}"
    rgb_files = collect_files(root, rgb_subdir, ".jpg")
    depth_files = collect_files(root, depth_subdir, ".npz")
    matched = {
        rgb_rel: find_depth_key_for_rgb(rgb_rel, depth_files)
        for rgb_rel in rgb_files
    }
    matched_depth = {depth_rel for depth_rel in matched.values() if depth_rel is not None}
    matched_rgb = {
        p
        for p in rgb_files
        if matched[p] is not None
    }
    unmatched_rgb = sorted(p for p in rgb_files if matched[p] is None)
    unmatched_depth = sorted(depth_files - matched_depth)
    ld_pairs = sum(1 for depth_rel in matched_depth if depth_rel.endswith("_LD_dpth.npz"))
    hd_pairs = sum(1 for depth_rel in matched_depth if depth_rel.endswith("_HD_dpth.npz"))
    return {
        "rgb": len(rgb_files),
        "depth": len(depth_files),
        "pairs": len(matched_rgb),
        "ld_pairs": ld_pairs,
        "hd_pairs": hd_pairs,
        "missing_depth": len(rgb_files) - len(matched_rgb),
        "extra_depth": len(unmatched_depth),
        "unmatched_rgb": unmatched_rgb[:show_unmatched],
        "unmatched_depth": unmatched_depth[:show_unmatched],
    }


def count_list(list_path: Path):
    total = 0
    unique_rgb = set()
    unique_depth = set()
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            total += 1
            unique_rgb.add(parts[0])
            if len(parts) > 1:
                unique_depth.add(parts[1])
    return total, len(unique_rgb), len(unique_depth)


def main():
    parser = argparse.ArgumentParser(description="Count Holicity RGB/depth files and matched pairs.")
    parser.add_argument("--root", default="/workspace/datasets/holicity", help="Holicity dataset root.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Filesystem splits to scan.")
    parser.add_argument("--lists", nargs="*", default=[], help="Optional generated split txt files to count.")
    parser.add_argument("--show-unmatched", type=int, default=0, help="Print N unmatched RGB/depth examples per split.")
    args = parser.parse_args()

    root = Path(args.root)
    print("=== Holicity image count ===")
    print(f"root: {root}")

    total_rgb = 0
    total_depth = 0
    total_pairs = 0
    for split in args.splits:
        stats = count_split(root, split, show_unmatched=args.show_unmatched)
        total_rgb += stats["rgb"]
        total_depth += stats["depth"]
        total_pairs += stats["pairs"]
        print(f"\n[{split}]")
        print(f"rgb jpg: {stats['rgb']}")
        print(f"depth npz: {stats['depth']}")
        print(f"matched rgb-depth pairs: {stats['pairs']}")
        print(f"  using LD depth: {stats['ld_pairs']}")
        print(f"  using HD depth: {stats['hd_pairs']}")
        print(f"rgb missing depth: {stats['missing_depth']}")
        print(f"depth without rgb by naming rule: {stats['extra_depth']}")
        if args.show_unmatched > 0:
            if stats["unmatched_rgb"]:
                print("unmatched rgb examples:")
                for item in stats["unmatched_rgb"]:
                    expected = ", ".join(depth_keys_from_rgb_rel(item))
                    print(f"  {item} -> expected one of: {expected}")
            if stats["unmatched_depth"]:
                print("unmatched depth examples:")
                for item in stats["unmatched_depth"]:
                    print(f"  {item}")

    print("\n[scanned total]")
    print(f"rgb jpg: {total_rgb}")
    print(f"depth npz: {total_depth}")
    print(f"matched rgb-depth pairs: {total_pairs}")

    for list_file in args.lists:
        total, unique_rgb, unique_depth = count_list(Path(list_file))
        print(f"\n[list] {list_file}")
        print(f"lines: {total}")
        print(f"unique rgb paths: {unique_rgb}")
        print(f"unique depth paths: {unique_depth}")


if __name__ == "__main__":
    main()
