"""Create deterministic, class-stratified train/validation/test folders."""

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path


CLASSES = ("biological", "paper", "plastic")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("data") / "split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()

    if not source.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {source}")
    if output == source or source in output.parents:
        raise SystemExit("Output must not be the source directory or inside it.")
    if output.exists():
        raise SystemExit(
            f"Output already exists: {output}\n"
            "Choose a new --output path or remove this generated split first."
        )
    if args.train_ratio <= 0 or args.val_ratio <= 0:
        raise SystemExit("Train and validation ratios must both be greater than zero.")
    if args.train_ratio + args.val_ratio >= 1:
        raise SystemExit("Train and validation ratios must sum to less than one.")

    actual_classes = {
        path.name for path in source.iterdir() if path.is_dir()
    }
    if actual_classes != set(CLASSES):
        raise SystemExit(
            f"Expected exactly these class folders: {', '.join(CLASSES)}; "
            f"found: {', '.join(sorted(actual_classes)) or '(none)'}"
        )

    rng = random.Random(args.seed)
    assignments = {}
    counts = {
        split: {class_name: 0 for class_name in CLASSES}
        for split in ("train", "val", "test")
    }

    for class_name in CLASSES:
        class_dir = source / class_name
        images = sorted(
            (
                path
                for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: path.as_posix().casefold(),
        )
        if len(images) < 3:
            raise SystemExit(
                f"Class '{class_name}' needs at least 3 supported images; "
                f"found {len(images)}."
            )

        rng.shuffle(images)
        train_end = int(len(images) * args.train_ratio)
        val_end = train_end + int(len(images) * args.val_ratio)
        class_splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }
        if any(not class_splits[split] for split in class_splits):
            raise SystemExit(
                f"Ratios leave an empty split for class '{class_name}'."
            )
        for split, split_images in class_splits.items():
            assignments[(split, class_name)] = split_images
            counts[split][class_name] = len(split_images)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = Path(
        tempfile.mkdtemp(prefix=f"{output.name}.tmp-", dir=output.parent)
    )
    try:
        for (split, class_name), images in assignments.items():
            class_output = temporary_output / split / class_name
            for image_path in images:
                relative_path = image_path.relative_to(source / class_name)
                destination = class_output / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, destination)

        manifest = {
            "seed": args.seed,
            "ratios": {
                "train": args.train_ratio,
                "val": args.val_ratio,
                "test": 1.0 - args.train_ratio - args.val_ratio,
            },
            "counts": counts,
            "classes": list(CLASSES),
        }
        (temporary_output / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        temporary_output.rename(output)
    finally:
        if temporary_output.exists():
            shutil.rmtree(temporary_output)

    print(f"Created dataset split at: {output}")
    for split, class_counts in counts.items():
        total = sum(class_counts.values())
        summary = ", ".join(
            f"{class_name}={class_counts[class_name]}" for class_name in CLASSES
        )
        print(f"{split}: {total} images ({summary})")


if __name__ == "__main__":
    main()
