#!/usr/bin/env python3
"""Prepare an image manifest and bag-level reference labels for external evaluation."""

import argparse
from pathlib import Path

from run_external import fresh, patient_rows, read_csv, read_manifest, write_csv


FOLDER_LABELS = {"gastritis": "0", "ulcer": "1"}


def read_reference_labels(reference_path):
    references = {}
    for row in read_csv(reference_path):
        directory = Path(row["relative_dir"].strip().replace("\\", "/"))
        key = directory.parts[-2:]
        label = row["label"].strip()
        if len(key) != 2 or key[0] not in FOLDER_LABELS:
            raise ValueError(f"Expected a class/patient directory in {reference_path}: {directory}")
        if key in references or label not in {"0", "1"}:
            raise ValueError(f"Duplicate patient directory or invalid label: {directory}")
        references[key] = label
    return references


def align_labels(data_root, rows, labels_from_folders):
    bags = {}
    for row in rows:
        path = Path(row["image_path"])
        relative = path.relative_to(data_root)
        if len(relative.parts) < 3 or relative.parts[0] not in FOLDER_LABELS:
            raise ValueError(f"Expected an image under a class/patient directory: {path}")
        key = relative.parts[:2]
        bag_id = row["bag_id"]
        if bags.setdefault(bag_id, key) != key:
            raise ValueError(f"Bag {bag_id} contains images from multiple patient directories")

    directories = set(bags.values())
    if labels_from_folders:
        references = {key: FOLDER_LABELS[key[0]] for key in directories}
    else:
        references = read_reference_labels(data_root / "labels.csv")
    missing = directories - references.keys()
    unused = references.keys() - directories
    if missing or unused or len(bags) != len(directories):
        raise ValueError(
            f"Patient bags and labels do not match one-to-one: {len(missing)} directories "
            f"without labels, {len(unused)} labels without images, "
            f"{len(bags) - len(directories)} extra bags sharing a directory"
        )
    return [{"bag_id": bag_id, "label": references[key]} for bag_id, key in bags.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing gastritis/ and ulcer/")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New or empty directory for the two output CSV files")
    parser.add_argument("--manifest", type=Path,
                        help="Reuse an existing manifest instead of scanning image directories")
    parser.add_argument("--labels-from-folders", action="store_true",
                        help="Use the released class folders as reference labels (gastritis=0, ulcer=1). "
                             "By default, read labels.csv from the data root.")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    if args.manifest is None:
        rows = patient_rows(data_root / "gastritis", "external_cropped", "ext")
        rows.extend(patient_rows(data_root / "ulcer", "external_positive", "pos"))
        if len({row["image_path"] for row in rows}) != len(rows):
            raise ValueError("An input image path occurs more than once")
    else:
        rows = read_manifest(args.manifest)

    reference_path = data_root / "labels.csv"
    if not args.labels_from_folders and not reference_path.is_file():
        parser.error(f"Reference labels not found: {reference_path}. "
                     "Use --labels-from-folders for a dataset organized by reference class.")
    labels = align_labels(data_root, rows, args.labels_from_folders)
    output_root = fresh(args.output_root)
    manifest_path = output_root / "manifest.csv"
    labels_path = output_root / "labels_by_bag_id.csv"
    write_csv(manifest_path, rows)
    write_csv(labels_path, labels, fields=["bag_id", "label"])

    num_positive = sum(row["label"] == "1" for row in labels)
    reference_basis = "class folders (gastritis=0, ulcer=1)" if args.labels_from_folders else reference_path
    print(f"Prepared {len(rows)} images in {len(labels)} bags ({num_positive} GU)")
    print(f"Reference basis: {reference_basis}")
    print(f"Manifest: {manifest_path}")
    print(f"Reference labels: {labels_path}")


if __name__ == "__main__":
    main()
