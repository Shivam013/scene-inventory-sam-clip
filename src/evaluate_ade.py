import argparse
import os
from collections import defaultdict

import numpy as np
from PIL import Image

from common import (
    categories_by_id,
    load_categories,
    read_json,
    results_label,
    write_json
)
from evaluate import mean, prf, rasterize_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", required=True)
    parser.add_argument("--subset", default="data/ade/subset.json")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--categories", default="data/ade/categories.json")
    parser.add_argument(
        "--gt_dir",
        default="data/ade/ADEChallengeData2016/annotations/validation"
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    ids = read_json(args.subset)[args.split]

    metrics = defaultdict(list)
    intersection = np.zeros(max(cat_by_id) + 1, dtype=np.int64)
    union = np.zeros_like(intersection)

    correct_pixels = 0
    total_pixels = 0

    for image_id in ids:
        path = os.path.join(args.final, f"{image_id}.json")

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        record = read_json(path)

        gt_path = os.path.join(
            args.gt_dir,
            record["file_name"].replace(".jpg", ".png")
        )

        gt = np.array(Image.open(gt_path))
        height = record["height"]
        width = record["width"]

        if gt.shape != (height, width):
            raise ValueError(f"Size mismatch for image {image_id}")

        # Convert predicted masks into a semantic label map
        id_map, segments = rasterize_predictions(
            record["masks"], height, width
        )

        pred = np.zeros_like(gt, dtype=np.int32)

        for segment in segments:
            pred[id_map == segment["id"]] = segment["category_id"]

        # Ignore unlabeled ground truth pixels
        valid = gt > 0

        correct_pixels += (pred[valid] == gt[valid]).sum()
        total_pixels += valid.sum()

        # Calculate intersection and union for each class
        for class_id in np.unique(np.concatenate([gt[valid], pred[valid]])):
            if class_id == 0:
                continue

            gt_mask = (gt == class_id) & valid
            pred_mask = (pred == class_id) & valid

            intersection[class_id] += (gt_mask & pred_mask).sum()
            union[class_id] += (gt_mask | pred_mask).sum()

        # Compare categories present in the image
        gt_set = set(np.unique(gt)) - {0}
        pred_set = set(np.unique(pred)) - {0}

        for group in ["all", "things", "stuff"]:
            gt_classes = gt_set
            pred_classes = pred_set

            if group != "all":
                isthing = 1 if group == "things" else 0

                gt_classes = {
                    c for c in gt_set
                    if cat_by_id[c]["isthing"] == isthing
                }

                pred_classes = {
                    c for c in pred_set
                    if cat_by_id[c]["isthing"] == isthing
                }

            precision, recall, f1 = prf(pred_classes, gt_classes)

            metrics[group + "_precision"].append(precision)
            metrics[group + "_recall"].append(recall)
            metrics[group + "_f1"].append(f1)

    present = union > 0
    iou = intersection / np.maximum(union, 1)

    summary = {
        key: round(mean(values), 4)
        for key, values in metrics.items()
    }

    summary["pixel_accuracy"] = (
        round(float(correct_pixels / total_pixels), 4)
        if total_pixels else None
    )

    summary["mIoU"] = (
        round(float(iou[present].mean()), 4)
        if present.any() else None
    )

    summary["classes_scored"] = int(present.sum())

    print("Images scored:", len(ids))

    for key, value in summary.items():
        print(f"{key}: {value}")

    per_class_iou = {
        cat_by_id[c]["prompt_name"]: round(float(iou[c]), 3)
        for c in cat_by_id if present[c]
    }

    label = results_label(args.final)
    out = args.out or f"results/{label}_ade_{args.split}.json"

    write_json({
        "final": args.final,
        "label": label,
        "split": args.split,
        "images_scored": len(ids),
        "summary": summary,
        "per_class_iou": per_class_iou
    }, out)

    print("Results saved to:", out)


if __name__ == "__main__":
    main()