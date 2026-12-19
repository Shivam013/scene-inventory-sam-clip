import argparse
import os

import numpy as np
from PIL import Image

from common import categories_by_id, load_categories, read_json, results_label, write_json
from evaluate import mean, prf, rasterize_predictions, split_things_stuff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", required=True)
    parser.add_argument("--subset", default="data/ade/subset.json")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--categories", default="data/ade/categories.json")
    parser.add_argument("--gt_dir", default="data/ade/ADEChallengeData2016/annotations/validation")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    ids = read_json(args.subset)[args.split]

    scores = {}
    n_classes = max(cat_by_id) + 1
    intersection = np.zeros(n_classes, dtype=np.int64)
    union = np.zeros(n_classes, dtype=np.int64)
    correct_pixels = 0
    total_pixels = 0

    for image_id in ids:
        path = os.path.join(args.final, f"{image_id}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        record = read_json(path)

        gt = np.array(Image.open(os.path.join(args.gt_dir, record["file_name"].replace(".jpg", ".png"))))
        height = record["height"]
        width = record["width"]
        if gt.shape != (height, width):
            raise ValueError(f"Size mismatch for image {image_id}")

        # predicted masks -> one class id per pixel
        id_map, segments = rasterize_predictions(record["masks"], height, width)
        pred = np.zeros_like(gt, dtype=np.int32)
        for segment in segments:
            pred[id_map == segment["id"]] = segment["category_id"]

        # ADE marks unlabeled pixels as 0
        valid = gt > 0
        correct_pixels += (pred[valid] == gt[valid]).sum()
        total_pixels += valid.sum()

        for class_id in np.unique(np.concatenate([gt[valid], pred[valid]])):
            if class_id == 0:
                continue
            gt_mask = (gt == class_id) & valid
            pred_mask = (pred == class_id) & valid
            intersection[class_id] += (gt_mask & pred_mask).sum()
            union[class_id] += (gt_mask | pred_mask).sum()

        gt_set = set(int(c) for c in np.unique(gt)) - {0}
        pred_set = set(int(c) for c in np.unique(pred)) - {0}
        gt_things, gt_stuff = split_things_stuff(gt_set, cat_by_id)
        pred_things, pred_stuff = split_things_stuff(pred_set, cat_by_id)

        groups = [
            ("all", pred_set, gt_set),
            ("things", pred_things, gt_things),
            ("stuff", pred_stuff, gt_stuff),
        ]
        for name, pred_classes, gt_classes in groups:
            precision, recall, f1 = prf(pred_classes, gt_classes)
            scores.setdefault(name + "_precision", []).append(precision)
            scores.setdefault(name + "_recall", []).append(recall)
            scores.setdefault(name + "_f1", []).append(f1)

    present = union > 0
    iou = intersection / np.maximum(union, 1)

    summary = {}
    for key, values in scores.items():
        summary[key] = round(mean(values), 4)
    summary["pixel_accuracy"] = round(float(correct_pixels / total_pixels), 4) if total_pixels else None
    summary["mIoU"] = round(float(iou[present].mean()), 4) if present.any() else None
    summary["classes_scored"] = int(present.sum())

    print("Images scored:", len(ids))
    for key, value in summary.items():
        print(f"{key}: {value}")

    per_class_iou = {}
    for c in cat_by_id:
        if present[c]:
            per_class_iou[cat_by_id[c]["prompt_name"]] = round(float(iou[c]), 3)

    label = results_label(args.final)
    out = args.out or f"results/{label}_ade_{args.split}.json"
    write_json({
        "final": args.final,
        "label": label,
        "split": args.split,
        "images_scored": len(ids),
        "summary": summary,
        "per_class_iou": per_class_iou,
    }, out)
    print("Results saved to:", out)


if __name__ == "__main__":
    main()
