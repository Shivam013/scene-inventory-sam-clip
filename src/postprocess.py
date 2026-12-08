"""Filter labeled masks and generate a scene inventory"""

import argparse
import os
from collections import Counter

import numpy as np

from common import (
    build_inventory,
    categories_by_id,
    load_categories,
    read_json,
    rle_iou_matrix,
    rle_to_mask,
    write_json,
)


# Remove low scoring masks and small regions
def filter_by_score_and_area(masks, score_thresh, min_area_frac,
                             image_area, stuff_score_thresh=None,
                             cat_by_id=None):
    kept = []
    min_area = min_area_frac * image_area

    for mask in masks:
        threshold = score_thresh
        if stuff_score_thresh is not None and cat_by_id is not None:
            if cat_by_id[mask["label_id"]]["isthing"] == 0:
                threshold = stuff_score_thresh

        if mask["score"] < threshold:
            continue
        if mask["area"] < min_area:
            continue

        kept.append(mask)

    return kept


# Remove overlapping masks
# keep higher scoring masks first
def mask_nms(masks, nms_thresh):
    if len(masks) <= 1:
        return masks

    ordered_masks = sorted(masks, key=lambda mask: mask["score"],
                           reverse=True)
    rles = [mask["rle"] for mask in ordered_masks]
    iou = rle_iou_matrix(rles, rles)

    kept = []
    suppressed = [False] * len(ordered_masks)

    for i in range(len(ordered_masks)):
        if suppressed[i]:
            continue

        kept.append(ordered_masks[i])
        for j in range(i + 1, len(ordered_masks)):
            if iou[i, j] > nms_thresh:
                suppressed[j] = True

    return kept


# Remove duplicated labelled masks
def containment_merge(masks, contain_thresh):
    if len(masks) <= 1:
        return masks

    ordered_masks = sorted(masks, key=lambda mask: mask["area"],
                           reverse=True)
    decoded = [rle_to_mask(mask["rle"]) for mask in ordered_masks]
    keep = [True] * len(ordered_masks)

    for small in range(len(ordered_masks)):
        small_area = decoded[small].sum()
        if small_area == 0:
            keep[small] = False
            continue

        for big in range(small):
            if not keep[big]:
                continue
            if ordered_masks[big]["label_id"] != ordered_masks[small]["label_id"]:
                continue

            intersection = np.logical_and(decoded[big], decoded[small]).sum()
            if intersection / small_area >= contain_thresh:
                keep[small] = False
                break

    return [mask for i, mask in enumerate(ordered_masks) if keep[i]]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--categories", default="data/categories.json")
    parser.add_argument("--run", default="sam_b")
    parser.add_argument("--variant", default="crop")
    parser.add_argument("--tag", default="")
    parser.add_argument("--name", default="")
    parser.add_argument("--score_thresh", type=float, default=0.3)
    parser.add_argument("--stuff_score_thresh", type=float, default=None)
    parser.add_argument("--min_area_frac", type=float, default=0.001)
    parser.add_argument("--nms_thresh", type=float, default=0.8)
    parser.add_argument("--contain_thresh", type=float, default=0.85)
    parser.add_argument("--no_nms", action="store_true")
    parser.add_argument("--no_merge", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    name = args.name or f"{args.variant}_t{args.score_thresh:.2f}"
    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    ids = read_json(args.subset)[args.split]

    if args.limit:
        ids = ids[:args.limit]

    in_dir = os.path.join("outputs", args.run, "labels_" + args.variant + args.tag)
    out_dir = os.path.join("outputs", args.run, "final_" + name)

    missing = [image_id for image_id in ids
               if not os.path.isfile(os.path.join(in_dir, f"{image_id}.json"))]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} labeled images in {in_dir}. "
                                f"First missing ID: {missing[0]}")

    os.makedirs(out_dir, exist_ok=True)
    totals = Counter()
    n_done = 0

    for image_id in ids:
        record = read_json(os.path.join(in_dir, f"{image_id}.json"))
        masks = record["masks"]
        totals["in"] += len(masks)

        image_area = record["height"] * record["width"]
        masks = filter_by_score_and_area(
            masks, args.score_thresh, args.min_area_frac, image_area,
            args.stuff_score_thresh, cat_by_id
        )
        totals["after_score_area"] += len(masks)

        if not args.no_nms:
            masks = mask_nms(masks, args.nms_thresh)
        totals["after_nms"] += len(masks)

        if not args.no_merge:
            masks = containment_merge(masks, args.contain_thresh)
        totals["after_merge"] += len(masks)

        record["masks"] = masks
        record["inventory"] = build_inventory(masks, cat_by_id)
        record["postprocess"] = vars(args)
        write_json(record, os.path.join(out_dir, f"{image_id}.json"))
        n_done += 1

    print("Images processed:", n_done)
    print("Masks in:", totals["in"])
    print("After score and area filtering:", totals["after_score_area"])
    print("After NMS:", totals["after_nms"])
    print("After containment:", totals["after_merge"])
    print("Results saved to:", out_dir)


if __name__ == "__main__":
    main()