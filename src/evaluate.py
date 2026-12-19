"""Score a folder of final predictions against COCO ground truth"""

import argparse
import os
from collections import Counter

import numpy as np
from PIL import Image

from common import categories_by_id, load_categories, read_json, results_label, rle_to_mask, write_json


def mean(values):
    if len(values) == 0:
        return 0.0
    return sum(values) / len(values)


# precision, recall and F1 between two sets of category ids
def prf(pred_set, gt_set):
    hits = len(pred_set & gt_set)

    if len(pred_set) > 0:
        precision = hits / len(pred_set)
    elif len(gt_set) == 0:
        precision = 1.0
    else:
        precision = 0.0

    if len(gt_set) > 0:
        recall = hits / len(gt_set)
    else:
        recall = 1.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


# split a set of category ids into things and stuff
def split_things_stuff(class_set, cat_by_id):
    things = set()
    stuff = set()
    for c in class_set:
        if cat_by_id[c]["isthing"] == 1:
            things.add(c)
        else:
            stuff.add(c)
    return things, stuff


def inventory_metrics(final_dir, ids, gt_segments, cat_by_id):
    scores = {}
    per_class_gt = Counter()
    per_class_hit = Counter()
    per_class_pred = Counter()
    per_class_fp = Counter()
    n = 0

    for image_id in ids:
        path = os.path.join(final_dir, f"{image_id}.json")
        if not os.path.exists(path):
            continue
        record = read_json(path)
        n += 1

        pred_counts = Counter(mask["label_id"] for mask in record["masks"])
        gt_counts = Counter(seg["category_id"] for seg in gt_segments[image_id])
        pred_set = set(pred_counts)
        gt_set = set(gt_counts)

        pred_things, pred_stuff = split_things_stuff(pred_set, cat_by_id)
        gt_things, gt_stuff = split_things_stuff(gt_set, cat_by_id)

        groups = [
            ("all", pred_set, gt_set),
            ("things", pred_things, gt_things),
            ("stuff", pred_stuff, gt_stuff),
        ]
        for name, pred, gt in groups:
            precision, recall, f1 = prf(pred, gt)
            scores.setdefault(name + "_precision", []).append(precision)
            scores.setdefault(name + "_recall", []).append(recall)
            scores.setdefault(name + "_f1", []).append(f1)

        # how far off the object counts are, for thing classes that are really there
        errors = []
        for c, true_count in gt_counts.items():
            if cat_by_id[c]["isthing"] == 1:
                errors.append(abs(pred_counts.get(c, 0) - true_count))
        if errors:
            scores.setdefault("things_count_mae", []).append(mean(errors))

        for c in gt_set:
            per_class_gt[c] += 1
            if c in pred_set:
                per_class_hit[c] += 1
        for c in pred_set:
            per_class_pred[c] += 1
            if c not in gt_set:
                per_class_fp[c] += 1

    summary = {}
    for key, values in scores.items():
        summary[key] = round(mean(values), 4)

    per_class = {}
    for c in cat_by_id:
        recall = None
        if per_class_gt[c] > 0:
            recall = round(per_class_hit[c] / per_class_gt[c], 3)
        per_class[cat_by_id[c]["name"]] = {
            "isthing": cat_by_id[c]["isthing"],
            "gt_images": per_class_gt[c],
            "recall": recall,
            "pred_images": per_class_pred[c],
            "false_positive_images": per_class_fp[c],
        }

    return summary, per_class, n


# COCO mask AP, thing classes only
def mask_ap(final_dir, ids, instances_json, cat_by_id):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = []
    scored_ids = []
    for image_id in ids:
        path = os.path.join(final_dir, f"{image_id}.json")
        if not os.path.exists(path):
            continue
        scored_ids.append(image_id)
        record = read_json(path)
        for mask in record["masks"]:
            if cat_by_id[mask["label_id"]]["isthing"] != 1:
                continue
            results.append({
                "image_id": image_id,
                "category_id": mask["label_id"],
                "segmentation": mask["rle"],
                "score": float(mask["score"]),
            })

    if not results:
        print("no thing masks to score for AP")
        return None

    coco_gt = COCO(instances_json)
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "segm")
    ev.params.imgIds = scored_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats

    return {
        "AP": round(float(s[0]), 4),
        "AP50": round(float(s[1]), 4),
        "AP75": round(float(s[2]), 4),
        "AP_small": round(float(s[3]), 4),
        "AP_medium": round(float(s[4]), 4),
        "AP_large": round(float(s[5]), 4),
        "AR100": round(float(s[8]), 4),
        "num_predictions": len(results),
    }


# paint the masks into one label map, highest score wins a pixel
def rasterize_predictions(masks, height, width):
    seg = np.zeros((height, width), dtype=np.int32)
    segments = []

    ordered = sorted(masks, key=lambda mask: mask["score"], reverse=True)
    for k, mask in enumerate(ordered):
        region = rle_to_mask(mask["rle"]) & (seg == 0)
        area = int(region.sum())
        if area == 0:
            continue
        seg[region] = k + 1
        segments.append({"id": k + 1, "category_id": mask["label_id"], "area": area})

    return seg, segments


# COCO stores the segment id in the png as R + 256*G + 256*256*B
def load_gt_panoptic_png(path):
    png = np.array(Image.open(path).convert("RGB")).astype(np.int64)
    return png[:, :, 0] + 256 * png[:, :, 1] + 256 * 256 * png[:, :, 2]


# add one image's matches, misses and false positives into stats[category]
def pq_accumulate(stats, gt_map, gt_segments_info, pred_map, pred_segments):
    VOID = 0
    OFFSET = 256 * 256 * 256

    gt_ids, gt_counts = np.unique(gt_map, return_counts=True)
    gt_area = {}
    for gt_id, count in zip(gt_ids, gt_counts):
        gt_area[int(gt_id)] = int(count)

    gt_info = {}
    for seg in gt_segments_info:
        if seg["id"] in gt_area:
            gt_info[seg["id"]] = {
                "category_id": seg["category_id"],
                "iscrowd": seg.get("iscrowd", 0),
                "area": gt_area[seg["id"]],
            }

    pred_info = {}
    for seg in pred_segments:
        pred_info[seg["id"]] = seg

    # pixel overlap of every (gt segment, predicted segment) pair
    pair = gt_map.astype(np.int64) * OFFSET + pred_map.astype(np.int64)
    pair_ids, pair_counts = np.unique(pair, return_counts=True)
    overlap = {}
    for value, count in zip(pair_ids, pair_counts):
        overlap[(int(value // OFFSET), int(value % OFFSET))] = int(count)

    gt_matched = set()
    pred_matched = set()
    for (g, p), inter in overlap.items():
        if g == VOID or p == 0:
            continue
        if g not in gt_info or p not in pred_info:
            continue
        gt_seg = gt_info[g]
        pred_seg = pred_info[p]
        if gt_seg["iscrowd"] == 1:
            continue
        if gt_seg["category_id"] != pred_seg["category_id"]:
            continue
        union = pred_seg["area"] + gt_seg["area"] - inter - overlap.get((VOID, p), 0)
        iou = inter / union
        if iou > 0.5:
            c = gt_seg["category_id"]
            stats[c]["tp"] += 1
            stats[c]["iou"] += iou
            gt_matched.add(g)
            pred_matched.add(p)

    # unmatched gt segments are misses, crowd regions are ignored
    crowd_of_cat = {}
    for g, gt_seg in gt_info.items():
        if gt_seg["iscrowd"] == 1:
            crowd_of_cat[gt_seg["category_id"]] = g
        elif g not in gt_matched:
            stats[gt_seg["category_id"]]["fn"] += 1

    # unmatched predictions are false positives, unless they mostly cover void or crowd pixels
    for p, pred_seg in pred_info.items():
        if p in pred_matched:
            continue
        ignored = overlap.get((VOID, p), 0)
        c = pred_seg["category_id"]
        if c in crowd_of_cat:
            ignored += overlap.get((crowd_of_cat[c], p), 0)
        if ignored / pred_seg["area"] > 0.5:
            continue
        stats[c]["fp"] += 1


def pq_summary(stats, class_ids):
    pq_total = 0.0
    sq_total = 0.0
    rq_total = 0.0
    k = 0

    for c in class_ids:
        s = stats[c]
        denom = s["tp"] + 0.5 * s["fp"] + 0.5 * s["fn"]
        if denom == 0:
            continue
        pq_total += s["iou"] / denom
        if s["tp"] > 0:
            sq_total += s["iou"] / s["tp"]
        rq_total += s["tp"] / denom
        k += 1

    if k == 0:
        return {"PQ": None, "SQ": None, "RQ": None, "classes": 0}

    return {
        "PQ": round(pq_total / k, 4),
        "SQ": round(sq_total / k, 4),
        "RQ": round(rq_total / k, 4),
        "classes": k,
    }


def pq_metrics(final_dir, ids, pan_annotations, png_dir, cat_by_id):
    stats = {}
    n = 0

    for image_id in ids:
        path = os.path.join(final_dir, f"{image_id}.json")
        if not os.path.exists(path) or image_id not in pan_annotations:
            continue
        record = read_json(path)
        ann = pan_annotations[image_id]

        gt_map = load_gt_panoptic_png(os.path.join(png_dir, ann["file_name"]))
        pred_map, pred_segments = rasterize_predictions(record["masks"], record["height"], record["width"])

        for seg in ann["segments_info"]:
            stats.setdefault(seg["category_id"], {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0})
        for seg in pred_segments:
            stats.setdefault(seg["category_id"], {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0})

        pq_accumulate(stats, gt_map, ann["segments_info"], pred_map, pred_segments)
        n += 1

    all_ids = list(stats.keys())
    thing_ids = [c for c in all_ids if cat_by_id[c]["isthing"] == 1]
    stuff_ids = [c for c in all_ids if cat_by_id[c]["isthing"] == 0]

    return {
        "images": n,
        "all": pq_summary(stats, all_ids),
        "things": pq_summary(stats, thing_ids),
        "stuff": pq_summary(stats, stuff_ids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", required=True)
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--categories", default="data/categories.json")
    parser.add_argument("--panoptic", default="data/coco/annotations/panoptic_val2017.json")
    parser.add_argument("--instances", default="data/coco/annotations/instances_val2017.json")
    parser.add_argument("--panoptic_pngs", default="data/coco/annotations/panoptic_val2017")
    parser.add_argument("--out", default="")
    parser.add_argument("--skip_ap", action="store_true")
    parser.add_argument("--pq", action="store_true")
    args = parser.parse_args()

    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    ids = read_json(args.subset)[args.split]

    panoptic = read_json(args.panoptic)
    pan_annotations = {}
    gt_segments = {}
    for ann in panoptic["annotations"]:
        pan_annotations[ann["image_id"]] = ann
        gt_segments[ann["image_id"]] = ann["segments_info"]

    summary, per_class, n = inventory_metrics(args.final, ids, gt_segments, cat_by_id)
    print(f"\nImages scored: {n} of {len(ids)} ({args.split})")
    if n == 0:
        raise SystemExit(f"No predictions for this split in {args.final}")

    print(f"{'inventory':<12} {'P':>8} {'R':>8} {'F1':>8}")
    for group in ["all", "things", "stuff"]:
        p = summary[group + "_precision"]
        r = summary[group + "_recall"]
        f = summary[group + "_f1"]
        print(f"{group:<12} {p:8.3f} {r:8.3f} {f:8.3f}")
    print(f"Things count MAE: {summary.get('things_count_mae', 0):.3f}")

    ap = None
    if not args.skip_ap:
        ap = mask_ap(args.final, ids, args.instances, cat_by_id)

    pq = None
    if args.pq:
        if not os.path.isdir(args.panoptic_pngs):
            print(f"\nPanoptic pngs not found at {args.panoptic_pngs}, skipping PQ")
        else:
            pq = pq_metrics(args.final, ids, pan_annotations, args.panoptic_pngs, cat_by_id)
            print(f"\n{'':<8} {'PQ':>8} {'SQ':>8} {'RQ':>8} {'classes':>8}")
            for group in ["all", "things", "stuff"]:
                v = pq[group]
                if v["PQ"] is None:
                    print(f"{group:<8} (no classes scored)")
                else:
                    print(f"{group:<8} {v['PQ']:8.3f} {v['SQ']:8.3f} {v['RQ']:8.3f} {v['classes']:8d}")

    # classes we miss most often and classes we hallucinate most often
    common = [(name, v) for name, v in per_class.items() if v["gt_images"] >= 5]
    common.sort(key=lambda item: item[1]["recall"])
    print("\nLowest recall (classes in at least 5 images):")
    for name, v in common[:10]:
        print(f"  {name:<24} recall {v['recall']:.2f}  ({v['gt_images']} images)")

    by_fp = sorted(per_class.items(), key=lambda item: item[1]["false_positive_images"], reverse=True)
    print("Most false positives:")
    for name, v in by_fp[:10]:
        print(f"  {name:<24} predicted but absent in {v['false_positive_images']} images")

    label = results_label(args.final)
    out = args.out or os.path.join("results", f"{label}_{args.split}.json")
    write_json({
        "final": args.final,
        "label": label,
        "split": args.split,
        "images_scored": n,
        "inventory": summary,
        "mask_ap": ap,
        "pq": pq,
        "per_class": per_class,
    }, out)
    print("\nMetrics saved to:", out)


if __name__ == "__main__":
    main()
