"""Evaluation"""

import argparse
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from common import categories_by_id, load_categories, read_json, results_label, rle_to_mask, write_json


# Calculate precision, recall and F1 from category sets
def prf(pred_set, gt_set):
    inter = len(pred_set & gt_set)
    p = inter / len(pred_set) if pred_set else (1.0 if not gt_set else 0.0)
    r = inter / len(gt_set) if gt_set else 1.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def inventory_metrics(final_dir, ids, gt_segments, cat_by_id):
    # Compare predicted and ground-truth categories for each image
    sums = defaultdict(list)
    per_class_gt = Counter()
    per_class_hit = Counter()
    per_class_pred = Counter()
    per_class_fp = Counter()
    n = 0

    for image_id in ids:
        path = os.path.join(final_dir, "%d.json" % image_id)
        if not os.path.exists(path):
            continue
        rec = read_json(path)
        n += 1

        pred_counts = Counter(m["label_id"] for m in rec["masks"])
        gt_counts = Counter(s["category_id"] for s in gt_segments[image_id])
        pred_set = set(pred_counts)
        gt_set = set(gt_counts)

        for group, keep in [("all", lambda c: True),
                            ("things", lambda c: cat_by_id[c]["isthing"] == 1),
                            ("stuff", lambda c: cat_by_id[c]["isthing"] == 0)]:
            ps = {c for c in pred_set if keep(c)}
            gs = {c for c in gt_set if keep(c)}
            p, r, f = prf(ps, gs)
            sums[group + "_precision"].append(p)
            sums[group + "_recall"].append(r)
            sums[group + "_f1"].append(f)

        # Count error for thing classes present in the ground truth
        errs = []
        for c, g in gt_counts.items():
            if cat_by_id[c]["isthing"]:
                errs.append(abs(pred_counts.get(c, 0) - g))
        if errs:
            sums["things_count_mae"].append(mean(errs))

        for c in gt_set:
            per_class_gt[c] += 1
            if c in pred_set:
                per_class_hit[c] += 1
        for c in pred_set:
            per_class_pred[c] += 1
            if c not in gt_set:
                per_class_fp[c] += 1

    summary = {k: round(mean(v), 4) for k, v in sums.items()}

    per_class = {}
    for c in cat_by_id:
        per_class[cat_by_id[c]["name"]] = {
            "isthing": cat_by_id[c]["isthing"],
            "gt_images": per_class_gt[c],
            "recall": round(per_class_hit[c] / per_class_gt[c], 3) if per_class_gt[c] else None,
            "pred_images": per_class_pred[c],
            "false_positive_images": per_class_fp[c],
        }
    return summary, per_class, n


def mask_ap(final_dir, ids, instances_json, cat_by_id):
    # Calculate COCO mask AP for thing classes
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = []
    scored_ids = []
    for image_id in ids:
        path = os.path.join(final_dir, "%d.json" % image_id)
        if not os.path.exists(path):
            continue
        scored_ids.append(image_id)
        rec = read_json(path)
        for m in rec["masks"]:
            if cat_by_id[m["label_id"]]["isthing"] != 1:
                continue
            results.append({"image_id": image_id,
                            "category_id": m["label_id"],
                            "segmentation": m["rle"],
                            "score": float(m["score"])})
    if not results:
        print("no thing-class masks to score for AP")
        return None

    coco_gt = COCO(instances_json)
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "segm")
    ev.params.imgIds = scored_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {"AP": round(float(s[0]), 4), "AP50": round(float(s[1]), 4), "AP75": round(float(s[2]), 4),
            "AP_small": round(float(s[3]), 4), "AP_medium": round(float(s[4]), 4),
            "AP_large": round(float(s[5]), 4), "AR100": round(float(s[8]), 4),
            "num_predictions": len(results)}


def rasterize_predictions(masks, h, w):
    # Assign each pixel to the highest scoring mask
    seg = np.zeros((h, w), dtype=np.int32)
    segments = []
    order = sorted(range(len(masks)), key=lambda i: -masks[i]["score"])
    for k, i in enumerate(order):
        region = rle_to_mask(masks[i]["rle"]) & (seg == 0)
        area = int(region.sum())
        if area == 0:
            continue
        seg[region] = k + 1
        segments.append({"id": k + 1, "category_id": masks[i]["label_id"], "area": area})
    return seg, segments


def load_gt_panoptic_png(path):
    # Convert RGB values to COCO segment IDs
    png = np.array(Image.open(path).convert("RGB")).astype(np.int64)
    return png[:, :, 0] + 256 * png[:, :, 1] + 256 * 256 * png[:, :, 2]


def pq_accumulate(stats, gt_map, gt_segments_info, pred_map, pred_segments):
    # Count matches, missed segments and false positives for PQ
    VOID = 0
    OFFSET = 256 * 256 * 256

    gt_ids, gt_counts = np.unique(gt_map, return_counts=True)
    gt_area = {int(i): int(c) for i, c in zip(gt_ids, gt_counts)}
    gt_info = {}
    for s in gt_segments_info:
        if s["id"] in gt_area:
            gt_info[s["id"]] = {"category_id": s["category_id"], "iscrowd": s.get("iscrowd", 0),
                                "area": gt_area[s["id"]]}
    pred_info = {s["id"]: s for s in pred_segments}

    # Encode each ground-truth and predicted segment pair as one integer
    pair = gt_map.astype(np.int64) * OFFSET + pred_map.astype(np.int64)
    ids, counts = np.unique(pair, return_counts=True)
    inter = {(int(v // OFFSET), int(v % OFFSET)): int(c) for v, c in zip(ids, counts)}

    # Match segments of the same class using IoU
    gt_matched, pred_matched = set(), set()
    for (g, p), n in inter.items():
        if g == VOID or p == 0 or g not in gt_info or p not in pred_info:
            continue
        gi, pi = gt_info[g], pred_info[p]
        if gi["iscrowd"] == 1 or gi["category_id"] != pi["category_id"]:
            continue
        union = pi["area"] + gi["area"] - n - inter.get((VOID, p), 0)
        iou = n / union
        if iou > 0.5:
            c = gi["category_id"]
            stats[c]["tp"] += 1
            stats[c]["iou"] += iou
            gt_matched.add(g)
            pred_matched.add(p)

    # Count unmatched ground-truth segments, excluding crowds
    crowd_of_cat = {}
    for g, gi in gt_info.items():
        if gi["iscrowd"] == 1:
            crowd_of_cat[gi["category_id"]] = g
            continue
        if g not in gt_matched:
            stats[gi["category_id"]]["fn"] += 1

    # Count unmatched predictions, excluding mostly ignored regions
    for p, pi in pred_info.items():
        if p in pred_matched:
            continue
        ignored = inter.get((VOID, p), 0)
        if pi["category_id"] in crowd_of_cat:
            ignored += inter.get((crowd_of_cat[pi["category_id"]], p), 0)
        if ignored / pi["area"] > 0.5:
            continue
        stats[pi["category_id"]]["fp"] += 1


def pq_metrics(final_dir, ids, pan_annotations, png_dir, cat_by_id):
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0})
    n = 0
    for image_id in ids:
        path = os.path.join(final_dir, "%d.json" % image_id)
        if not os.path.exists(path) or image_id not in pan_annotations:
            continue
        rec = read_json(path)
        ann = pan_annotations[image_id]
        gt_map = load_gt_panoptic_png(os.path.join(png_dir, ann["file_name"]))
        pred_map, pred_segments = rasterize_predictions(rec["masks"], rec["height"], rec["width"])
        pq_accumulate(stats, gt_map, ann["segments_info"], pred_map, pred_segments)
        n += 1

    def summarise(cat_filter):
        pq, sq, rq, k = 0.0, 0.0, 0.0, 0
        for c, s in stats.items():
            if not cat_filter(c):
                continue
            denom = s["tp"] + 0.5 * s["fp"] + 0.5 * s["fn"]
            if denom == 0:
                continue
            pq += s["iou"] / denom
            sq += s["iou"] / s["tp"] if s["tp"] else 0.0
            rq += s["tp"] / denom
            k += 1
        if k == 0:
            return {"PQ": None, "SQ": None, "RQ": None, "classes": 0}
        return {"PQ": round(pq / k, 4), "SQ": round(sq / k, 4), "RQ": round(rq / k, 4), "classes": k}

    return {"images": n,
            "all": summarise(lambda c: True),
            "things": summarise(lambda c: cat_by_id[c]["isthing"] == 1),
            "stuff": summarise(lambda c: cat_by_id[c]["isthing"] == 0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", required=True, help="folder with final per-image predictions")
    p.add_argument("--subset", default="data/subset.json")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--categories", default="data/categories.json")
    p.add_argument("--panoptic", default="data/coco/annotations/panoptic_val2017.json")
    p.add_argument("--instances", default="data/coco/annotations/instances_val2017.json")
    p.add_argument("--out", default="", help="where to write metrics json; default results/<final name>_<split>.json")
    p.add_argument("--skip_ap", action="store_true")
    p.add_argument("--pq", action="store_true", help="also compute Panoptic Quality (needs --panoptic_pngs)")
    p.add_argument("--panoptic_pngs", default="data/coco/annotations/panoptic_val2017")
    args = p.parse_args()

    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    ids = read_json(args.subset)[args.split]

    pan = read_json(args.panoptic)
    pan_annotations = {a["image_id"]: a for a in pan["annotations"]}
    gt_segments = {a["image_id"]: a["segments_info"] for a in pan["annotations"]}

    summary, per_class, n = inventory_metrics(args.final, ids, gt_segments, cat_by_id)
    print("\nimages scored: %d of %d in split '%s'" % (n, len(ids), args.split))
    if n == 0:
        raise SystemExit("nothing to score: no <image_id>.json files from this split in %s" % args.final)
    print("%-22s %8s %8s %8s" % ("inventory", "P", "R", "F1"))
    for g in ["all", "things", "stuff"]:
        print("%-22s %8.3f %8.3f %8.3f" % (g, summary[g + "_precision"], summary[g + "_recall"], summary[g + "_f1"]))
    print("things count MAE: %.3f" % summary.get("things_count_mae", 0))

    ap = None
    if not args.skip_ap:
        ap = mask_ap(args.final, ids, args.instances, cat_by_id)

    pq = None
    if args.pq:
        if not os.path.isdir(args.panoptic_pngs):
            print("\n--pq asked but %s not found; run data/download_coco.sh again (it unpacks the PNGs)" % args.panoptic_pngs)
        else:
            pq = pq_metrics(args.final, ids, pan_annotations, args.panoptic_pngs, cat_by_id)
            print("\n%-8s %8s %8s %8s %8s" % ("PQ", "PQ", "SQ", "RQ", "classes"))
            for g in ["all", "things", "stuff"]:
                v = pq[g]
                if v["PQ"] is None:
                    print("%-8s   (no classes scored)" % g)
                else:
                    print("%-8s %8.3f %8.3f %8.3f %8d" % (g, v["PQ"], v["SQ"], v["RQ"], v["classes"]))

    # Print classes with low recall and frequent false positives
    present = [(k, v) for k, v in per_class.items() if v["gt_images"] >= 5]
    worst = sorted(present, key=lambda kv: kv[1]["recall"])[:10]
    print("\nlowest recall (classes present in >= 5 images):")
    for k, v in worst:
        print("  %-24s recall %.2f  (in %d images)" % (k, v["recall"], v["gt_images"]))
    fps = sorted(per_class.items(), key=lambda kv: -kv[1]["false_positive_images"])[:10]
    print("most false-positive classes:")
    for k, v in fps:
        print("  %-24s predicted but absent in %d images" % (k, v["false_positive_images"]))

    label = results_label(args.final)
    out = args.out or os.path.join("results", "%s_%s.json" % (label, args.split))
    write_json({"final": args.final, "label": label, "split": args.split, "images_scored": n,
                "inventory": summary, "mask_ap": ap, "pq": pq, "per_class": per_class}, out)
    print("\nmetrics ->", out)


if __name__ == "__main__":
    main()
