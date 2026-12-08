"""CPU smoke test using synthetic COCO data."""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
from common import mask_to_rle, read_json

# a few real COCO panoptic ids
CATS = [
    {"id": 1, "name": "person", "isthing": 1, "supercategory": "person"},
    {"id": 3, "name": "car", "isthing": 1, "supercategory": "vehicle"},
    {"id": 18, "name": "dog", "isthing": 1, "supercategory": "animal"},
    {"id": 119, "name": "grass-merged", "isthing": 0, "supercategory": "plant"},
    {"id": 187, "name": "sky-other-merged", "isthing": 0, "supercategory": "sky"},
]
H, W = 96, 128


def rect_mask(x0, y0, x1, y1):
    m = np.zeros((H, W), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def build_fake_coco(root, n_images=12):
    img_dir = os.path.join(root, "data", "coco", "val2017")
    ann_dir = os.path.join(root, "data", "coco", "annotations")
    os.makedirs(img_dir)
    os.makedirs(ann_dir)

    images, pan_anns, inst_anns = [], [], []
    truth = {}
    ann_id = 1
    rng = np.random.RandomState(0)
    for i in range(n_images):
        image_id = 1000 + i
        fname = "%012d.jpg" % image_id
        Image.fromarray(rng.randint(0, 255, (H, W, 3), dtype=np.uint8)).save(os.path.join(img_dir, fname))
        images.append({"id": image_id, "file_name": fname, "height": H, "width": W})

        objs = [(1, rect_mask(5, 10, 40, 80)),        # person
                (1, rect_mask(50, 20, 70, 90)),       # second person
                (3, rect_mask(80, 50, 125, 90)),      # car
                (187, rect_mask(0, 0, 128, 8)),       # sky strip
                (119, rect_mask(0, 90, 128, 96))]     # grass strip
        if i % 3 == 0:
            objs.append((18, rect_mask(42, 60, 48, 70)))   # small dog
        truth[image_id] = objs

        segs = []
        for k, (cid, m) in enumerate(objs):
            rle = mask_to_rle(m)
            ys, xs = np.where(m)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
            segs.append({"id": k + 1, "category_id": cid, "iscrowd": 0, "bbox": bbox, "area": int(m.sum())})
            if cid in (1, 3, 18):
                inst_anns.append({"id": ann_id, "image_id": image_id, "category_id": cid, "segmentation": rle,
                                  "area": float(m.sum()), "bbox": [float(b) for b in bbox], "iscrowd": 0})
                ann_id += 1
        pan_anns.append({"image_id": image_id, "file_name": fname.replace(".jpg", ".png"), "segments_info": segs})

        # panoptic PNG: segment id encoded as R + 256 G + 256^2 B
        png = np.zeros((H, W, 3), dtype=np.uint8)
        for k, (cid, m) in enumerate(objs):
            sid = k + 1
            png[m] = [sid % 256, (sid // 256) % 256, sid // 65536]
        os.makedirs(os.path.join(ann_dir, "panoptic_val2017"), exist_ok=True)
        Image.fromarray(png).save(os.path.join(ann_dir, "panoptic_val2017", fname.replace(".jpg", ".png")))

    with open(os.path.join(ann_dir, "panoptic_val2017.json"), "w") as f:
        json.dump({"images": images, "annotations": pan_anns, "categories": CATS}, f)
    things = [c for c in CATS if c["isthing"]]
    with open(os.path.join(ann_dir, "instances_val2017.json"), "w") as f:
        json.dump({"images": images, "annotations": inst_anns, "categories": things}, f)
    return truth


# Add correct masks and extra masks for filtering tests
def fake_labels(root, truth, split_ids, categories):
    out = os.path.join(root, "outputs", "sam_b", "labels_crop")
    os.makedirs(out)
    name_of = {c["id"]: c["name"] for c in categories}
    for image_id in split_ids:
        masks = []

        def add(cid, m, score, iou=0.9):
            ys, xs = np.where(m)
            masks.append({"rle": mask_to_rle(m), "area": float(m.sum()),
                          "bbox": [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)],
                          "predicted_iou": iou, "stability_score": 0.95,
                          "label_id": cid, "label_name": name_of[cid], "score": score, "top5": [[cid, score]]})

        for cid, m in truth[image_id]:
            add(cid, m, 0.8)
        # near-duplicate of person 1 -> NMS
        add(1, rect_mask(5, 10, 40, 79), 0.6)
        # head inside person 1, same label -> merge
        add(1, rect_mask(10, 15, 30, 40), 0.7)
        # low score duplicate -> threshold (and NMS)
        add(3, rect_mask(80, 50, 125, 90), 0.1)
        # 4-pixel speck -> min area
        add(18, rect_mask(60, 60, 62, 62), 0.9)
        with open(os.path.join(out, "%d.json" % image_id), "w") as f:
            json.dump({"image_id": image_id, "file_name": "%012d.jpg" % image_id, "height": H, "width": W,
                       "masks": masks, "variant": "crop"}, f)


def run(cmd, cwd):
    print("\n$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit("FAILED: " + " ".join(cmd))
    return r.stdout


def main():
    root = tempfile.mkdtemp(prefix="scene_smoke_")
    try:
        truth = build_fake_coco(root)
        py = sys.executable
        src = os.path.join(REPO, "src")

        run([py, os.path.join(src, "make_subset.py"), "--panoptic", "data/coco/annotations/panoptic_val2017.json",
             "--n_dev", "4", "--n_test", "6"], root)
        subset = read_json(os.path.join(root, "data", "subset.json"))
        categories = read_json(os.path.join(root, "data", "categories.json"))
        assert not set(subset["dev"]) & set(subset["test"]), "dev/test overlap"
        assert len(categories) == 5 and categories[3]["prompt_name"] == "grass", categories

        fake_labels(root, truth, subset["dev"], categories)

        run([py, os.path.join(src, "postprocess.py"), "--split", "dev", "--variant", "crop",
             "--score_thresh", "0.3"], root)

        # Check that only the expected masks remain
        for image_id in subset["dev"]:
            record = read_json(os.path.join(root, "outputs", "sam_b", "final_crop_t0.30", f"{image_id}.json"))
            assert len(record["masks"]) == len(truth[image_id]), record

        out = run([py, os.path.join(src, "evaluate.py"), "--final", "outputs/sam_b/final_crop_t0.30",
                   "--split", "dev", "--pq"], root)
        metrics = read_json(os.path.join(root, "results", "sam_b__crop_t0.30_dev.json"))
        inv = metrics["inventory"]
        assert inv["all_f1"] == 1.0 and inv["things_f1"] == 1.0 and inv["stuff_f1"] == 1.0, inv
        assert inv["things_count_mae"] == 0.0, inv
        assert metrics["mask_ap"] is not None and metrics["mask_ap"]["AP"] > 0.95, metrics["mask_ap"]
        assert metrics["pq"]["all"]["PQ"] == 1.0 and metrics["pq"]["stuff"]["PQ"] == 1.0, metrics["pq"]

        # Check PQ with incorrect labels
        wrong_dir = os.path.join(root, "outputs", "sam_b", "final_wrong")
        os.makedirs(wrong_dir)
        for image_id in subset["dev"]:
            rec = read_json(os.path.join(root, "outputs", "sam_b", "final_crop_t0.30", "%d.json" % image_id))
            for m in rec["masks"]:
                if m["label_id"] == 3:
                    m["label_id"], m["label_name"] = 18, "dog"
            with open(os.path.join(wrong_dir, "%d.json" % image_id), "w") as f:
                json.dump(rec, f)
        run([py, os.path.join(src, "evaluate.py"), "--final", "outputs/sam_b/final_wrong", "--split", "dev",
             "--pq", "--skip_ap"], root)
        pq_wrong = read_json(os.path.join(root, "results", "sam_b__wrong_dev.json"))["pq"]
        assert pq_wrong["things"]["PQ"] < 0.7 and pq_wrong["stuff"]["PQ"] == 1.0, pq_wrong

        # Check counting error without containment filtering
        run([py, os.path.join(src, "postprocess.py"), "--split", "dev", "--variant", "crop",
             "--score_thresh", "0.3", "--no_merge", "--name", "nomerge"], root)
        run([py, os.path.join(src, "evaluate.py"), "--final", "outputs/sam_b/final_nomerge",
             "--split", "dev", "--skip_ap"], root)
        m2 = read_json(os.path.join(root, "results", "sam_b__nomerge_dev.json"))["inventory"]
        assert m2["all_recall"] == 1.0 and m2["all_precision"] == 1.0, m2
        assert m2["things_count_mae"] > 0, m2

        print("\nSMOKE TEST PASSED")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
