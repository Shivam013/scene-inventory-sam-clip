"""
file to keep helper funcs
"""

import json
import os
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from collections import Counter


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img)

# more readable version of COCO tag, so CLIP can understand better
NAME_OVERRIDES = {
    "wall-brick": "brick wall",
    "wall-stone": "stone wall",
    "wall-tile": "tile wall",
    "wall-wood": "wooden wall",
    "wall-other-merged": "wall",
    "floor-wood": "wooden floor",
    "floor-other-merged": "floor",
    "window-blind": "window blind",
    "window-other": "window",
    "door-stuff": "door",
    "food-other-merged": "food",
    "water-other": "water",
    "sky-other-merged": "sky",
    "playingfield": "playing field",
    "building-other-merged": "building",
}

def clean_name(name):
    if name in NAME_OVERRIDES:
        return NAME_OVERRIDES[name]
    name = name.replace("-merged", "")
    name = name.replace("-other", "")
    name = name.replace("-", " ")
    return name

# If we resume if a runtime is deleted, this knows which ids to not pred for again
def list_done_ids(pred_dir):
    done = set()

    if not os.path.isdir(pred_dir):
        return done

    for name in os.listdir(pred_dir):
        if name.endswith(".json"):
            done.add(int(name[:-5]))

    return done


#RLE and JSON conversions to and from
def rle_to_json(rle):
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {"size": list(rle["size"]), "counts": counts}

def rle_from_json(rle):
    counts = rle["counts"]

    if isinstance(counts, str):
        counts = counts.encode("utf-8")

    return {"size": rle["size"], "counts": counts}

def rle_iou_matrix(rles1, rles2):
    masks1 = [rle_from_json(rle) for rle in rles1]
    masks2 = [rle_from_json(rle) for rle in rles2]

    return mask_utils.iou(masks1, masks2, [0] * len(masks2))

# RLE to bool mask
def rle_to_mask(rle):
    return mask_utils.decode(rle_from_json(rle)).astype(bool)

# bool mask to RLE
def mask_to_rle(mask):
    arr = np.asfortranarray(mask.astype(np.uint8))
    return rle_to_json(mask_utils.encode(arr))

def load_categories(path):
    return read_json(path)

def categories_by_id(categories):
    return {category["id"]: category for category in categories}

# Building inventory will count objects and partition items
def build_inventory(masks, cat_by_id):
    counts_by_id = Counter(mask["label_id"] for mask in masks)

    counts = {}
    things = {}
    stuff = []

    for label_id, count in counts_by_id.items():
        category = cat_by_id[label_id]
        name = category["name"]

        counts[name] = count

        if category["isthing"]:
            things[name] = count
        else:
            stuff.append(name)

    return {
        "counts": counts,
        "things": things,
        "stuff": sorted(stuff)
    }

# Generate a name for the evaluation results
def results_label(final_dir):
    final_dir = os.path.normpath(final_dir)
    name = os.path.basename(final_dir)
    run = os.path.basename(os.path.dirname(final_dir))

    if name == "final":
        return run

    if name.startswith("final_"):
        name = name[len("final_"):]

    return run + "__" + name

def color_for(label_id):
    rng = np.random.RandomState(label_id * 7919)
    return rng.randint(60, 255, size=3)

def draw_overlay(image, masks, alpha=0.5):
    out = image.astype(np.float32).copy()

    for mask in masks:
        region = rle_to_mask(mask["rle"])
        color = color_for(mask["label_id"])

        out[region] = (
            (1 - alpha) * out[region] + alpha * color
        )

    return out.clip(0, 255).astype(np.uint8)