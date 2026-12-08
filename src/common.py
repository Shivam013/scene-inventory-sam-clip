"""
file to keep helper funcs
"""

import json
import os
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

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

# RLE to bool mask
def rle_to_mask(rle):
    return mask_utils.decode(rle_from_json(rle)).astype(bool)

def load_categories(path):
    return read_json(path)