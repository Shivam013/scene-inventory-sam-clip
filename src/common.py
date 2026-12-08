"""
helper funcs

fyi:
categories.json  -> [{"id", "name", "isthing", "prompt_name"}]
subset.json      -> {"dev": [image_ids], "test": [image_ids]}
preds/<id>.json  -> {"image_id", "file_name", "height", "width",
                     "masks": [{rle, bbox, area, predicted_iou, stability_score,
                                 label_id, label_name, score, top5} ]}
"""

import json
import os

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


# ---------------------------------------------------------------- files ----

def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def load_image(path):
    """Returns an RGB uint8 numpy array (H, W, 3)."""
    img = Image.open(path).convert("RGB")
    return np.array(img)


def results_label(final_dir):
    """
    A unique, readable label for a prediction folder, used to name results files:
      outputs/sam_b/final_crop      -> sam_b__crop
      outputs/mask2former/final     -> mask2former
      outputs/mobilesam/final_crop  -> mobilesam__crop
    (Naming by the last folder alone made different runs overwrite each other.)
    """
    final_dir = os.path.normpath(final_dir)
    name = os.path.basename(final_dir)
    run = os.path.basename(os.path.dirname(final_dir))
    if name == "final":
        return run
    if name.startswith("final_"):
        name = name[len("final_"):]
    return run + "__" + name


def list_done_ids(pred_dir):
    """Image ids that already have a prediction file. Used to resume a job."""
    done = set()
    if not os.path.isdir(pred_dir):
        return done
    for name in os.listdir(pred_dir):
        if name.endswith(".json"):
            done.add(int(name[:-5]))
    return done


# ----------------------------------------------------------- categories ----

# COCO panoptic stuff names are things like "wall-other-merged". These are
# the words we actually want to show CLIP.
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
    """'tree-merged' -> 'tree', 'fence-merged' -> 'fence', etc."""
    if name in NAME_OVERRIDES:
        return NAME_OVERRIDES[name]
    name = name.replace("-merged", "")
    name = name.replace("-other", "")
    name = name.replace("-", " ")
    return name


def load_categories(path):
    """Returns the list from categories.json."""
    return read_json(path)


def categories_by_id(categories):
    return {c["id"]: c for c in categories}


def build_inventory(masks, cat_by_id):
    """
    The scene inventory: {"counts": {"person": 3, "sky-other-merged": 1},
                          "things": {"person": 3}, "stuff": ["sky-other-merged"]}
    """
    from collections import Counter

    counts_by_id = Counter(m["label_id"] for m in masks)
    counts, things, stuff = {}, {}, []
    for label_id, n in counts_by_id.items():
        cat = cat_by_id[label_id]
        counts[cat["name"]] = n
        if cat["isthing"]:
            things[cat["name"]] = n
        else:
            stuff.append(cat["name"])
    return {"counts": counts, "things": things, "stuff": sorted(stuff)}


# ------------------------------------------------------------------ RLE ----

def rle_to_json(rle):
    """pycocotools gives bytes for 'counts'; JSON needs a string."""
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {"size": list(rle["size"]), "counts": counts}


def rle_from_json(rle):
    """pycocotools accepts str counts in decode, but encode them to be safe."""
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("utf-8")
    return {"size": rle["size"], "counts": counts}


def mask_to_rle(mask_bool):
    """Boolean (H, W) array -> JSON-safe RLE."""
    arr = np.asfortranarray(mask_bool.astype(np.uint8))
    return rle_to_json(mask_utils.encode(arr))


def rle_to_mask(rle):
    """JSON RLE -> boolean (H, W) array."""
    return mask_utils.decode(rle_from_json(rle)).astype(bool)


def rle_area(rle):
    return float(mask_utils.area(rle_from_json(rle)))


def rle_iou_matrix(rles_a, rles_b):
    """IoU between every pair. Returns a (len(a), len(b)) numpy array."""
    a = [rle_from_json(r) for r in rles_a]
    b = [rle_from_json(r) for r in rles_b]
    iscrowd = [0] * len(b)
    return np.array(mask_utils.iou(a, b, iscrowd))


# ------------------------------------------------------------- drawing ----

def color_for(label_id):
    """A fixed colour per class so overlays are consistent between images."""
    rng = np.random.RandomState(label_id * 7919)
    return rng.randint(60, 255, size=3)


def draw_overlay(image, masks, alpha=0.5):
    """
    image: (H, W, 3) uint8. masks: list of pred dicts with 'rle' and 'label_id'.
    Returns a new (H, W, 3) uint8 array with coloured masks blended in.
    """
    out = image.astype(np.float32).copy()
    for m in masks:
        region = rle_to_mask(m["rle"])
        color = color_for(m.get("label_id", 0)).astype(np.float32)
        out[region] = (1 - alpha) * out[region] + alpha * color
    return out.clip(0, 255).astype(np.uint8)


def save_overlay_png(image, masks, path, font_scale=0.5):
    """Overlay plus a text label at each mask's box corner."""
    import cv2

    canvas = draw_overlay(image, masks)
    canvas = np.ascontiguousarray(canvas[:, :, ::-1])  # RGB -> BGR for cv2
    for m in masks:
        x, y, w, h = [int(v) for v in m["bbox"]]
        text = "%s %.2f" % (m.get("label_name", "?"), m.get("score", 0))
        cv2.putText(canvas, text, (x, max(y + 14, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, text, (x, max(y + 14, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, canvas)
