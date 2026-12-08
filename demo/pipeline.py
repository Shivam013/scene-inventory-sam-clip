
import os
import sys

import numpy as np

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

from common import (
    build_inventory,
    categories_by_id,
    draw_overlay,
    load_categories,
    rle_to_json
)

from label_masks import (
    build_text_features,
    classify_crops,
    crop_for_mask,
    load_clip
)

from postprocess import (
    containment_merge,
    filter_by_score_and_area,
    mask_nms
)

from run_sam import build_generator


def load_models(checkpoint, model_type, categories_path,
                device, points_per_side=32):

    categories = load_categories(categories_path)

    print("Loading SAM...")

    generator = build_generator(
        checkpoint,
        model_type,
        device,
        points_per_side,
        0.86,
        0.92,
        100
    )

    print("Loading CLIP...")

    clip, preprocess, tokenizer = load_clip(
        "ViT-B-32-quickgelu",
        "openai",
        device
    )

    text_features = build_text_features(
        clip, tokenizer, categories, device
    )

    return {
        "generator": generator,
        "clip": clip,
        "preprocess": preprocess,
        "text_features": text_features,
        "categories": categories,
        "cat_by_id": categories_by_id(categories),
        "device": device
    }


def process_image(models, image, variant="crop",
                  score_thresh=0.3, use_merge=True):

    if variant not in ("crop", "masked"):
        raise ValueError("Unsupported classification variant")

    image = np.ascontiguousarray(image[:, :, :3])

    h, w = image.shape[:2]
    categories = models["categories"]

    # Generate SAM masks
    sam_masks = models["generator"].generate(image)

    masks = []

    for mask in sam_masks:
        masks.append({
            "rle": rle_to_json(mask["segmentation"]),
            "bbox": [float(v) for v in mask["bbox"]],
            "area": float(mask["area"])
        })

    if not masks:
        inventory = build_inventory([], models["cat_by_id"])
        return image.copy(), [], inventory

    # Classify each mask with CLIP
    crops = [
        crop_for_mask(image, mask, variant, 0.1)
        for mask in masks
    ]

    probabilities = classify_crops(
        models["clip"],
        models["preprocess"],
        models["text_features"],
        crops,
        models["device"],
        64
    )

    for mask, probs in zip(masks, probabilities):
        best = int(np.argmax(probs))

        mask["label_id"] = categories[best]["id"]
        mask["label_name"] = categories[best]["name"]
        mask["score"] = float(probs[best])

    # Filter low-confidence and small masks
    masks = filter_by_score_and_area(
        masks, score_thresh, 0.001, h * w
    )

    masks = mask_nms(masks, 0.8)

    if use_merge:
        masks = containment_merge(masks, 0.85)

    # Generate visualization and inventory
    overlay = draw_overlay(image, masks)

    inventory = build_inventory(
        masks, models["cat_by_id"]
    )

    return overlay, masks, inventory