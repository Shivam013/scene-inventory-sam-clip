import argparse
import os
import time

import numpy as np
import torch
import open_clip
from PIL import Image

from common import (
    list_done_ids,
    load_categories,
    load_image,
    read_json,
    rle_to_mask,
    write_json
)


TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a close-up photo of a {}.",
    "a cropped photo of a {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a blurry photo of a {}."
]

GREY = np.array([124, 116, 104], dtype=np.uint8)


# Load the pretrained CLIP model
def load_clip(model_name, pretrained, device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )

    model = model.to(device)
    model.eval()

    tokenizer = open_clip.get_tokenizer(model_name)

    return model, preprocess, tokenizer


# Generate a text embedding for each category
@torch.no_grad()
def build_text_features(model, tokenizer, categories, device):
    features = []

    for category in categories:
        prompts = [
            template.format(category["prompt_name"])
            for template in TEMPLATES
        ]

        tokens = tokenizer(prompts).to(device)
        text_features = model.encode_text(tokens).float()

        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        )

        text_features = text_features.mean(dim=0)
        text_features = text_features / text_features.norm()

        features.append(text_features)

    return torch.stack(features)


# Crop the region around a mask
def crop_for_mask(image, mask_rec, variant, pad_frac):
    height, width = image.shape[:2]
    x, y, box_width, box_height = mask_rec["bbox"]

    pad_x = box_width * pad_frac
    pad_y = box_height * pad_frac

    x0 = int(max(0, x - pad_x))
    y0 = int(max(0, y - pad_y))
    x1 = int(min(width, x + box_width + pad_x + 1))
    y1 = int(min(height, y + box_height + pad_y + 1))

    crop = image[y0:y1, x0:x1].copy()

    # Remove the background for masked classification
    if variant == "masked":
        mask = rle_to_mask(mask_rec["rle"])
        region = mask[y0:y1, x0:x1]
        crop[~region] = GREY

    if crop.shape[0] < 2 or crop.shape[1] < 2:
        crop = np.full((8, 8, 3), GREY, dtype=np.uint8)

    return Image.fromarray(crop)


# Compare image features against category text features
@torch.no_grad()
def classify_crops(model, preprocess, text_features, crops,
                   device, batch_size):

    probabilities = []

    for start in range(0, len(crops), batch_size):
        batch = crops[start:start + batch_size]

        images = torch.stack([
            preprocess(image) for image in batch
        ]).to(device)

        image_features = model.encode_image(images).float()

        image_features = image_features / image_features.norm(
            dim=-1, keepdim=True
        )

        logits = 100.0 * image_features @ text_features.T
        probs = logits.softmax(dim=-1)

        probabilities.append(probs.cpu().numpy())

    if not probabilities:
        return np.zeros((0, text_features.shape[0]))

    return np.concatenate(probabilities, axis=0)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--images", default="data/coco/val2017")
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--split", default="dev",
                        choices=["dev", "test"])
    parser.add_argument("--categories", default="data/categories.json")
    parser.add_argument("--run", default="sam_b")
    parser.add_argument("--variant", default="crop",
                        choices=["crop", "masked"])
    parser.add_argument("--pad_frac", type=float, default=0.1)
    parser.add_argument("--tag", default="")
    parser.add_argument("--clip_model", default="ViT-B-32-quickgelu")
    parser.add_argument("--clip_pretrained", default="openai")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    categories = load_categories(args.categories)
    ids = read_json(args.subset)[args.split]

    if args.limit:
        ids = ids[:args.limit]

    mask_dir = os.path.join("outputs", args.run, "masks")

    out_dir = os.path.join(
        "outputs", args.run, "labels_" + args.variant + args.tag
    )

    os.makedirs(out_dir, exist_ok=True)

    done = list_done_ids(out_dir)
    remaining_ids = []

    for image_id in ids:
        mask_path = os.path.join(mask_dir, f"{image_id}.json")

        if image_id not in done and os.path.exists(mask_path):
            remaining_ids.append(image_id)

    print("Images to label:", len(remaining_ids))

    model, preprocess, tokenizer = load_clip(
        args.clip_model, args.clip_pretrained, device
    )

    text_features = build_text_features(
        model, tokenizer, categories, device
    )

    start_time = time.time()

    for n, image_id in enumerate(remaining_ids):
        record = read_json(
            os.path.join(mask_dir, f"{image_id}.json")
        )

        image = load_image(
            os.path.join(args.images, record["file_name"])
        )

        crops = []

        for mask in record["masks"]:
            crop = crop_for_mask(
                image, mask, args.variant, args.pad_frac
            )
            crops.append(crop)

        probabilities = classify_crops(
            model, preprocess, text_features,
            crops, device, args.batch_size
        )

        # Save the predicted class and top 5 predictions
        for mask, probs in zip(record["masks"], probabilities):
            order = np.argsort(-probs)[:5]
            best = int(order[0])

            mask["label_id"] = categories[best]["id"]
            mask["label_name"] = categories[best]["name"]
            mask["score"] = float(probs[best])

            mask["top5"] = [
                [categories[int(i)]["id"], float(probs[i])]
                for i in order
            ]

        record["variant"] = args.variant

        record["label_config"] = {
            "pad_frac": args.pad_frac,
            "stuff_prior_frac": 0.0,
            "clip_model": args.clip_model,
            "clip_pretrained": args.clip_pretrained
        }

        write_json(
            record, os.path.join(out_dir, f"{image_id}.json")
        )

        per_image = (time.time() - start_time) / (n + 1)

        print(
            f"{n + 1}/{len(remaining_ids)} images, "
            f"{per_image:.2f}s per image",
            flush=True
        )

    print("Labels saved to:", out_dir)


if __name__ == "__main__":
    main()