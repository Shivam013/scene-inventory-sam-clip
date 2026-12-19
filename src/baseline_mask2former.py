import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from common import build_inventory, categories_by_id, list_done_ids, load_categories, mask_to_rle, read_json, write_json


def bbox_of(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/coco/val2017")
    parser.add_argument("--panoptic", default="data/coco/annotations/panoptic_val2017.json")
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--categories", default="data/categories.json")
    parser.add_argument("--model", default="facebook/mask2former-swin-tiny-coco-panoptic")
    parser.add_argument("--run", default="mask2former")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    id_by_name = {}
    for category in categories:
        id_by_name[category["name"]] = category["id"]

    ids = read_json(args.subset)[args.split]
    if args.limit:
        ids = ids[:args.limit]

    file_by_id = {}
    for image in read_json(args.panoptic)["images"]:
        file_by_id[image["id"]] = image["file_name"]

    out_dir = os.path.join("outputs", args.run, "final")
    os.makedirs(out_dir, exist_ok=True)

    done = list_done_ids(out_dir)
    remaining = [image_id for image_id in ids if image_id not in done]
    print("Images remaining:", len(remaining))
    print("Already done:", len(ids) - len(remaining))

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model)
    model = model.to(device)
    model.eval()

    # the model's own label ids -> COCO category ids
    model_to_coco = {}
    stuff_label_ids = set()
    for idx, name in model.config.id2label.items():
        if name not in id_by_name:
            raise SystemExit(f"Model class '{name}' not found in categories.json")
        coco_id = id_by_name[name]
        model_to_coco[int(idx)] = coco_id
        if cat_by_id[coco_id]["isthing"] == 0:
            stuff_label_ids.add(int(idx))

    start = time.time()
    for n, image_id in enumerate(remaining):
        image = Image.open(os.path.join(args.images, file_by_id[image_id])).convert("RGB")
        width, height = image.size
        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        result = processor.post_process_panoptic_segmentation(
            outputs,
            target_sizes=[(height, width)],
            threshold=args.threshold,
            label_ids_to_fuse=stuff_label_ids,
        )[0]
        segmentation = result["segmentation"].cpu().numpy()

        masks = []
        for segment in result["segments_info"]:
            region = segmentation == segment["id"]
            area = region.sum()
            if area == 0:
                continue
            coco_id = model_to_coco[int(segment["label_id"])]
            masks.append({
                "rle": mask_to_rle(region),
                "bbox": bbox_of(region),
                "area": float(area),
                "label_id": coco_id,
                "label_name": cat_by_id[coco_id]["name"],
                "score": float(segment["score"]),
            })

        record = {
            "image_id": image_id,
            "file_name": file_by_id[image_id],
            "height": height,
            "width": width,
            "masks": masks,
            "inventory": build_inventory(masks, cat_by_id),
            "model": args.model,
        }
        write_json(record, os.path.join(out_dir, f"{image_id}.json"))

        if (n + 1) % 20 == 0 or n == len(remaining) - 1:
            per_image = (time.time() - start) / (n + 1)
            print(f"{n + 1}/{len(remaining)} images, {per_image:.2f}s per image", flush=True)

    print("Results saved to:", out_dir)


if __name__ == "__main__":
    main()
