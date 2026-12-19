import argparse
import os
import time

import torch

from common import list_done_ids, load_image, read_json, rle_to_json, write_json


def build_generator(checkpoint, model_type, device, points_per_side,
                    pred_iou_thresh, stability_thresh, min_region):
    if model_type == "vit_t":
        from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry
    else:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device)
    sam.eval()

    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_thresh,
        box_nms_thresh=0.7,
        min_mask_region_area=min_region,
        output_mode="coco_rle",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/coco/val2017")
    parser.add_argument("--panoptic", default="data/coco/annotations/panoptic_val2017.json")
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--run", default="sam_b")
    parser.add_argument("--checkpoint", default="checkpoints/sam_vit_b_01ec64.pth")
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--points_per_side", type=int, default=32)
    parser.add_argument("--pred_iou_thresh", type=float, default=0.86)
    parser.add_argument("--stability_thresh", type=float, default=0.92)
    parser.add_argument("--min_region", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    ids = read_json(args.subset)[args.split]
    if args.limit:
        ids = ids[:args.limit]

    image_files = {}
    for img in read_json(args.panoptic)["images"]:
        image_files[img["id"]] = img["file_name"]

    out_dir = os.path.join("outputs", args.run, "masks")
    os.makedirs(out_dir, exist_ok=True)

    done = list_done_ids(out_dir)
    remaining = [image_id for image_id in ids if image_id not in done]
    print("Total images:", len(ids))
    print("Images remaining:", len(remaining))

    generator = build_generator(
        args.checkpoint, args.model_type, device, args.points_per_side,
        args.pred_iou_thresh, args.stability_thresh, args.min_region,
    )

    start = time.time()
    for n, image_id in enumerate(remaining):
        image = load_image(os.path.join(args.images, image_files[image_id]))
        height, width = image.shape[:2]

        masks = []
        for mask in generator.generate(image):
            masks.append({
                "rle": rle_to_json(mask["segmentation"]),
                "bbox": [float(v) for v in mask["bbox"]],
                "area": float(mask["area"]),
                "predicted_iou": float(mask["predicted_iou"]),
                "stability_score": float(mask["stability_score"]),
            })

        record = {
            "image_id": image_id,
            "file_name": image_files[image_id],
            "height": height,
            "width": width,
            "masks": masks,
        }
        write_json(record, os.path.join(out_dir, f"{image_id}.json"))

        if (n + 1) % 10 == 0 or n == len(remaining) - 1:
            per_image = (time.time() - start) / (n + 1)
            print(f"{n + 1}/{len(remaining)} images, {per_image:.1f}s per image, {len(masks)} masks", flush=True)

    print("Masks saved to:", out_dir)


if __name__ == "__main__":
    main()
