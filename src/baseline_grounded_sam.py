"""Generate masks using Grounding DINO and SAM"""

import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from common import (build_inventory, categories_by_id, list_done_ids, load_categories,
                    mask_to_rle, read_json, write_json)


# Load the object detector
def load_detector(model_name, device):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    name = model_name or "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(name)
    model = model.to(device).eval()
    return processor, model


# Match detected phrases to COCO categories
def phrase_to_class(phrase, chunk):
    phrase = phrase.strip().lower()
    if not phrase:
        return None
    for category in chunk:
        if phrase == category["prompt_name"]:
            return category
    for category in chunk:
        if category["prompt_name"] in phrase or phrase in category["prompt_name"]:
            return category
    return None


# Detect boxes using groups of category prompts
@torch.no_grad()
def detect_gdino(processor, model, pil_image, categories, device, chunk_size, box_thr, text_thr, dropped):
    boxes, scores, category_ids = [], [], []
    width, height = pil_image.size
    for start in range(0, len(categories), chunk_size):
        chunk = sorted(categories[start:start + chunk_size], key=lambda category: -len(category["prompt_name"]))
        text = ". ".join(category["prompt_name"] for category in chunk) + "."
        inputs = processor(images=pil_image, text=text, return_tensors="pt").to(device)
        outputs = model(**inputs)
        try:
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_thr, text_threshold=text_thr, target_sizes=[(height, width)])[0]
        except TypeError:
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_thr, text_threshold=text_thr, target_sizes=[(height, width)])[0]
        phrases = result.get("text_labels")
        if phrases is None or (len(phrases) and not isinstance(phrases[0], str)):
            phrases = result["labels"]
        for box, score, phrase in zip(result["boxes"], result["scores"], phrases):
            category = phrase_to_class(str(phrase), chunk)
            if category is None:
                dropped[0] += 1
                continue
            boxes.append(box.tolist())
            scores.append(float(score))
            category_ids.append(category["id"])
    return boxes, scores, category_ids


# Remove overlapping boxes of the same class
def nms_per_class(boxes, scores, category_ids, iou_thr, max_det):
    from torchvision.ops import batched_nms
    if not boxes:
        return [], [], []
    box_tensor = torch.tensor(boxes, dtype=torch.float)
    score_tensor = torch.tensor(scores, dtype=torch.float)
    category_tensor = torch.tensor(category_ids)
    keep = batched_nms(box_tensor, score_tensor, category_tensor, iou_thr)[:max_det].tolist()
    return [boxes[i] for i in keep], [scores[i] for i in keep], [category_ids[i] for i in keep]


# Load SAM for box-based segmentation
def load_sam_predictor(checkpoint, model_type, device):
    if model_type == "vit_t":
        from mobile_sam import SamPredictor, sam_model_registry
    else:
        from segment_anything import SamPredictor, sam_model_registry
    sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device).eval()
    return SamPredictor(sam)


# Generate one mask for each detected box
@torch.no_grad()
def masks_from_boxes(predictor, image, boxes, device, batch=32):
    predictor.set_image(image)
    regions = []
    for start in range(0, len(boxes), batch):
        box_tensor = torch.tensor(boxes[start:start + batch], dtype=torch.float, device=device)
        transformed_boxes = predictor.transform.apply_boxes_torch(box_tensor, image.shape[:2])
        masks, _, _ = predictor.predict_torch(point_coords=None, point_labels=None, boxes=transformed_boxes,
                                              multimask_output=False)
        regions.extend(list(masks[:, 0].cpu().numpy().astype(bool)))
    return regions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/coco/val2017")
    parser.add_argument("--panoptic", default="data/coco/annotations/panoptic_val2017.json")
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--categories", default="data/categories.json")
    parser.add_argument("--detector", default="gdino", choices=["gdino"])
    parser.add_argument("--detector_model", default="", help="HF model id; default per detector")
    parser.add_argument("--run", default="", help="output folder; default grounded_sam")
    parser.add_argument("--chunk", type=int, default=20, help="gdino: class names per text prompt")
    parser.add_argument("--box_thr", type=float, default=0.3)
    parser.add_argument("--text_thr", type=float, default=0.25)
    parser.add_argument("--nms_thr", type=float, default=0.7)
    parser.add_argument("--max_det", type=int, default=100)
    parser.add_argument("--checkpoint", default="checkpoints/sam_vit_b_01ec64.pth")
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.chunk <= 0 or args.limit < 0:
        parser.error("--chunk must be positive and --limit must be nonnegative")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    run = args.run or "grounded_sam"

    categories = load_categories(args.categories)
    cat_by_id = categories_by_id(categories)
    ids = read_json(args.subset)[args.split]
    if args.limit:
        ids = ids[:args.limit]
    pan = read_json(args.panoptic)
    file_names = {img["id"]: img["file_name"] for img in pan["images"]}

    out_dir = os.path.join("outputs", run, "final")
    os.makedirs(out_dir, exist_ok=True)
    done = list_done_ids(out_dir)
    remaining_ids = [i for i in ids if i not in done]
    print("Images remaining:", len(remaining_ids))
    print("Already done:", len(ids) - len(remaining_ids))

    processor, detector = load_detector(args.detector_model, device)
    predictor = load_sam_predictor(args.checkpoint, args.model_type, device)
    dropped = [0]

    start_time = time.time()
    for index, image_id in enumerate(remaining_ids):
        path = os.path.join(args.images, file_names[image_id])
        pil_image = Image.open(path).convert("RGB")
        image = np.array(pil_image)
        height, width = image.shape[:2]

        boxes, scores, category_ids = detect_gdino(
            processor, detector, pil_image, categories, device,
            args.chunk, args.box_thr, args.text_thr, dropped
        )
        boxes, scores, category_ids = nms_per_class(boxes, scores, category_ids, args.nms_thr, args.max_det)

        masks = []
        if boxes:
            regions = masks_from_boxes(predictor, image, boxes, device)
            for box, score, category_id, region in zip(boxes, scores, category_ids, regions):
                if region.sum() == 0:
                    continue
                x0, y0, x1, y1 = box
                masks.append({"rle": mask_to_rle(region), "bbox": [x0, y0, x1 - x0, y1 - y0],
                              "area": float(region.sum()), "label_id": category_id,
                              "label_name": cat_by_id[category_id]["name"], "score": float(score)})

        record = {
            "image_id": image_id,
            "file_name": file_names[image_id],
            "height": height,
            "width": width,
            "masks": masks,
            "inventory": build_inventory(masks, cat_by_id),
            "detector": args.detector
        }
        write_json(record, os.path.join(out_dir, f"{image_id}.json"))

        if (index + 1) % 10 == 0 or index == len(remaining_ids) - 1:
            per_image = (time.time() - start_time) / (index + 1)
            print(f"{index + 1}/{len(remaining_ids)} images, {per_image:.2f}s per image, "
                  f"{len(masks)} detections, {dropped[0]} dropped phrases", flush=True)

    print("Results saved to:", out_dir)


if __name__ == "__main__":
    main()
