
import argparse
import os

import cv2
import numpy as np

from common import (
    categories_by_id,
    color_for,
    load_categories,
    load_image,
    read_json,
    rle_to_mask
)
from evaluate import load_gt_panoptic_png, prf


def put_label(image, text, x, y):
    y = max(y + 12, 12)

    cv2.putText(
        image, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (255, 255, 255), 2, cv2.LINE_AA
    )

    cv2.putText(
        image, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (0, 0, 0), 1, cv2.LINE_AA
    )


def panel_from_masks(image, masks, cat_by_id, alpha=0.55):
    out = image.astype(np.float32).copy()

    # Overlay each predicted mask
    for mask in masks:
        region = rle_to_mask(mask["rle"])
        color = color_for(mask["label_id"]).astype(np.float32)

        out[region] = (
            (1 - alpha) * out[region] + alpha * color
        )

    # Convert RGB to BGR for OpenCV
    out = np.ascontiguousarray(
        out.clip(0, 255).astype(np.uint8)[:, :, ::-1]
    )

    # Add category labels
    for mask in masks:
        x, y, w, h = [int(v) for v in mask["bbox"]]

        name = cat_by_id[mask["label_id"]]["name"]
        name = name.replace("-merged", "").replace("-other", "")

        put_label(out, name, x, y)

    return out


def panel_from_gt(image, gt_map, segments_info, cat_by_id,
                  alpha=0.55):

    out = image.astype(np.float32).copy()
    labels = []

    for segment in segments_info:
        region = gt_map == segment["id"]

        if region.sum() == 0:
            continue

        category_id = segment["category_id"]
        color = color_for(category_id).astype(np.float32)

        out[region] = (
            (1 - alpha) * out[region] + alpha * color
        )

        ys, xs = np.where(region)

        name = cat_by_id[category_id]["name"]
        name = name.replace("-merged", "").replace("-other", "")

        labels.append((name, int(xs.min()), int(ys.min())))

    out = np.ascontiguousarray(
        out.clip(0, 255).astype(np.uint8)[:, :, ::-1]
    )

    for name, x, y in labels:
        put_label(out, name, x, y)

    return out


def with_title(panel, title, width):
    height = panel.shape[0]
    scale = width / panel.shape[1]

    panel = cv2.resize(
        panel, (width, int(height * scale))
    )

    title_bar = np.full((26, width, 3), 30, dtype=np.uint8)

    cv2.putText(
        title_bar, title, (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1, cv2.LINE_AA
    )

    return np.vstack([title_bar, panel])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images", default="data/coco/val2017"
    )
    parser.add_argument(
        "--panoptic",
        default="data/coco/annotations/panoptic_val2017.json"
    )
    parser.add_argument(
        "--panoptic_pngs",
        default="data/coco/annotations/panoptic_val2017"
    )
    parser.add_argument("--subset", default="data/subset.json")
    parser.add_argument("--categories", default="data/categories.json")

    parser.add_argument(
        "--split", default="dev", choices=["dev", "test"]
    )
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--ids", type=int, nargs="*", default=None)

    parser.add_argument(
        "--ours", default="outputs/sam_b/final_crop_t0.30"
    )

    parser.add_argument(
        "--others", nargs="*", default=[
            "outputs/sam_b/final_masked_t0.30",
            "outputs/grounded_sam/final",
            "outputs/mask2former/final"
        ]
    )

    parser.add_argument(
        "--titles", nargs="*", default=[
            "CLIP Masked",
            "Grounded-SAM",
            "Mask2Former"
        ]
    )

    parser.add_argument("--width", type=int, default=380)
    parser.add_argument("--out", default="outputs/compare")

    args = parser.parse_args()

    if len(args.others) != len(args.titles):
        raise ValueError("Each prediction directory needs a title")

    cat_by_id = categories_by_id(
        load_categories(args.categories)
    )

    panoptic = read_json(args.panoptic)

    annotations = {
        ann["image_id"]: ann
        for ann in panoptic["annotations"]
    }

    image_files = {
        image["id"]: image["file_name"]
        for image in panoptic["images"]
    }

    subset = read_json(args.subset)

    ids = args.ids or subset[args.split][
        args.offset:args.offset + args.n
    ]

    os.makedirs(args.out, exist_ok=True)

    systems = [("CLIP Crop", args.ours)]
    systems += list(zip(args.titles, args.others))

    for image_id in ids:
        annotation = annotations[image_id]

        image = load_image(
            os.path.join(args.images, image_files[image_id])
        )

        gt_map = load_gt_panoptic_png(
            os.path.join(
                args.panoptic_pngs,
                annotation["file_name"]
            )
        )

        segments = annotation["segments_info"]

        gt_categories = {
            segment["category_id"]
            for segment in segments
        }

        # Original image and ground truth panels
        input_panel = np.ascontiguousarray(image[:, :, ::-1])

        gt_panel = panel_from_gt(
            image, gt_map, segments, cat_by_id
        )

        panels = [
            with_title(input_panel, f"Input {image_id}", args.width),
            with_title(gt_panel, "Ground Truth", args.width)
        ]

        print(f"\nImage {image_id}")

        # Add predictions from each approach
        for title, folder in systems:
            path = os.path.join(folder, f"{image_id}.json")

            if not os.path.exists(path):
                print(f"  {title}: prediction missing")
                continue

            masks = read_json(path)["masks"]

            predicted_categories = {
                mask["label_id"] for mask in masks
            }

            _, _, f1 = prf(predicted_categories, gt_categories)

            panel = panel_from_masks(image, masks, cat_by_id)

            panels.append(
                with_title(
                    panel,
                    f"{title} F1 {f1:.2f}",
                    args.width
                )
            )

            print(f"  {title}: F1 = {f1:.3f}")

        # Make sure every panel has the same height
        max_height = max(panel.shape[0] for panel in panels)

        padded_panels = []

        for panel in panels:
            padding = np.zeros(
                (max_height - panel.shape[0], panel.shape[1], 3),
                dtype=np.uint8
            )

            padded_panels.append(np.vstack([panel, padding]))

        comparison = np.hstack(padded_panels)

        output_path = os.path.join(args.out, f"{image_id}.png")

        if not cv2.imwrite(output_path, comparison):
            raise IOError(f"Could not save {output_path}")

    print(f"\nComparison images saved to {args.out}")


if __name__ == "__main__":
    main()