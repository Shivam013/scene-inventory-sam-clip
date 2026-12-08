"""
Step 1. Pick the images we evaluate on and write the class list.

Writes:
  data/subset.json      {"dev": [...100 ids...], "test": [...500 ids...]}
  data/categories.json  the 133 COCO panoptic classes with a CLIP-friendly name

The split is fixed by a seed so every run uses the same images.
Thresholds get tuned on "dev" only; numbers in the report come from "test".

Usage:
  python src/make_subset.py --panoptic data/coco/annotations/panoptic_val2017.json
"""

import argparse
import random

from common import clean_name, read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panoptic", required=True, help="panoptic_val2017.json")
    p.add_argument("--n_dev", type=int, default=100)
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--seed", type=int, default=2271)
    p.add_argument("--out_subset", default="data/subset.json")
    p.add_argument("--out_categories", default="data/categories.json")
    args = p.parse_args()

    pan = read_json(args.panoptic)

    # --- image split ---
    ids = sorted(img["id"] for img in pan["images"])
    random.Random(args.seed).shuffle(ids)
    dev = sorted(ids[:args.n_dev])
    test = sorted(ids[args.n_dev:args.n_dev + args.n_test])
    write_json({"dev": dev, "test": test}, args.out_subset)
    print("dev:", len(dev), "test:", len(test), "->", args.out_subset)

    # --- class list ---
    categories = []
    for c in pan["categories"]:
        categories.append({
            "id": c["id"],
            "name": c["name"],
            "isthing": int(c["isthing"]),
            "prompt_name": clean_name(c["name"]),
        })
    categories.sort(key=lambda c: c["id"])
    write_json(categories, args.out_categories)
    n_things = sum(c["isthing"] for c in categories)
    print("classes:", len(categories), "things:", n_things,
          "stuff:", len(categories) - n_things, "->", args.out_categories)


if __name__ == "__main__":
    main()
