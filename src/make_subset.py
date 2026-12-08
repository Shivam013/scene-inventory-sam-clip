import argparse
import random

from common import clean_name, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panoptic", required=True, help="panoptic_val2017.json")
    parser.add_argument("--n_dev", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2271)
    parser.add_argument("--out_subset", default="data/subset.json")
    parser.add_argument("--out_categories", default="data/categories.json")
    args = parser.parse_args()

    pan = read_json(args.panoptic)

    ids = sorted(img["id"] for img in pan["images"])
    random.Random(args.seed).shuffle(ids)
    dev = sorted(ids[:args.n_dev])
    test = sorted(ids[args.n_dev:args.n_dev + args.n_test])
    write_json({"dev": dev, "test": test}, args.out_subset)
    print("dev:", len(dev), "test:", len(test), "->", args.out_subset)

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
