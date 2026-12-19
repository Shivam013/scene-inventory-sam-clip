import argparse
import csv
import os
import random
import re

from PIL import Image

from common import write_json

# ADE20K does not mark stuff classes, so we pick them by hand
ADE_STUFF = {
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "grass", "sidewalk", "earth",
    "mountain", "plant", "water", "sea", "field", "rock", "sand", "river", "hill", "dirt track",
    "land", "lake", "waterfall", "path", "runway", "stage", "snow",
}


# "wall, walls" or "person;individual" -> "wall", "person"
def first_name(raw):
    return re.split(r"[;,]", raw)[0].strip().replace("_", " ")


def read_class_list(root):
    txt = os.path.join(root, "objectInfo150.txt")
    csv_path = os.path.join(root, "objectInfo150.csv")
    rows = []

    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                rows.append((int(row["Idx"]), row["Name"], 1 - int(row.get("Stuff", 0))))
        return rows

    if not os.path.exists(txt):
        raise SystemExit("neither objectInfo150.txt nor .csv found in " + root)

    with open(txt) as f:
        header = f.readline().strip().split("\t")
        name_col = header.index("Name")
        idx_col = header.index("Idx")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= name_col or not parts[idx_col].strip():
                continue
            raw = parts[name_col].strip()
            isthing = 0 if first_name(raw) in ADE_STUFF else 1
            rows.append((int(parts[idx_col]), raw, isthing))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/ade/ADEChallengeData2016")
    parser.add_argument("--n_dev", type=int, default=50)
    parser.add_argument("--n_test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2271)
    args = parser.parse_args()

    categories = []
    for idx, raw, isthing in read_class_list(args.root):
        categories.append({"id": idx, "name": raw, "isthing": isthing, "prompt_name": first_name(raw)})
    categories.sort(key=lambda c: c["id"])
    if len(categories) != 150:
        print("warning: expected 150 classes, got", len(categories))
    write_json(categories, "data/ade/categories.json")
    n_things = sum(c["isthing"] for c in categories)
    print("classes:", len(categories), "things:", n_things, "stuff:", len(categories) - n_things)

    img_dir = os.path.join(args.root, "images", "validation")
    images = []
    for name in sorted(os.listdir(img_dir)):
        if not name.endswith(".jpg"):
            continue
        with Image.open(os.path.join(img_dir, name)) as im:
            w, h = im.size
        image_id = int(name.split("_")[-1].split(".")[0])
        images.append({"id": image_id, "file_name": name, "height": h, "width": w})
    write_json({"images": images}, "data/ade/images.json")
    print("validation images:", len(images))

    ids = [im["id"] for im in images]
    random.Random(args.seed).shuffle(ids)
    dev = sorted(ids[:args.n_dev])
    test = sorted(ids[args.n_dev:args.n_dev + args.n_test])
    write_json({"dev": dev, "test": test}, "data/ade/subset.json")
    print("dev:", len(dev), "test:", len(test))


if __name__ == "__main__":
    main()
