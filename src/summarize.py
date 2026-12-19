import glob
import os

from common import read_json, results_label


def fmt(value, decimals=3):
    if value is None:
        return "-"
    return f"{value:.{decimals}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return lines


def main():
    coco_rows = []
    ade_rows = []

    for path in sorted(glob.glob("results/*.json")):
        result = read_json(path)
        name = result.get("label") or results_label(result.get("final", path))

        # ADE results have a "summary" key, COCO results have "inventory"
        if "summary" in result:
            s = result["summary"]
            ade_rows.append([
                name, result["split"], result["images_scored"],
                fmt(s.get("all_f1")), fmt(s.get("things_f1")), fmt(s.get("stuff_f1")),
                fmt(s.get("pixel_accuracy")), fmt(s.get("mIoU")),
            ])
            continue

        inv = result.get("inventory", {})
        ap = result.get("mask_ap") or {}
        pq = result.get("pq") or {}
        coco_rows.append([
            name, result["split"], result["images_scored"],
            fmt(inv.get("all_f1")), fmt(inv.get("things_f1")), fmt(inv.get("stuff_f1")),
            fmt(inv.get("things_count_mae"), 2),
            fmt(ap.get("AP")), fmt(ap.get("AP_small")), fmt(ap.get("AP_large")),
            fmt((pq.get("all") or {}).get("PQ")),
            fmt((pq.get("things") or {}).get("PQ")),
            fmt((pq.get("stuff") or {}).get("PQ")),
        ])

    lines = []
    if coco_rows:
        # group by split, best F1 first
        coco_rows.sort(key=lambda row: (row[1], -float(row[3]) if row[3] != "-" else 0))
        lines.append("## COCO val2017\n")
        lines += table(["Run", "Split", "Images", "F1 All", "F1 Things", "F1 Stuff", "Count MAE",
                        "Mask AP", "AP Small", "AP Large", "PQ", "PQ Things", "PQ Stuff"], coco_rows)
    if ade_rows:
        lines.append("\n## ADE20K\n")
        lines += table(["Run", "Split", "Images", "F1 All", "F1 Things", "F1 Stuff", "Pixel Accuracy", "mIoU"], ade_rows)

    text = "\n".join(lines) if lines else "No evaluation results found."
    print(text)

    os.makedirs("results", exist_ok=True)
    with open("results/SUMMARY.md", "w") as f:
        f.write(text + "\n")
    print("\nSummary saved to results/SUMMARY.md")


if __name__ == "__main__":
    main()
