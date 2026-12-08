
import glob
import os

from common import read_json, results_label


def fmt(value, decimals=3):
    if value is None:
        return "-"

    return f"{value:.{decimals}f}"


def main():
    coco_rows = []
    ade_rows = []

    for path in sorted(glob.glob("results/*.json")):
        result = read_json(path)

        name = result.get("label") or results_label(
            result.get("final", path)
        )

        if "summary" in result:
            summary = result["summary"]

            ade_rows.append([
                name,
                result["split"],
                result["images_scored"],
                fmt(summary.get("all_f1")),
                fmt(summary.get("things_f1")),
                fmt(summary.get("stuff_f1")),
                fmt(summary.get("pixel_accuracy")),
                fmt(summary.get("mIoU"))
            ])

            continue

        inventory = result.get("inventory", {})
        ap = result.get("mask_ap") or {}
        pq = result.get("pq") or {}

        coco_rows.append([
            name,
            result["split"],
            result["images_scored"],
            fmt(inventory.get("all_f1")),
            fmt(inventory.get("things_f1")),
            fmt(inventory.get("stuff_f1")),
            fmt(inventory.get("things_count_mae"), 2),
            fmt(ap.get("AP")),
            fmt(ap.get("AP_small")),
            fmt(ap.get("AP_large")),
            fmt((pq.get("all") or {}).get("PQ")),
            fmt((pq.get("things") or {}).get("PQ")),
            fmt((pq.get("stuff") or {}).get("PQ"))
        ])

    lines = []

    if coco_rows:
        lines.append("## COCO val2017\n")

        lines.append(
            "| Run | Split | Images | F1 All | F1 Things | "
            "F1 Stuff | Count MAE | Mask AP | AP Small | "
            "AP Large | PQ | PQ Things | PQ Stuff |"
        )

        lines.append("|" + "---|" * 13)

        coco_rows.sort(
            key=lambda row: (
                row[1],
                -float(row[3]) if row[3] != "-" else 0
            )
        )

        for row in coco_rows:
            lines.append(
                "| " + " | ".join(str(v) for v in row) + " |"
            )

    if ade_rows:
        lines.append("\n## ADE20K\n")

        lines.append(
            "| Run | Split | Images | F1 All | F1 Things | "
            "F1 Stuff | Pixel Accuracy | mIoU |"
        )

        lines.append("|" + "---|" * 8)

        for row in ade_rows:
            lines.append(
                "| " + " | ".join(str(v) for v in row) + " |"
            )

    if lines:
        text = "\n".join(lines)
    else:
        text = "No evaluation results found."

    print(text)

    os.makedirs("results", exist_ok=True)

    output_path = "results/SUMMARY.md"

    with open(output_path, "w") as f:
        f.write(text + "\n")

    print(f"\nSummary saved to {output_path}")


if __name__ == "__main__":
    main()