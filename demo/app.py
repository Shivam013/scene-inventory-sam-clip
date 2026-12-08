
import argparse
import time

import gradio as gr
import torch

from pipeline import load_models, process_image
from common import color_for
from html import escape

def make_inventory_table(rows, masks):
    colors = {
        mask["label_name"]: color_for(mask["label_id"])
        for mask in masks
    }

    table = """
    <table style="width:100%; text-align:left;">
        <tr>
            <th>Color</th>
            <th>Category</th>
            <th>Count / Presence</th>
            <th>Type</th>
        </tr>
    """

    for name, count, category_type in rows:
        r, g, b = colors[name]

        table += f"""
        <tr>
            <td>
                <div style="
                    background-color:rgb({r},{g},{b});
                    width:24px;
                    height:24px;
                    border-radius:4px;
                    border:1px solid gray;">
                </div>
            </td>
            <td>{escape(name)}</td>
            <td>{escape(str(count))}</td>
            <td>{escape(category_type)}</td>
        </tr>
        """

    table += "</table>"

    return table

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--categories",
        default="data/categories.json"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/sam_vit_b_01ec64.pth"
    )

    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--points_per_side", type=int, default=32)
    parser.add_argument("--share", action="store_true")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = load_models(
        args.checkpoint,
        args.model_type,
        args.categories,
        device,
        args.points_per_side
    )

    print(f"Models ready on {device}")

    def run(image, variant, score_thresh, use_merge):
        if image is None:
            return None, "", "Please upload an image."

        start = time.perf_counter()

        overlay, masks, inventory = process_image(
            models,
            image,
            variant,
            score_thresh,
            use_merge
        )

        elapsed = time.perf_counter() - start

        rows = []

        for name, count in sorted(inventory["things"].items()):
            rows.append([name, count, "Thing"])

        for name in inventory["stuff"]:
            rows.append([name, "Present", "Stuff"])

        status = (
            f"**Inference time:** {elapsed:.2f} seconds\n\n"
            f"**Retained masks:** {len(masks)}"
        )

        return overlay, make_inventory_table(rows, masks), status

    with gr.Blocks(title="Scene Inventory") as app:

        gr.Markdown(
            "# Scene Inventory with SAM and CLIP\n"
            "Upload an image to identify objects and background regions."
        )

        with gr.Row():
            input_image = gr.Image(
                type="numpy",
                image_mode="RGB",
                sources=["upload"],
                label="Input Image"
            )

            output_image = gr.Image(
                type="numpy",
                label="Segmentation Output"
            )

        with gr.Row():
            variant = gr.Radio(
                ["crop", "masked"],
                value="crop",
                label="Classification Method"
            )

            threshold = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.3,
                step=0.05,
                label="Confidence Threshold"
            )

            use_merge = gr.Checkbox(
                value=True,
                label="Containment Filtering"
            )

        button = gr.Button("Generate Scene Inventory")

        gr.Markdown("### Scene Inventory")
        inventory_table = gr.HTML()

        status = gr.Markdown()

        button.click(
            fn=run,
            inputs=[
                input_image,
                variant,
                threshold,
                use_merge
            ],
            outputs=[
                output_image,
                inventory_table,
                status
            ]
        )

    app.launch(share=args.share)


if __name__ == "__main__":
    main()