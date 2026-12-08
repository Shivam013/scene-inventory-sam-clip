
import argparse
import time

import gradio as gr
import torch

from pipeline import load_models, process_image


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
            return None, [], "Please upload an image."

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

        return overlay, rows, status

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

        inventory_table = gr.Dataframe(
            headers=["Category", "Count / Presence", "Type"],
            datatype=["str", "str", "str"],
            interactive=False,
            label="Scene Inventory"
        )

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