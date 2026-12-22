# Scene Inventory with SAM and CLIP

CSCI-GA 2271 Computer Vision, Fall 2026. Shivam Amin and Bhavesh Gupta.

Given one image, list what is in it: a count for each object class (person: 2, car: 1) and the background classes that are present (sky, road). We do this with no training: SAM proposes masks, CLIP names each mask with a COCO category, and a few filters remove junk and duplicates. We compare against Mask2Former (trained on COCO) and Grounded-SAM (Grounding DINO + SAM).

Everything was run on Google Colab. `notebooks/run_pipeline.ipynb` downloads the data and checkpoints and runs every command below in order.

## Interactive demo (quick start)

To try the interactive scene inventory system, use the separate demo notebook. You do not need to run the full experiment notebook, download any evaluation datasets, or train any models.

1. Download [`demo/run_demo.ipynb`](demo/run_demo.ipynb) from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the downloaded notebook. Select a T4 GPU under **Runtime > Change runtime type**.
3. Select **Runtime > Run all**. The notebook clones the repository, installs dependencies, downloads the pretrained model weights, and launches the Gradio app.
4. Open the Gradio URL printed in the output of the last cell (the link ends in `gradio.live`). Keep the notebook running while using the demo.
5. Download the [sample test image](demo/test_image.jpg) from the `demo/` directory and upload it to the Gradio interface. **You can also upload your own image**.
6. Select `crop` or `masked`, adjust the confidence threshold, and toggle containment filtering. Click **Generate Scene Inventory** to see the segmentation overlay and inventory table. We recommend starting with `crop`, a confidence threshold of 0.3, and containment filtering enabled.

The first run may take a few minutes to download the pretrained weights. The Gradio link is temporary and stops working when the Colab runtime shuts down.

## Setup

```bash
pip install -r requirements.txt
```

A GPU is recommended for SAM, CLIP and the baselines. Post-processing and evaluation run on CPU.

## Data

COCO 2017 val, 133 panoptic categories (80 things, 53 stuff). We pick 100 dev images and 500 test images with seed 2271. Dev is for picking thresholds and ablations, test is only used for the final numbers.

```bash
python src/make_subset.py --panoptic data/coco/annotations/panoptic_val2017.json --seed 2271 --n_dev 100 --n_test 500
```

This writes `data/subset.json` (image ids) and `data/categories.json` (categories plus the cleaned-up name used in the CLIP prompt, e.g. `wall-other-merged` becomes `wall`).

ADE20K (150 classes, 50 dev / 200 test, same seed) is used once to check that the pipeline works with a different vocabulary:

```bash
python src/prep_ade.py --n_dev 50 --n_test 200 --seed 2271
```

ADE20K has no thing/stuff flag, so `prep_ade.py` has a hand-made list of stuff classes. Datasets and checkpoints are not in the repo.

## Pipeline

1. `run_sam.py`: SAM ViT-B automatic mask generator, 32x32 point grid, pred IoU 0.86, stability 0.92, box NMS 0.7, min region 100 px. Masks are saved as COCO RLE.
2. `label_masks.py`: CLIP ViT-B/32 scores each mask against the 133 categories. Text embeddings average 7 prompt templates. Two ways to show CLIP a mask: `crop` (the bounding box plus 10% padding) and `masked` (same crop with everything outside the mask painted grey).
3. `postprocess.py`: drop masks with CLIP score below 0.3 or area below 0.1% of the image, mask NMS at IoU 0.8, then drop a mask that is at least 85% inside a bigger mask with the same label (a head inside a person).
4. The surviving masks become the inventory: counts for things, presence for stuff.

```bash
python src/run_sam.py --split dev
python src/label_masks.py --split dev --variant crop
python src/label_masks.py --split dev --variant masked
python src/postprocess.py --split dev --variant crop
python src/postprocess.py --split dev --variant masked
```

Outputs go to `outputs/sam_b/masks`, `outputs/sam_b/labels_<variant>` and `outputs/sam_b/final_<variant>_t0.30`. Scripts skip images that already have an output file, so a stopped run can be restarted.

## Evaluation

```bash
python src/evaluate.py --final outputs/sam_b/final_crop_t0.30 --split dev --pq
```

Per image we compare the set of predicted categories with the ground-truth set and report precision, recall and F1, overall and split into things and stuff. Count MAE is the mean absolute error in the count of each thing class that is really in the image. Mask AP is COCO instance segmentation AP (things only, pycocotools). PQ is panoptic quality, computed from the predicted masks painted into one label map (highest score wins). Results are written to `results/<run>__<config>_<split>.json`, and `python src/summarize.py` collects them into `results/SUMMARY.md`.

`python tests/smoke_test.py` runs post-processing and evaluation on a small synthetic COCO set and checks the metrics come out as expected. It runs on CPU in a few seconds.

## Baselines

```bash
python src/baseline_mask2former.py --split dev      # facebook/mask2former-swin-tiny-coco-panoptic
python src/baseline_grounded_sam.py --split dev     # IDEA-Research/grounding-dino-tiny + SAM ViT-B
python src/evaluate.py --final outputs/mask2former/final --split dev --pq
python src/evaluate.py --final outputs/grounded_sam/final --split dev --pq
```

Grounding DINO is prompted with the category names 20 at a time, boxes are NMS'd per class, and SAM turns each box into a mask. Both baselines write the same output format as our pipeline, so one evaluation script scores everything.

## Other experiments

Threshold sweep: crop and masked at score thresholds 0.2, 0.3, 0.4, 0.5, 0.7 on dev (in the notebook). Crop peaks at 0.3, which we use for both variants on test.

Ablations on dev (`--no_merge`, `--no_nms`, both, and `--pad_frac 0.3 --tag _pad30` for wider crops):

```bash
python src/postprocess.py --split dev --variant crop --no_merge --name crop_no_containment
python src/postprocess.py --split dev --variant crop --no_nms --name crop_no_nms
python src/postprocess.py --split dev --variant crop --no_nms --no_merge --name crop_no_nms_no_containment
python src/label_masks.py --split dev --variant crop --pad_frac 0.3 --tag _pad30
python src/postprocess.py --split dev --variant crop --tag _pad30 --name crop_pad30
```

MobileSAM (ViT-T) in place of SAM ViT-B, same CLIP and filters:

```bash
python src/run_sam.py --split dev --run mobile_sam --model_type vit_t --checkpoint checkpoints/mobile_sam.pt
python src/label_masks.py --split dev --run mobile_sam --variant crop
python src/postprocess.py --split dev --run mobile_sam --variant crop
python src/evaluate.py --final outputs/mobile_sam/final_crop_t0.30 --split dev --pq
```

ADE20K, test split, crop variant, COCO thresholds unchanged:

```bash
python src/run_sam.py --images data/ade/ADEChallengeData2016/images/validation --panoptic data/ade/images.json --subset data/ade/subset.json --split test --run sam_b_ade
python src/label_masks.py --images data/ade/ADEChallengeData2016/images/validation --subset data/ade/subset.json --categories data/ade/categories.json --split test --run sam_b_ade --variant crop
python src/postprocess.py --subset data/ade/subset.json --categories data/ade/categories.json --split test --run sam_b_ade --variant crop --score_thresh 0.3
python src/evaluate_ade.py --final outputs/sam_b_ade/final_crop_t0.30 --split test
```

ADE20K has semantic labels only, so `evaluate_ade.py` reports presence P/R/F1, pixel accuracy and mIoU, not AP or PQ.

## Results

COCO dev, 100 images:

| Approach | Inventory F1 | Things F1 | Stuff F1 | Count MAE | Mask AP | PQ |
|---|---:|---:|---:|---:|---:|---:|
| SAM + CLIP crop | 0.410 | 0.504 | 0.261 | 2.226 | 0.152 | 0.129 |
| SAM + CLIP masked | 0.286 | 0.362 | 0.166 | 1.953 | 0.159 | 0.135 |
| Grounded-SAM | 0.500 | 0.756 | 0.325 | 1.308 | 0.388 | 0.292 |
| Mask2Former | 0.765 | 0.837 | 0.698 | 0.960 | 0.400 | 0.457 |

COCO test, 500 images:

| Approach | Inventory F1 | Things F1 | Stuff F1 | Count MAE | Mask AP | PQ |
|---|---:|---:|---:|---:|---:|---:|
| SAM + CLIP crop | 0.400 | 0.491 | 0.265 | 2.05 | 0.111 | 0.121 |
| SAM + CLIP masked | 0.291 | 0.347 | 0.200 | 1.70 | 0.116 | 0.131 |
| Grounded-SAM | 0.511 | 0.789 | 0.337 | 1.02 | 0.341 | 0.303 |
| Mask2Former | 0.785 | 0.844 | 0.718 | 0.81 | 0.306 | 0.463 |

Crop beats masked by 10.9 F1 points: CLIP needs the context around the object. Mask2Former wins on F1 and PQ, Grounded-SAM has the best mask AP on test.

Ablations, COCO dev:

| Configuration | Things F1 | Stuff F1 | Count MAE | PQ |
|---|---:|---:|---:|---:|
| Default | 0.504 | 0.261 | 2.226 | 0.129 |
| No containment | 0.504 | 0.261 | 2.844 | 0.119 |
| No NMS | 0.503 | 0.261 | 2.221 | 0.130 |
| Neither | 0.503 | 0.261 | 2.886 | 0.118 |
| 30% crop padding | 0.516 | 0.274 | 2.629 | 0.114 |
| MobileSAM | 0.484 | 0.304 | 2.300 | 0.129 |

Containment merge cuts count MAE by about 22% and changes nothing else. NMS barely matters. More padding helps recognition a little but hurts counting and PQ.

ADE20K:

| Split | Images | Precision | Recall | F1 | Pixel acc. | mIoU |
|---|---:|---:|---:|---:|---:|---:|
| Dev | 50 | 0.3223 | 0.2514 | 0.2703 | 0.1054 | 0.0721 |
| Test | 200 | 0.3722 | 0.2670 | 0.2924 | 0.1593 | 0.0942 |

Mask generation speed, 20 dev images on a Tesla T4, model loading excluded:

| Model | Mean s/image | Median s/image | Masks/image |
|---|---:|---:|---:|
| SAM ViT-B | 6.6083 | 6.5684 | 76.2 |
| MobileSAM | 6.9173 | 6.8199 | 84.2 |

MobileSAM is not faster here. It only swaps the image encoder, and with a 32x32 grid most of the time is most likely spent running the same mask decoder on 1024 prompts.

## Figures and demo

`python src/render_compare.py --split dev --n 16` writes side-by-side panels (input, ground truth, crop, masked, Grounded-SAM, Mask2Former) to `outputs/compare/`. The threshold sweep, ablation and speed plots are made in the notebook.

The easiest way to launch the interactive demo is the [quick-start notebook](demo/run_demo.ipynb) described above. If you already have the dependencies, category list and SAM checkpoint installed, you can also launch the app from the repository root:

```bash
PYTHONPATH=src python demo/app.py --checkpoint checkpoints/sam_vit_b_01ec64.pth --share
```

## Layout

```
data/        subset.json, categories.json (generated)
demo/        run_demo.ipynb (interactive demo notebook)
             app.py (Gradio), pipeline.py (one-image version of the pipeline)
             test_image.jpg (sample image for the demo)
notebooks/   run_pipeline.ipynb (full Colab run)
src/         the scripts listed above, common.py has the shared helpers
tests/       smoke_test.py
outputs/     masks, labels and final predictions per run (not committed)
results/     metrics json per run and SUMMARY.md (not committed)
```
