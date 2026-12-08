# Scene Inventory with SAM and CLIP

CSCI-GA 2271: Computer Vision — Fall 2026

## Team

- Shivam Amin
- Bhavesh Gupta

## Overview

This project explores scene understanding by combining Segment Anything
(SAM) for object segmentation with CLIP for zero-shot classification.
The goal is to identify, locate, and count objects within an image
using pretrained vision models.

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

We use the COCO 2017 validation dataset for evaluation.

- 100 images for development
- 500 images for testing
- 133 categories (80 thing classes and 53 stuff classes)

We randomly select the images using a fixed seed of 2271
to keep the experiments reproducible.

The dataset can be downloaded and prepared using
`notebooks/run_pipeline.ipynb`.

### Dataset Files

- `data/subset.json`: Image IDs for the dev and test sets.
- `data/categories.json`: COCO categories and their CLIP prompt names.
- `src/make_subset.py`: Generates the dataset splits and category list.