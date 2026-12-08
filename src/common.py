"""
file to keep helper funcs
"""

import json
import os
import numpy as np
from PIL import Image

def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img)