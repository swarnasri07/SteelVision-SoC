"""Independent vectorized integer inference. Hardware uses a serial MAC."""
import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ml.data import ROOT, TILE

CHANNELS = 4
POSITIONS = (TILE - 2) ** 2
MACS = CHANNELS * (POSITIONS * 9 + 1)
MODEL = ROOT / "models" / "int8.json"
REAL_MODEL = ROOT / "models" / "steelblastqc" / "int8.json"


def quantize_pixels(images):
    return (np.asarray(images, dtype=np.int16) - 128).astype(np.int8)


def accumulators(signed_tiles, weights, biases):
    windows = sliding_window_view(np.asarray(signed_tiles, dtype=np.int32), (3, 3), axis=(-2, -1))
    return np.einsum("nyxij,cij->ncyx", windows, np.array(weights, dtype=np.int32)) + np.array(
        biases, dtype=np.int32)[None, :, None, None]


def requantize(acc, shift):
    # Widen before rounding near INT32_MAX. ReLU before rounding removes negative ties.
    positive = np.maximum(np.asarray(acc, dtype=np.int64), 0)
    rounded = (positive + (1 << (shift - 1))) >> shift if shift else positive
    return np.minimum(rounded, 127).astype(np.uint8)


def infer(signed_tiles, model, *, activations=False):
    raw = accumulators(signed_tiles, model["conv_w"], model["conv_b"])
    features = requantize(raw, model["shift"])
    pooled = (features.sum(axis=(-2, -1), dtype=np.int32) + POSITIONS // 2) // POSITIONS
    scores = pooled @ np.array(model["dense_w"], dtype=np.int32) + model["dense_b"]
    return (scores, features, pooled) if activations else scores


def defect_probability(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def load_model(path=MODEL):
    return json.loads(path.read_text())


def write_rom(model, path):
    entries = np.asarray(model["conv_w"]).flatten().tolist()
    entries += model["conv_b"] + model["dense_w"] + [model["dense_b"], model["shift"]]
    path.write_text("".join(f"{item & 0xffffffff:08x}\n" for item in entries), encoding="ascii")
