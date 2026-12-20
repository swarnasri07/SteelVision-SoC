"""Deterministic synthetic sheet generator and camera preprocessing."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sheets.npz"
TILE, ROWS, COLS = 16, 2, 4
SHAPE = (ROWS * TILE, COLS * TILE)
TYPES = ("normal", "scratch", "pitting", "scale")
YY, XX = np.mgrid[:TILE, :TILE]


def sheet(rng):
    h, w = SHAPE
    texture = rng.normal(0, rng.uniform(2, 9), (h, w))
    texture += rng.normal(0, 5, (h, 1))
    texture += np.linspace(*rng.uniform(-14, 14, 2), w)
    texture += rng.uniform(105, 155)
    labels = np.zeros((ROWS, COLS), dtype=np.uint8)
    if rng.random() < 0.74:
        count = rng.integers(1, 5)
        for index in rng.choice(ROWS * COLS, count, replace=False):
            row, col = divmod(index, COLS)
            kind = rng.integers(1, len(TYPES))
            labels[row, col] = kind
            tile = texture[row*TILE:(row+1)*TILE, col*TILE:(col+1)*TILE]
            strength = rng.uniform(34, 102) * rng.choice([-1, 1])
            x, y = rng.uniform(4, 12, 2)
            if kind == 1:
                angle = rng.uniform(0, np.pi)
                distance = (XX-x)*np.cos(angle) + (YY-y)*np.sin(angle)
                tile += strength * np.exp(-distance**2 / rng.uniform(0.45, 1.6))
            elif kind == 2:
                for px, py in rng.uniform(1, 15, (rng.integers(3, 8), 2)):
                    tile += strength * np.exp(-((XX-px)**2 + (YY-py)**2) / rng.uniform(1, 4))
            else:
                blob = np.exp(-((XX-x)**2/rng.uniform(5, 20) + (YY-y)**2/rng.uniform(4, 13)))
                tile += blob * (strength + rng.normal(0, 20, tile.shape))
    return np.rint(texture).clip(0, 255).astype(np.uint8), labels


def prepare(config):
    arrays = {}
    for offset, split in enumerate(("train", "val", "test")):
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], offset]))
        images, labels = zip(*(sheet(rng) for _ in range(config[f"{split}_sheets"])))
        arrays[f"{split}_images"] = np.stack(images)
        arrays[f"{split}_labels"] = np.stack(labels)
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **arrays)
    return arrays


def tiles(images):
    """Preserve sheet and row-major tile order."""
    return (images.reshape(-1, ROWS, TILE, COLS, TILE)
            .transpose(0, 1, 3, 2, 4).reshape(-1, TILE, TILE))


def camera(image):
    return np.asarray(ImageOps.fit(ImageOps.exif_transpose(image).convert("L"),
                                   SHAPE[::-1], Image.Resampling.BICUBIC))


def overlay(sheet_image, decisions):
    image = Image.fromarray(sheet_image).resize((768, 384), Image.Resampling.NEAREST).convert("RGB")
    draw = ImageDraw.Draw(image)
    colors = {"ACCEPT": "#40d9a3", "REVIEW": "#f5bc63", "REJECT": "#ff707e", "FAULT": "#bd9bff"}
    for i, decision in enumerate(decisions):
        r, c = divmod(i, COLS)
        x, y = c * 192, r * 192
        color = colors[decision]
        draw.rectangle((x+1, y+1, x+191, y+191), outline=color, width=3)
        draw.rectangle((x+7, y+7, x+42, y+24), fill="#111b23")
        draw.text((x+11, y+9), f"T{i+1:02}", fill=color)
    return image


if __name__ == "__main__":
    import json
    config = json.loads((ROOT / "configs/demo.json").read_text())
    print({name: value.shape for name, value in prepare(config).items()})
