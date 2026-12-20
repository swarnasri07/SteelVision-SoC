"""Train the same RTL-compatible CNN on grouped SteelBlastQC image labels."""
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import re

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data import ROOT, TILE, tiles
from ml.fixed import REAL_MODEL, infer, quantize_pixels
from ml.real_audit import CACHE, DOI, SITE, fetch, get_frame
from ml.train import TinyCNN, export, inputs, metrics
from simulation.line import score_limits
from simulation.rtl_runner import Simulator

REAL_METRICS = ROOT / "results" / "real-trained.json"
SEED = 2091


def grouped_manifest():
    """Re-group provider tiles by their original 2048×2048 source photo."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "grouped-manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    doc = json.loads(fetch(f"{SITE}/api/datasets/:persistentId/?persistentId=doi:{DOI}"))
    version = doc["data"]["latestVersion"]
    if version["license"]["name"] != "CC-BY-4.0" or version["versionNumber"] != 1:
        raise ValueError("Expected SteelBlastQC V1 under CC BY 4.0.")
    rows = []
    for item in version["files"]:
        directory = item.get("directoryLabel", "")
        data = item["dataFile"]
        source = re.fullmatch(r"(slice\d+)_\d+\.png", data["filename"], re.IGNORECASE)
        if item["restricted"] or source is None or not directory.endswith(("/good", "/not-good")):
            continue
        rows.append({"file_id": data["id"], "file": data["filename"], "label": directory.rsplit("/", 1)[1],
                     "sha1": data["checksum"]["value"], "group": source[1].lower()})
    groups = {key: list(items) for key, items in
              groupby(sorted(rows, key=lambda row: row["group"]), key=lambda row: row["group"])}
    rng = np.random.default_rng(SEED)
    # Stratify source photos by majority label, preserving the provenance of mixed-label photos.
    output = {key: [] for key in ("train", "val", "test")}
    for majority in ("good", "not-good"):
        matching = [key for key, items in groups.items()
                    if (sum(row["label"] == "not-good" for row in items) > len(items)/2)
                    == (majority == "not-good")]
        rng.shuffle(matching)
        size = len(matching)
        train, val = round(0.60*size), round(0.15*size)
        counts = {"train": train, "val": val, "test": size-train-val}
        offset = 0
        for split, count in counts.items():
            subset = matching[offset:offset+count]
            if len(subset) != count:
                raise ValueError(f"Too few source groups for {majority}/{split}.")
            for key in subset:
                images = groups[key]
                output[split].extend(images[i] for i in sorted(rng.choice(len(images), min(4, len(images)),
                                                                         replace=False)))
            offset += count
    path.write_text(json.dumps(output, indent=2) + "\n")
    return output


def tiles_by_image(frames):
    tile_array = tiles(frames)
    return tile_array.reshape(len(frames), -1, *tile_array.shape[1:])


def image_logits(network, frames):
    return network(frames.flatten(0, 1)).reshape(frames.size(0), -1).amax(dim=1)


def image_inputs(pixels):
    image_count, tile_count, _, _ = pixels.shape
    return inputs(pixels.reshape(-1, TILE, TILE)).reshape(image_count, tile_count, 1, TILE, TILE)


def fit():
    manifest = grouped_manifest()
    groups = {key: {row["group"] for row in value} for key, value in manifest.items()}
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
    pixels, labels = {}, {}
    with ThreadPoolExecutor(max_workers=8) as workers:
        for split, rows in manifest.items():
            frames = np.stack(list(workers.map(get_frame, rows)))
            pixels[split] = tiles_by_image(frames)
            labels[split] = np.array([row["label"] == "not-good" for row in rows])
            print(f"{split:5} {len(rows):3} images across {len(groups[split]):2} source photos", flush=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    network = TinyCNN()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.018)
    training = TensorDataset(image_inputs(pixels["train"]),
                             torch.from_numpy(labels["train"].astype(np.float32)))
    loader = DataLoader(training, batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    vx = image_inputs(pixels["val"])
    vy = torch.from_numpy(labels["val"].astype(np.float32))
    REAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = REAL_MODEL.with_name("tinycnn.pt")
    best_loss = float("inf")
    for epoch in range(1, 81):
        network.train()
        for batch, target in loader:
            optimizer.zero_grad()
            criterion(image_logits(network, batch), target).backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            loss = float(criterion(image_logits(network, vx), vy))
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            torch.save(network.state_dict(), checkpoint)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    network.eval()
    tile_pixels = pixels["test"].reshape(-1, TILE, TILE)
    with torch.no_grad():
        logits = image_logits(network, image_inputs(pixels["test"])).numpy()
    model = export(network, pixels["val"].reshape(-1, TILE, TILE), REAL_MODEL)
    signed = quantize_pixels(tile_pixels)
    expected = infer(signed, model)
    limits = score_limits(model["score_scale"], 0.35, 0.65)
    actual = Simulator().batch(signed, limits, model=model)
    np.testing.assert_array_equal(actual.scores, expected)
    int_scores = actual.scores.reshape(len(labels["test"]), -1).max(axis=1)
    data = {"dataset": "SteelBlastQC V1 / group-separated pilot", "doi": f"https://doi.org/{DOI}",
            "seed": SEED, "best_epoch": best_epoch, "validation_loss": best_loss,
            "split_images": {key: len(rows) for key, rows in manifest.items()},
            "source_photo_groups": {key: len(group) for key, group in groups.items()},
            "fp32": metrics(labels["test"], logits >= 0),
            "int8_rtl": metrics(labels["test"], int_scores >= 0),
            "rtl_tiles": len(tile_pixels), "rtl_reference_mismatches": 0}
    REAL_METRICS.parent.mkdir(exist_ok=True)
    REAL_METRICS.write_text(json.dumps(data, indent=2) + "\n")
    (REAL_METRICS.parent / "real-trained-splits.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(data, indent=2))
    return data


if __name__ == "__main__":
    fit()
