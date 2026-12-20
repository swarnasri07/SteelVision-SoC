"""Evaluate the frozen synthetic model on a public SteelBlastQC test subset."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import ssl
from urllib.request import Request, urlopen

import certifi
import numpy as np
from PIL import Image

from ml.data import ROOT, camera, tiles
from ml.fixed import infer, load_model, quantize_pixels
from ml.train import metrics
from simulation.line import PRIORITY, score_limits
from simulation.rtl_runner import Simulator

DOI = "10.34894/EKZNN0"
SITE = "https://dataverse.nl"
CACHE = ROOT / "data" / "steelblastqc"
OUTPUT = ROOT / "results" / "real-audit.json"
TLS = ssl.create_default_context()
TLS.load_verify_locations(cafile=certifi.where())


def fetch(url):
    request = Request(url, headers={"User-Agent": "SteelVision-SoC engineering demo"})
    with urlopen(request, timeout=45, context=TLS) as response:
        return response.read()


def get_frame(row):
    image_path = CACHE / f"{row['file_id']}.png"
    if image_path.exists():
        image_bytes = image_path.read_bytes()
    else:
        image_bytes = fetch(f"{SITE}/api/access/datafile/{row['file_id']}")
    if hashlib.sha1(image_bytes).hexdigest() != row["sha1"]:
        raise ValueError(f"Dataverse checksum mismatch for {row['file_id']}")
    if not image_path.exists():
        image_path.write_bytes(image_bytes)
    with Image.open(BytesIO(image_bytes)) as image:
        return camera(image)


def prepare(per_class, seed=2026):
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / f"test-{per_class}-{seed}.json"
    if manifest.exists():
        selected = json.loads(manifest.read_text())
    else:
        doc = json.loads(fetch(f"{SITE}/api/datasets/:persistentId/?persistentId=doi:{DOI}"))
        version = doc["data"]["latestVersion"]
        if version["license"]["name"] != "CC-BY-4.0" or version["versionNumber"] != 1:
            raise ValueError("Expected SteelBlastQC V1 under CC BY 4.0.")
        rng = np.random.default_rng(seed)
        selected = []
        for label in ("good", "not-good"):
            candidates = sorted((f["dataFile"] for f in version["files"]
                                 if f.get("directoryLabel") == f"SteelBlastQC/test/{label}"
                                 and not f["restricted"]), key=lambda f: f["id"])
            for index in sorted(rng.choice(len(candidates), per_class, replace=False)):
                file = candidates[index]
                selected.append({"file_id": file["id"], "file": file["filename"], "label": label,
                                 "sha1": file["checksum"]["value"]})
        manifest.write_text(json.dumps(selected, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=6) as workers:
        images = np.stack(list(workers.map(get_frame, selected)))
    return selected, images


def audit(per_class):
    rows, images = prepare(per_class)
    pixels = quantize_pixels(tiles(images))
    model = load_model()
    accept, reject = 0.35, 0.65
    limits = score_limits(model["score_scale"], accept, reject)
    actual = Simulator().batch(pixels, limits, model=model)
    expected = infer(pixels, model)
    np.testing.assert_array_equal(actual.scores, expected)
    labels = np.array([row["label"] == "not-good" for row in rows])
    scores = actual.scores.reshape(len(rows), -1).max(axis=1)
    groups = np.array(actual.decisions).reshape(len(rows), -1)
    for row, score, group in zip(rows, scores, groups):
        row.update(integer_score=int(score), decision=max(group.tolist(), key=PRIORITY.index))
    report = {
        "dataset": "SteelBlastQC V1 (DataverseNL)",
        "doi": f"https://doi.org/{DOI}", "license": "CC BY 4.0", "seed": 2026,
        "evaluation": "External zero-shot diagnostic, max of eight RTL tile logits per labeled image",
        "original_images": len(rows), "rtl_tiles": len(pixels),
        "rtl_reference_mismatches": int(np.count_nonzero(actual.scores != expected)),
        "binary_at_zero": metrics(labels, scores >= 0),
        "accept_reject_cutoffs": [accept, reject],
        "sort_counts_by_ground_truth": {
            label: dict(Counter(row["decision"] for row in rows if row["label"] == label))
            for label in ("good", "not-good")
        },
        "images": rows,
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=32)
    args = parser.parse_args()
    report = audit(args.per_class)
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, indent=2))
