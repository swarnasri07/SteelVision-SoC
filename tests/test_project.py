import csv
from io import BytesIO, StringIO
import json

import numpy as np
from PIL import Image
import pytest
import torch

from app.server import create_app
from ml.data import COLS, DATA, ROOT, SHAPE, TILE, camera, overlay, tiles
from ml.fixed import MODEL, infer, load_model, quantize_pixels
from ml.train import TinyCNN, inputs
from simulation.line import Line, inspect_sheet, score_limits
from simulation.rtl_runner import CYCLES_PER_TILE, tool


@pytest.fixture(scope="module")
def images():
    with np.load(DATA) as dataset:
        yield dataset["test_images"][:3]


def test_sheet_split_and_camera(images):
    with np.load(DATA) as data:
        splits = [{image.tobytes() for image in data[f"{name}_images"]} for name in ("train", "val", "test")]
        assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
        assert data["test_labels"].shape[1:] == (2, COLS)
    raw = Image.fromarray(images[0]).convert("RGB").resize((320, 160))
    frame = camera(raw)
    assert frame.shape == SHAPE and frame.dtype == np.uint8
    np.testing.assert_array_equal(tiles(images)[1], images[0, :TILE, TILE:2*TILE])
    np.testing.assert_array_equal(quantize_pixels(np.array([0, 128, 255])), [-128, 0, 127])
    assert overlay(frame, ["REVIEW"] * 8).size == (768, 384)


def test_checkpoint_and_rom(images):
    net = TinyCNN()
    checkpoint = torch.load(MODEL.with_name("tinycnn.pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["state"])
    with torch.no_grad():
        logits = net(inputs(tiles(images))).numpy()
    model = load_model()
    integer_logits = infer(quantize_pixels(tiles(images)), model) * model["score_scale"]
    assert np.isfinite(logits).all()
    assert np.mean((logits >= 0) == (integer_logits >= 0)) > 0.8
    assert len(MODEL.with_name("params.hex").read_text().splitlines()) == 46


def test_line_pause_resume_and_report(images, tmp_path):
    line = Line(output_dir=tmp_path)
    feed = [("Camera A", images[0]), ("Camera B", images[1])]
    assert line.step(feed, "Software", 0.35, 0.65, 10) is None
    line.resume()
    first = line.step(feed, "Software", 0.35, 0.65, 10)
    assert first.source == "Camera A" and len(first.tiles) == 8 and first.cycles is None
    assert line.step(feed, "Software", 0.35, 0.65, 10) is None
    line.pause()
    line.resume()
    second = line.step(feed, "Software", 0.35, 0.65, 0)
    assert second.sheet_id != first.sheet_id and second.tiles[5].x == TILE
    assert second.source == "Camera B" and sum(line.counts.values()) == 2
    assert len(list(csv.DictReader(StringIO(line.csv())))) == 16
    stored = [json.loads(row) for row in line.history_path.read_text().splitlines()]
    assert [row["sheet_id"] for row in stored] == [first.sheet_id, second.sheet_id]
    fault = inspect_sheet("invalid", "Camera C", np.zeros((1, 1), dtype=np.uint8), "RTL", .35, .65)
    assert fault.decision == "FAULT" and fault.error
    with pytest.raises(ValueError):
        score_limits(0.02, 0.7, 0.4)


@pytest.mark.skipif(not (tool("iverilog") and tool("vvp")), reason="Requires Icarus Verilog")
def test_rtl_sheet_matches_software(images):
    rtl = inspect_sheet("sheet", "Camera", images[1], "RTL", 0.35, 0.65)
    sw = inspect_sheet("sheet", "Camera", images[1], "Software", 0.35, 0.65)
    assert not rtl.error
    assert rtl.decision == sw.decision
    assert rtl.cycles == 8 * CYCLES_PER_TILE
    assert [(t.score, t.decision) for t in rtl.tiles] == [(t.score, t.decision) for t in sw.tiles]


def test_dashboard_start_pause_reset(tmp_path):
    app = create_app(tmp_path)
    client = app.test_client()
    headers = {"X-SteelVision": "dashboard"}

    def post(path, **fields):
        response = client.post(f"/api/{path}", json=fields, headers=headers)
        assert response.status_code == 200, response.json
        return response.json

    assert b"Inspection overview" in client.get("/").data
    assert client.get("/api/state").json["total"] == 0
    assert client.post("/api/control", json={"action": "start"}).status_code == 403
    post("control", action="settings", model="synthetic", mode="Software", speed=5, accept=35, reject=65)
    post("control", action="start")
    event = post("tick")
    assert event["total"] == 1 and len(event["latest"]["tiles"]) == 8
    assert not post("control", action="pause")["running"]
    assert post("tick")["total"] == 1

    image = BytesIO()
    Image.new("L", (128, 64), 130).save(image, format="PNG")
    image.seek(0)
    uploaded = client.post("/api/upload", data={"image": (image, "camera.png")}, headers=headers)
    assert uploaded.status_code == 200 and "upload" in uploaded.json["settings"]["selected"]

    post("control", action="settings", model="synthetic", mode="Software", speed=5, accept=25, reject=65)
    post("control", action="start")
    event = post("tick")
    assert event["total"] == 2 and event["latest"]["accept_limit"] == .25
    assert event["latest"]["source"] == "Upload · camera.png"
    assert b"camera.png" in client.get("/api/download/history").data
    assert app.test_client().get("/api/state").json["total"] == 0
    assert post("control", action="reset")["total"] == 0
    assert list(tmp_path.glob("run-*.jsonl"))
