"""Sheet queue, camera tiling, inspection, and a simulated sorter."""
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import csv
import json
import math
import time
from uuid import uuid4

import numpy as np

from ml.data import COLS, ROOT, SHAPE, TILE, tiles
from ml.fixed import defect_probability, infer, load_model, quantize_pixels
from simulation.rtl_runner import Simulator

PRIORITY = ("ACCEPT", "REVIEW", "REJECT", "FAULT")
SORT_BINS = dict(zip(PRIORITY, ("Dispatch", "Review bay", "Reject chute", "Fault hold")))


def score_limits(scale, accept, reject):
    if not math.isfinite(scale) or scale <= 0 or not 0 < accept < reject < 1:
        raise ValueError("Use a positive score scale and 0 < accept < reject < 1.")
    low = math.floor(math.log(accept / (1 - accept)) / scale)
    high = math.ceil(math.log(reject / (1 - reject)) / scale)
    if not -(2**31) <= low < high < 2**31:
        raise ValueError("The thresholds exceed the INT32 score range.")
    return low, high


@dataclass(frozen=True)
class TileResult:
    tile_id: str
    row: int
    col: int
    x: int
    y: int
    score: int | None
    defect_score: float | None
    decision: str
    cycles: int | None


@dataclass
class Inspection:
    sheet_id: str
    source: str
    decision: str
    mode: str
    timestamp: str
    wall_seconds: float
    accept_limit: float
    reject_limit: float
    tiles: list[TileResult]
    error: str = ""
    model_name: str = "Synthetic defects"

    @property
    def peak_score(self):
        return max((tile.defect_score for tile in self.tiles if tile.defect_score is not None), default=None)

    @property
    def cycles(self):
        counts = [tile.cycles for tile in self.tiles if tile.cycles is not None]
        return sum(counts) if counts else None


def inspect_sheet(sheet_id, source, image, mode, accept, reject, model=None, model_name="Synthetic defects"):
    model = load_model() if model is None else model
    low, high = score_limits(model["score_scale"], accept, reject)
    started = time.perf_counter()
    error = ""
    results = []
    if (image.shape != SHAPE or image.dtype != np.uint8):
        error = "Invalid camera frame. Expected a 64×32 grayscale uint8 image."
    else:
        pixels = quantize_pixels(tiles(image))
        try:
            if mode == "RTL":
                batch = Simulator().batch(pixels, (low, high), model=model)
                scores, cycles, decisions = batch.scores, batch.cycles, batch.decisions
            elif mode == "Software":
                scores = infer(pixels, model)
                decisions = ["ACCEPT" if n <= low else "REJECT" if n >= high else "REVIEW" for n in scores]
                cycles = [None] * len(scores)
            else:
                raise ValueError(f"Unsupported inference mode {mode!r}.")
        except (RuntimeError, OSError, TimeoutError) as exc:
            error = str(exc)
        else:
            probs = defect_probability(scores * model["score_scale"])
            for i, (score, probability, decision, count) in enumerate(zip(scores, probs, decisions, cycles)):
                row, col = divmod(i, COLS)
                results.append(TileResult(f"{sheet_id}/T{i+1:02}", row, col, col*TILE, row*TILE,
                                          int(score), float(probability), decision,
                                          None if count is None else int(count)))
    decision = max((tile.decision for tile in results), default="FAULT", key=PRIORITY.index)
    return Inspection(sheet_id, source, decision, mode, datetime.now(timezone.utc).isoformat(),
                      time.perf_counter()-started, accept, reject, results, error, model_name)


@dataclass
class Line:
    output_dir: Path = ROOT / "results" / "inspections"
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    events: list[Inspection] = field(default_factory=list)
    current_image: np.ndarray | None = None
    running: bool = False
    due_at: float = 0
    cursor: int = 0

    @property
    def counts(self):
        return Counter(event.decision for event in self.events)

    @property
    def history_path(self):
        return self.output_dir / f"run-{self.run_id}.jsonl"

    def resume(self):
        if not self.running:
            self.due_at = 0
            self.running = True

    def pause(self):
        self.running = False

    def step(self, feed, mode, accept, reject, interval, *, model=None, model_name="Synthetic defects"):
        now = time.monotonic()
        if not self.running or now < self.due_at or not feed:
            return None
        source, image = feed[self.cursor % len(feed)]
        event = inspect_sheet(f"SV-{self.run_id}-{len(self.events)+1:04}", source, image, mode,
                              accept, reject, model, model_name)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(asdict(event)) + "\n")
        self.events.append(event)
        self.current_image = image
        self.cursor += 1
        self.due_at = max(now + interval, time.monotonic())
        if event.decision == "FAULT":
            self.pause()
        return event

    def csv(self):
        out = StringIO()
        headers = ["sheet_id", "source", "timestamp", "mode", "model_name", "sheet_decision", "sort_bin",
                   "tile_id", "x", "y", "score", "defect_score", "tile_decision", "cycles",
                   "accept_limit", "reject_limit", "wall_seconds", "error"]
        writer = csv.DictWriter(out, fieldnames=headers)
        writer.writeheader()
        for event in self.events:
            # Protect spreadsheet consumers from formula interpretation of upload names.
            source = event.source
            if source.lstrip().startswith(("=", "+", "-", "@")):
                source = "'" + source
            base = {"sheet_id": event.sheet_id, "source": source, "timestamp": event.timestamp,
                    "mode": event.mode, "model_name": event.model_name,
                    "sheet_decision": event.decision, "sort_bin": SORT_BINS[event.decision],
                    "wall_seconds": round(event.wall_seconds, 6), "error": event.error,
                    "accept_limit": event.accept_limit, "reject_limit": event.reject_limit}
            for tile in event.tiles or [None]:
                detail = {} if tile is None else dict(tile_id=tile.tile_id, x=tile.x, y=tile.y,
                                                      score=tile.score, defect_score=tile.defect_score,
                                                      tile_decision=tile.decision, cycles=tile.cycles)
                writer.writerow({**base, **detail})
        return out.getvalue()
