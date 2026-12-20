"""Compare the complete RTL datapath against NumPy on independent fixtures."""
from copy import deepcopy
import json

import numpy as np

from ml.data import DATA, ROOT, TILE, tiles
from ml.fixed import infer, load_model, quantize_pixels
from simulation.rtl_runner import CYCLES_PER_TILE, CLOCK_HZ, Simulator

REPORT = ROOT / "results" / "verification.json"


def expected_decision(scores, low, high):
    return np.where(scores <= low, "ACCEPT", np.where(scores >= high, "REJECT", "REVIEW")).tolist()


def verify():
    simulator = Simulator()
    model = load_model()
    REPORT.parent.mkdir(exist_ok=True)
    rng = np.random.default_rng(7843)
    extremes = [np.full((TILE, TILE), value, dtype=np.int8) for value in (0, -128, 127)]
    checkerboard = np.where(np.indices((TILE, TILE)).sum(0) % 2, 127, -128).astype(np.int8)
    random = rng.integers(-128, 128, (24, TILE, TILE), dtype=np.int8)
    heldout = quantize_pixels(tiles(np.load(DATA)["test_images"][:3]))
    fixtures = np.concatenate([np.stack([*extremes, checkerboard]), random, heldout])
    stressed_model = deepcopy(model)
    stressed_model.update(conv_w=[[[-128, 127, -128]]*3, [[127]*3]*3,
                                  [[-128]*3]*3, [[0]*3]*3],
                          conv_b=[-32768, 0, 8192, 3], dense_w=[-128, 127, -3, 9],
                          dense_b=-127, shift=1)
    unit_log = simulator.units()
    summaries = []
    for label, vector_set, weights, stalls in (
        ("Trained ROM", fixtures, model, 0),
        ("Arithmetic stress ROM", fixtures[:12], stressed_model, 3),
    ):
        expected, features, pooled = infer(vector_set, weights, activations=True)
        low, high = (-250, 250)
        batch = simulator.batch(vector_set, (low, high), model=weights, trace=True, stalls=stalls, protocol=True)
        np.testing.assert_array_equal(batch.features, features.flatten(), err_msg=label + " feature mismatch")
        np.testing.assert_array_equal(batch.pooled, pooled, err_msg=label + " pooling mismatch")
        np.testing.assert_array_equal(batch.scores, expected, err_msg=label + " score mismatch")
        np.testing.assert_array_equal(batch.cycles, CYCLES_PER_TILE + stalls, err_msg="cycle count mismatch")
        assert batch.decisions == expected_decision(expected, low, high)
        log_path = REPORT.parent / ("rtl-trained.log" if stalls == 0 else "rtl-stress.log")
        log_path.write_text(batch.log)
        summaries.append({"case": label, "tiles": len(vector_set), "activations": features.size,
                          "pooled_values": pooled.size, "scores": expected.size,
                          "cycles_per_tile": int(batch.cycles[0]), "injected_stalls_per_tile": stalls,
                          "wall_seconds": round(batch.wall_seconds, 3)})
    wave = REPORT.parent / "inspection.vcd"
    simulator.batch(heldout[:1], (-250, 250), wave=wave)
    (REPORT.parent / "rtl-units.log").write_text(unit_log)
    info = {"status": "PASS", "tiles": sum(x["tiles"] for x in summaries),
            "activations": sum(x["activations"] for x in summaries),
            "unit_tests": unit_log.splitlines()[0], "clock_hz": CLOCK_HZ,
            "cases": summaries, "waveform": wave.name}
    REPORT.write_text(json.dumps(info, indent=2) + "\n")
    return info


def verify_heldout():
    """Compare every held-out tile score and threshold decision end-to-end."""
    model = load_model()
    with np.load(DATA) as dataset:
        vectors = quantize_pixels(tiles(dataset["test_images"]))
    low, high = -250, 250
    batch = Simulator().batch(vectors, (low, high), model=model)
    scores = infer(vectors, model)
    np.testing.assert_array_equal(batch.scores, scores)
    np.testing.assert_array_equal(batch.cycles, CYCLES_PER_TILE)
    assert batch.decisions == expected_decision(scores, low, high)
    result = {"status": "PASS", "tiles": len(vectors), "score_mismatches": 0,
              "cycles_per_tile": int(batch.cycles[0]), "wall_seconds": round(batch.wall_seconds, 3)}
    REPORT.parent.mkdir(exist_ok=True)
    (REPORT.parent / "heldout-rtl.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_heldout() if args.held_out else verify(), indent=2))
