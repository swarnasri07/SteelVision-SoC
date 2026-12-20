"""Train a tiny CNN, export matched INT8 parameters and evaluate both models."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data import DATA, ROOT, TYPES, prepare, tiles
from ml.fixed import CHANNELS, MODEL, accumulators, infer, quantize_pixels, write_rom


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, CHANNELS, 3)
        self.dense = nn.Linear(CHANNELS, 1)

    def forward(self, images):
        return self.dense(self.conv(images).relu().mean(dim=(2, 3))).squeeze(1)


def inputs(pixels):
    return torch.from_numpy(quantize_pixels(pixels).astype(np.float32)[:, None] / 128)


def metrics(labels, predictions):
    labels, predictions = np.asarray(labels, bool), np.asarray(predictions, bool)
    tn, fp, fn, tp = [int(((labels == actual) & (predictions == pred)).sum())
                      for actual, pred in ((0, 0), (0, 1), (1, 0), (1, 1))]

    def ratio(n, d):
        return n / d if d else None

    return {"confusion_matrix": [[tn, fp], [fn, tp]], "accuracy": ratio(tn+tp, len(labels)),
            "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn), "f1": ratio(2*tp, 2*tp+fp+fn),
            "false_positive_rate": ratio(fp, fp+tn), "false_negative_rate": ratio(fn, fn+tp)}


def export(network, validation, output=MODEL):
    conv, conv_bias, dense, dense_bias = [p.detach().cpu().numpy() for p in network.parameters()]
    conv, dense = conv[:, 0], dense[0]
    sx = 1 / 128
    sw, sd = [max(float(np.abs(w).max()) / 127, 1e-10) for w in (conv, dense)]
    qw = np.rint(conv / sw).clip(-127, 127).astype(int)
    qb = np.rint(conv_bias / (sx * sw)).astype(int)
    raw = accumulators(quantize_pixels(validation), qw, qb)
    peak = max(127, float(np.percentile(raw, 99.95)))
    shift = max(0, int(np.ceil(np.log2(peak / 127))))
    activation_scale = (1 << shift) * sx * sw
    score_scale = activation_scale * sd
    model = {"conv_w": qw.tolist(), "conv_b": qb.tolist(),
             "dense_w": np.rint(dense / sd).clip(-127, 127).astype(int).tolist(),
             "dense_b": int(np.rint(dense_bias[0] / score_scale)), "shift": shift,
             "input_scale": sx, "conv_weight_scale": sw, "dense_weight_scale": sd,
             "activation_scale": activation_scale, "score_scale": score_scale}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model, indent=2) + "\n")
    write_rom(model, output.with_name("params.hex"))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/demo.json"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="Load checkpoint and re-export/evaluate")
    args = parser.parse_args()
    from pathlib import Path
    cfg = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    start = time.perf_counter()
    dataset = np.load(DATA) if args.evaluate else prepare(cfg)
    xs = {k: tiles(dataset[f"{k}_images"]) for k in ("train", "val", "test")}
    labels = {k: dataset[f"{k}_labels"].flatten() for k in xs}
    network = TinyCNN().to(device)
    MODEL.parent.mkdir(exist_ok=True)
    checkpoint = MODEL.with_name("tinycnn.pt")
    if args.evaluate:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        network.load_state_dict(saved["state"])
        training = saved["training"]
    else:
        loader = DataLoader(TensorDataset(inputs(xs["train"]), torch.from_numpy(
            (labels["train"] > 0).astype(np.float32))), batch_size=cfg["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(cfg["seed"]))
        optimizer = torch.optim.Adam(network.parameters(), lr=cfg["learning_rate"])
        target = (labels["val"] > 0).astype(np.float32)
        positive_weight = (labels["train"] == 0).sum() / (labels["train"] > 0).sum()
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))
        vx = inputs(xs["val"]).to(device)
        vy = torch.from_numpy(target).to(device)
        best = float("inf")
        for epoch in range(1, cfg["epochs"] + 1):
            network.train()
            for bx, by in loader:
                optimizer.zero_grad()
                loss_fn(network(bx.to(device)), by.to(device)).backward()
                optimizer.step()
            network.eval()
            with torch.no_grad():
                loss = float(loss_fn(network(vx), vy))
            if loss < best:
                best = loss
                training = {"device": device, "best_epoch": epoch, "validation_loss": loss,
                            "config": cfg}
                torch.save({"state": network.state_dict(), "training": training}, checkpoint)
            if epoch == 1 or epoch % 8 == 0:
                print(f"epoch {epoch:02d}  validation loss {loss:.4f}", flush=True)
        network.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state"])
    network.eval()
    model = export(network, xs["val"])
    with torch.no_grad():
        fp32 = network(inputs(xs["test"]).to(device)).cpu().numpy() >= 0
    int8 = infer(quantize_pixels(xs["test"]), model) >= 0
    test = labels["test"]
    report = {"dataset": "Synthetic steel textures, held-out original sheets",
              "splits": {k: len(dataset[f"{k}_images"]) for k in xs},
              "test_tiles": len(test), "training": training, "run_seconds": round(time.perf_counter()-start, 2),
              "fp32": metrics(test > 0, fp32), "int8": metrics(test > 0, int8),
              "defects": {name: {"support": int((test == code).sum()), "fp32_recall": float(fp32[test == code].mean()),
                                "int8_recall": float(int8[test == code].mean())}
                          for code, name in enumerate(TYPES) if code and (test == code).any()}}
    output = ROOT / "results/metrics.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
