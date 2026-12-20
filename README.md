# SteelVision-SoC

SteelVision is a local steel-surface inspection prototype. It converts each virtual camera frame into eight grayscale tiles, runs a quantized CNN in SystemVerilog, and routes the sheet to dispatch, manual review, reject, or fault hold. The responsive dashboard uses vanilla JavaScript and a local Flask API. It shows the image, tile decisions, timing, and event history, and supports a NumPy INT8 reference mode.

## Open the demo

The dashboard is served locally at [127.0.0.1:8501](http://127.0.0.1:8501). From the project directory, restart it with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo.ps1
```

Select **RTL simulation** and **Synthetic defects**, then **Start inspection**. The default sources cycle through clean, scratch, pitting and scale textures. Use **Pause**, then select a tile to inspect its score and cycle count. **Camera sources → Manage** allows source selection and image upload. In **Hardware**, run verification and download the waveform. **Event log** filters sheet decisions and exports the run's per-tile CSV. Choose **Shot-blast quality** to use the real-image model and supplied SteelBlastQC test examples.

## Rebuild on Windows

Use 64-bit Python 3.12 and PowerShell from this folder. Setup creates a project-local virtual environment and uses Icarus from PATH or installs a checked Windows OSS CAD Suite archive under `.tools`. The full portable tool suite is approximately 545 MiB and also includes Yosys. Python dependencies stay in `.venv`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Synthesis
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo.ps1
```

Pass `-RealData` to setup to also obtain SteelBlastQC crops, run the transfer audit and train the shot-blast model. Use `-Train` to regenerate the synthetic checkpoint with the isolated PyTorch environment. Windows setup installs the CPU build for portability. The training code also uses an available compatible CUDA build.

| Task | Run from the project root |
|---|---|
| Prepare synthetic data | `.\.venv\Scripts\python.exe -m ml.data` |
| Train and export the synthetic checkpoint and ROM | `.\.venv\Scripts\python.exe -m ml.train` |
| Evaluate a saved checkpoint and regenerate ROM | `.\.venv\Scripts\python.exe -m ml.train --evaluate` |
| Simulate one sheet in Icarus | `.\.venv\Scripts\python.exe -m simulation.rtl_runner` |
| Run detailed RTL unit and integration verification | `.\.venv\Scripts\python.exe -m verification.check` |
| Check every synthetic test tile in RTL | `.\.venv\Scripts\python.exe -m verification.check --held-out` |
| Group, download, train and verify the real-model pilot | `.\.venv\Scripts\python.exe -m ml.real_train` |
| Audit synthetic-model transfer to real data | `.\.venv\Scripts\python.exe -m ml.real_audit` |
| Map the synthetic ROM configuration to 7-series FPGA primitives | `.\.venv\Scripts\python.exe -m synthesis.run` |
| Run application and pipeline tests | `.\.venv\Scripts\python.exe -m pytest -q` |

## Measured results

| Evaluation | Result |
|---|---|
| Synthetic defects, 960 held-out tiles | 94.90% FP32 accuracy, 95.31% INT8 accuracy, 86.92% INT8 defect recall |
| SteelBlastQC pilot, 60 held-out crops from 15 source photos | 85.00% accuracy and 80.00% recall with both FP32 and INT8 RTL |
| Frozen synthetic model on 64 real SteelBlastQC crops | 48.44% accuracy, illustrating domain shift |
| RTL arithmetic and handshake suite | 64 tiles, 50,176 feature values, 256 pooled values and 64 scores matched the integer model |
| Full synthetic holdout in RTL | All 960 scores and decisions matched |
| RTL tile cost | 8,105 cycles and 7,060 MACs per tile, equivalent to 81.05 µs at the 100 MHz testbench clock |
| Yosys 7-series mapping | 417 LUTs, 219 flip-flops, 1 DSP48E1, 14 distributed RAM primitives, and 0 block RAMs |

The real pilot evaluates shot-blast readiness on one dataset. It uses source-photo grouping to prevent crop leakage. Its labels apply to whole images and support weakly supervised scoring. The tile overlay identifies regions the model flagged. Physical timing, power, on-line production accuracy, and processor integration are outside this prototype. [SteelBlastQC V1 dataset](https://doi.org/10.34894/EKZNN0)

## Interview preparation

Start with the [interview walkthrough](docs/INTERVIEW_GUIDE.md), then use the [learning guide](docs/LEARNING_GUIDE.md) and [architecture and arithmetic spec](docs/ARCHITECTURE.md) to explain an actual simulation trace. The [engineering report](reports/FINAL_REPORT.md) contains measurements, test coverage, and limitations. [Resume bullets](docs/RESUME.md) and [third-party provenance](THIRD_PARTY.md) are also included.
