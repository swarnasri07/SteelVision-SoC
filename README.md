# SteelVision-SoC

SteelVision-SoC is a steel-surface inspection prototype. It splits each virtual camera frame into eight grayscale tiles, scores each tile with a compact neural network, and routes the sheet to **accept, manual review, reject, or fault hold**.

The dashboard can run the same quantized model through a NumPy software reference or a SystemVerilog accelerator simulated with Icarus Verilog.

## Architecture

```text
Camera frame → Grayscale tiles → INT8 CNN → Quality controller
                                                ↓
                                     Dashboard and event log
```

| Component | Implementation |
|---|---|
| Frontend | Vanilla JavaScript, HTML, and CSS with clickable camera tiles, line controls, and a filterable event log |
| Backend | Python and Flask for image uploads, inspection runs, verification, and report downloads |
| Machine learning | PyTorch training and INT8 parameter export |
| RTL | SystemVerilog convolution, activation, pooling, classification, and quality controller |
| Storage | Active sessions in memory, local JSONL inspection logs, and CSV export |

## Run locally on Windows

Use 64-bit Python 3.12 and PowerShell. Open a terminal in the repository root and run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo.ps1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501), select **RTL simulation**, and click **Start inspection**. Select a tile to view its score and cycle count. The **Hardware** page runs RTL verification and provides a VCD waveform download.

Pass `-RealData` to `scripts/setup.ps1` to download the public SteelBlastQC subset and train the shot-blast model. Pass `-Synthesis` to run Yosys synthesis.

## Data

- [Project data on Google Drive](https://drive.google.com/drive/folders/1p6aw1yAbkkgehTEOTHWQZsaC0TWqdpBy?usp=drive_link)
- **Synthetic steel surfaces** are generated locally by `ml/data.py`. The default demo generates its own data during setup.
- **Real steel images** come from [SteelBlastQC V1](https://doi.org/10.34894/EKZNN0) by Ruzavina et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The real-image experiment separates training and test crops by source photo.

## Measured results

| Evaluation | Result |
|---|---|
| Synthetic classification on 960 held-out tiles | 94.90% FP32 accuracy and 95.31% INT8 accuracy |
| RTL versus NumPy reference | All 960 held-out synthetic tile scores and decisions matched |
| Real SteelBlastQC pilot | 85.00% accuracy and 80.00% recall on 60 held-out crops from 15 source photos |
| RTL latency per tile | 8,105 cycles, equivalent to 81.05 μs at the 100 MHz testbench clock |
| Yosys 7-series mapping | 417 logic LUTs, 219 flip-flops, and 1 DSP48E1 |

The production line runs in simulation. The latency figure uses the testbench clock. Physical FPGA timing and performance on a production steel line remain to be measured.

## Documentation

- [Architecture and fixed-point arithmetic](docs/ARCHITECTURE.md)
- [Implementation walkthrough](docs/LEARNING_GUIDE.md)
- [Engineering results and verification](reports/FINAL_REPORT.md)
- [Dataset and third-party attribution](THIRD_PARTY.md)
