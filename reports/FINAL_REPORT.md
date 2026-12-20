# SteelVision-SoC engineering report

## Delivered system

A virtual camera and production line drive a full 16×16 quantized CNN in Icarus Verilog or an independent NumPy reference mode. The SystemVerilog design performs signed MACs, valid convolution, ReLU, rounding, clipping, global average pooling and dense classification. The hardware controller applies tile-level accept, review, reject and fault policies. The virtual line combines the tile results into sheet dispositions and preserves event history. The vanilla JavaScript dashboard connects to a local Flask API and exposes both trained models, live controls, selectable tiles, waveform downloads, and CSV exports.

## Environment

Windows 11, Python 3.12, Intel Core i7-12650H, approximately 16 GB RAM, and an NVIDIA RTX 3050 Laptop GPU. The synthetic checkpoint was trained with PyTorch 2.7.0+cu128 on CUDA and reevaluated with PyTorch 2.8.0+cpu in the isolated environment. The real-image pilot trained with the isolated CPU build. RTL verification used Icarus Verilog 14.0 development build from OSS CAD Suite 20261220. Synthesis used Yosys 0.72+34 from the same release.

## Model results

Synthetic dataset, seed 2026, independent 420/100/120 train/validation/test sheets. The 120 test sheets give 960 tiles. Results use a zero-logit threshold. The runtime review band is a separate routing policy.

| Metric | Synthetic FP32 | Synthetic INT8 | Real pilot FP32 | Real pilot INT8 RTL |
|---|---:|---:|---:|---:|
| Accuracy | 94.90% | 95.31% | 85.00% | 85.00% |
| Precision | 93.93% | 93.64% | 83.33% | 83.33% |
| Defect/needs-treatment recall | 84.81% | 86.92% | 80.00% | 80.00% |
| F1 | 89.14% | 90.15% | 81.63% | 81.63% |
| False-positive rate | 1.80% | 1.94% | 11.43% | 11.43% |
| False-negative rate | 15.19% | 13.08% | 20.00% | 20.00% |
| TN, FP, FN, TP | 710, 13, 36, 201 | 709, 14, 31, 206 | 31, 4, 5, 20 | 31, 4, 5, 20 |

| Synthetic defect texture | Held-out tiles | FP32 recall | INT8 recall |
|---|---:|---:|---:|
| Scratch | 81 | 90.12% | 91.36% |
| Pitting | 56 | 89.29% | 92.86% |
| Scale | 100 | 78.00% | 80.00% |

**External zero-shot audit.** A balanced sample of 32 good and 32 not-good public SteelBlastQC test images gave 48.44% accuracy, 90.63% recall, and 93.75% false-positive rate for the frozen synthetic-trained model. Its maximum tile logit was the image score. This quantifies the synthetic-to-real domain gap. All 512 RTL scores matched NumPy.

**Real trained pilot.** SteelBlastQC images are crops from camera captures of shot-blast surfaces. Published filename prefixes identify source-photo groups for part of the dataset. This project pooled the provider's split and made a new group-separated split with seed 2091. Crops whose names omitted the source prefix were excluded. It sampled at most four images per source photo. The 36/8/15 train/validation/test groups yielded 142/32/60 labeled crops. Each crop was converted to one 64×32 frame and tiled only after grouping. The same CNN trained on maximum tile logits against image labels. All 480 real held-out tile scores matched the integer model. The zero-shot audit and real pilot use different test subsets, so their figures characterize different evaluations. [SteelBlastQC V1 dataset](https://doi.org/10.34894/EKZNN0)

## RTL verification and application checks

| Check | Result |
|---|---|
| Arithmetic blocks and FSM bench | 12 directed arithmetic cases, 9 checked decisions, threshold equality and capture, invalidation, timeout deadline, reset and terminal-state stalls passed. |
| Trace comparison | 64 tiles passed across trained and arithmetic-stress ROMs. All 50,176 activation codes, 256 pooled values, 64 scores and 64 decisions matched. Included min/max, zero, alternating extreme pixels, random vectors and held-out imagery. |
| Input and output protocol | Partial tile invalidation and reset recovered without misalignment. Multiple tiles ran consecutively with stalls checked. Three injected input stalls moved latency from 8,105 to 8,108 cycles. The controller held scores and decisions until acknowledgement. |
| Full synthetic test set | 960 RTL scores and decisions matched. Every unstalled tile used 8,105 cycles. |
| Python pipeline | Five pytest tests passed for split integrity, camera preprocessing, saved model, software production line, RTL sheet parity, dashboard controls and reports. |
| Chrome end to end | Started and paused actual RTL inspections on desktop and mobile, inspected individual tiles, toggled the overlay, ran verification, downloaded VCD and CSV, filtered the event log, tested the software reference with a PNG upload, and switched to the real-image model. |

See `results/rtl-units.log`, `results/rtl-trained.log`, `results/rtl-stress.log`, `results/heldout-rtl.json`, `results/pytest.log` and `results/browser-smoke.json`. The VCD records a real tile trace. JSONL inspection files preserve the source, selected backend and model, thresholds, tile coordinates, scores and dispositions.

## Cycle and synthesis results

| Measurement | Value |
|---|---:|
| Accepted input samples | 256 per tile |
| Convolution and activation phase | 7,840 cycles per tile |
| Initialization, pooling, dense | 1 + 4 + 4 cycles per tile |
| Accelerator tile total | 8,105 cycles |
| Accelerator total for eight tiles | 64,840 cycles |
| MACs per tile / eight-tile sheet | 7,060 / 56,480 |
| Simulated latency at 100 MHz | 81.05 µs per tile / 648.40 µs summed per sheet |
| Accelerator-only throughput estimate at testbench clock | Approximately 12,338 tiles/s |

Core latency is measured from the first accepted pixel to CNN result availability. Sheet latency sums eight core timings. Controller start, result acknowledgement and host overhead are outside that sum. Host timings include the Python-to-Icarus bridge, are recorded per event and vary with machine load.

Yosys mapped the default synthetic ROM configuration to **756 Xilinx 7-series primitives**, including **417 logic LUTs, 219 flip-flops, 1 DSP48E1, 14 distributed RAM primitives, and 0 block RAMs**. The total also includes 77 CARRY4 and 28 inverter cells. `check -assert` passed. Physical FPGA place-and-route, clock limit, timing slack and power are unavailable. The portable mapping targets the primitive family without selecting a board or FPGA part.

## Limits and unfinished extensions

- Synthetic texture results test the design and modeled patterns. The real pilot tests shot-blast quality on a small dataset from one steel hull. Independent production coils, lighting changes, defect sizes and actual line speeds have yet to be validated.
- The real dataset provides image-level labels for this pilot. Tile overlays show regions flagged by the model. Pixel-level localization quality was unmeasured.
- Both models use uncalibrated scores and configurable demonstration thresholds. On the held-out real pilot, five of 25 not-good images fell below the binary decision boundary.
- The conveyor, camera capture and sorter are virtual. The proposed MMIO map has no implemented CPU, firmware, DMA or deployed hardware. Adaptive inference and physical timing analysis remain optional project extensions.

## Reproduction

Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Synthesis` and launch with `scripts/demo.ps1`. See the README for individual training, real data, synthesis and verification commands. Real-data commands fetch the public files identified in their manifests. To rerun the browser validation with a running dashboard, install Playwright into the project virtual environment and run `.\.venv\Scripts\python.exe -m tests.browser_smoke`. Supply `--browser` if Chrome uses a different installation path.
