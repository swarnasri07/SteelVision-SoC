# Third-party provenance

No third-party repository source was copied into SteelVision. The Python, SystemVerilog, benches and dashboard in this repository were written for this project.

## Data

| Source | Terms and use |
|---|---|
| SteelVision synthetic data | Generated locally by `ml/data.py` with seed 2026. Independent original sheets per split. Each defect label is assigned during texture generation. |
| [SteelBlastQC V1](https://doi.org/10.34894/EKZNN0) | Ruzavina, Theis, Lemeer, de Groen, Ebeling, Hulak, Ali, Tang and Mockel, 2025, DataverseNL. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected public crops were downloaded and checked against publisher-supplied file digests. The application crops and resizes images to 64×32 grayscale and adds model overlays. The grouped pilot uses identifiable filename prefixes as source-photo IDs. |
| [NEU Surface Defect Database](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm) | Reviewed. Six defect classes and no designated normal class. No NEU image was imported. |
| [Severstal via Kaggle](https://www.kaggle.com/competitions/severstal-steel-defect-detection/rules) | Reviewed. Competition rules limit the competition-data use to the competition and Kaggle forums. No competition image was obtained or redistributed. |

Real-data manifests and experiment records are generated under `data/steelblastqc` and `results`. The local downloads are ignored by Git.

## Repositories reviewed

| Reference | Research takeaway and dependency considerations |
|---|---|
| [fpga-cnn-accelerator](https://github.com/kareem05-ash/fpga-cnn-accelerator) | Streaming line buffering, parallel MACs and SV/UVM verification. License was unspecified in GitHub metadata. |
| [TALOS](https://github.com/Luthiraa/TALOS) | HDL inference and a complete CNN handoff. Its verification uses Icarus and cocotb and its board flow uses Quartus. License was unspecified in GitHub metadata. |
| [CFU Playground](https://github.com/google/CFU-Playground) | Apache-2.0. RISC-V custom instructions and TensorFlow Lite Micro integration using a fuller SoC/toolchain. Reference for processor expansion. |
| [Steel-Defect-Detection](https://github.com/agarkovv/Steel-Defect-Detection) | Kaggle strip-level classification and segmentation with larger deep networks. License was unspecified in GitHub metadata. |
| [FINN](https://github.com/Xilinx/finn) | BSD-3-Clause. Quantized FPGA dataflow, compiler via Docker and a wider toolchain. |
| [hls4ml](https://github.com/fastmachinelearning/hls4ml) | Apache-2.0. Model-to-HLS conversion and resource/parallelism tradeoffs using vendor HLS backends. |

## Tools

[PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://github.com/numpy/numpy), [Pillow](https://github.com/python-pillow/Pillow), [Flask](https://github.com/pallets/flask), and [pytest](https://github.com/pytest-dev/pytest) are installed as dependencies. The Windows project uses [Icarus Verilog](https://github.com/steveicarus/iverilog) and [Yosys](https://github.com/YosysHQ/yosys) from the [OSS CAD Suite release](https://github.com/YosysHQ/oss-cad-suite-build/releases/tag/2026-12-20). Each upstream project retains its license. The optional browser test uses Playwright with locally installed Chrome.
