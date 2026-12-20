# Architecture and interfaces

```mermaid
flowchart LR
    A[Virtual camera] --> B[64×32 grayscale frame]
    B --> C[Eight 16×16 tiles]
    C --> D[RTL CNN or NumPy INT8 reference]
    D --> E[Tile-level quality decision]
    E --> F[Sheet-level routing]
    F --> G[Dashboard and event file]
    H[PyTorch checkpoint] --> I[INT8 export and ROM]
    I --> D
```

The camera fits uploaded PNG, JPEG, BMP or WebP images to 64×32 after EXIF correction and grayscale conversion. The sheet is split into a 2×4 grid in row-major order. Coordinates in the CSV are top-left pixels in the preprocessed frame. `Line.step` schedules one sheet per requested interval, processes tiles as one simulator batch and appends a JSONL event. Each run has a unique ID. Reset creates a new run and retains prior event files. The conveyor display illustrates the stages.

The Flask server in `app/server.py` binds to localhost and serves the HTML, CSS and vanilla JavaScript in `app/web`. It keeps each browser session's line state in memory. The page requests inspection steps at the configured interval while the line is running. The same server serves evaluation reports, runs RTL verification and exports the session's actual CSV.

## Digital datapath

| Source | Responsibility |
|---|---|
| `rtl/arithmetic.sv` | A signed 8×8 multiply to a 16-bit product, sign-extended into an INT32 add. Separate ReLU, round-right-shift and saturation logic. |
| `rtl/tiny_cnn.sv` | LOAD, INIT, CONV, ACT, POOL, DENSE and RESULT states. A 256-byte tile buffer, compile-time ROM, one reused MAC, four activation sums and rounded global average pooling. |
| `rtl/quality_controller.sv` | Latches thresholds on start. Runs IDLE, INSPECTING, ACCEPT, REVIEW, REJECT and FAULT. Holds the decision until acknowledged. |
| `rtl/steelvision_top.sv` | Connects the tile stream, CNN and controller. Clears the CNN on invalid input or fault. Exposes score, cycles and a diagnostic activation stream. |

The CNN uses four filters with valid 3×3 cross-correlation, output order channel → row → column, kernel order row → column. There is no padding. Each channel emits 196 intermediate values, followed by one average. The dense layer emits one logit, where higher values indicate greater evidence of a defect or insufficient shot blasting.

## Arithmetic contract

| Quantity | Encoding |
|---|---|
| Camera pixel | uint8 [0, 255] |
| Core pixel | int8 `pixel − 128`, scale 1/128, signed zero point 0 |
| Conv and dense weights | Per-layer symmetric int8, trained export uses [−127, 127] |
| Conv bias and sum | int32. Bias unit `input_scale × conv_weight_scale`. |
| Conv activation | `clip(round_half_up(max(acc,0)/2^shift), 0, 127)`. The datapath widens before adding half an LSB. |
| Activation real scale | `input_scale × conv_weight_scale × 2^shift` |
| Pool | Accumulate 196 nonnegative activations and compute `(sum + 98) // 196`. Range [0, 127] fits a signed multiplier input. |
| Dense bias and score | int32. Unit `activation_scale × dense_weight_scale`. |
| Display value | Software sigmoid of `score × score_scale`. A score is an uncalibrated model output. |

The selected shift is calibrated from the 99.95th validation accumulator percentile using a power-of-two output range. The ROM packs 36 convolution weights, 4 convolution biases, 4 dense weights, 1 dense bias and 1 shift into 46 32-bit hex words. Only the low byte of each weight is consumed. `ml/fixed.py` computes the same contract with independent NumPy windows and dot products. The standalone MAC has 32-bit wraparound semantics. The maximum product sum from nine signed 8-bit products is bounded by 147,456 in magnitude, and the exported bias magnitudes leave headroom.

## Transaction and routing

Synchronous active-high reset clears state and index counters. `start && start_ready` begins a tile. The host presents each pixel with `s_valid` and holds it until `s_ready`. During processing, `s_ready` is low. The CNN presents score with `m_valid` internally and holds the output until the controller consumes it. The top-level `decision_valid` and score remain stable until `decision_ready`. FAULT invalidates the score. The cycle counter starts at the first accepted pixel and stops at the CNN result. It includes load stalls after the first pixel.

Integer cutoffs are floor(logit(accept)/scale) and ceil(logit(reject)/scale). A score at or below the low cutoff is ACCEPT. A score at or above the upper cutoff is REJECT. Scores in between are REVIEW. Invalid input or reversed cutoffs faults. During INSPECTING, invalid input has priority over results, and a valid result at the timeout deadline has priority over timeout. The default timeout is 12,000 inspect cycles.

The RTL controls individual tile disposition. The Python virtual sorter combines tile outcomes with priority FAULT → REJECT → REVIEW → ACCEPT. In software mode the same cutoff comparisons execute in Python. An RTL invocation failure becomes a sheet fault and pauses the line.

## Proposed RISC-V MMIO

The following 32-bit word-aligned map is a design proposal for an AXI-Lite, Wishbone or PicoRV32 native-bus wrapper.

| Offset | Name | Draft behavior |
|---|---|---|
| 0x00 | CONTROL | Write-one start and soft reset |
| 0x04 | STATUS | Idle/busy, decision valid, decision code and fault |
| 0x08 | INPUT_BASE | Address of exactly 256 signed raster bytes |
| 0x0C | OUTPUT_BASE | Address for score, cycles and decision |
| 0x10 | ACCEPT_LIMIT | Signed INT32 normal threshold |
| 0x14 | REJECT_LIMIT | Signed INT32 defect threshold |
| 0x18 | CYCLES | Read-only completion counter |
| 0x1C | IRQ_STATUS | Sticky completion/fault bits, write-one-to-clear |

A wrapper would fetch pixels by DMA or accept CPU writes into a window, then translate bus transactions to the existing ready/valid protocol. Processor bring-up would need firmware, a RAM model, interrupt handling and bus-level simulation. The current implementation is the accelerator and controller subsystem.
