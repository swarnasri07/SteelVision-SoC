# Learning guide

## Follow one sheet

Start in `ml/data.py` with `camera` and `tiles`. The camera generates a 64×32 grayscale frame. Each of its eight 16×16 tiles becomes a separate RTL transaction. In `simulation/rtl_runner.py`, trace the write of each signed pixel into the simulator input file. In `verification/tb_batch.sv`, find the clock edge on which valid and ready are high together. At that edge, the tile buffer stores the byte.

## Build a convolution from digital blocks

A signed multiplier maps two 8-bit inputs to a 16-bit product. The sign bit is extended to 32 bits before adding a partial sum. A register stores that sum downstream of `mac8`. For one output position, `tiny_cnn` loads the channel bias, then uses kernel row and column counters to select nine image–weight pairs. The accumulator after the ninth cycle is the cross-correlation at that output coordinate. For example, a pixel value of −3 times a weight of 7 contributes −21 to the sum.

An activation makes negative sums zero. A shift sets its quantized scale. At shift 2, a nonnegative sum of 6 rounds to `(6+2)>>2 = 2`. A sufficiently large result clips to 127. Inspect `relu_requant` and the `feature_valid` pulse following each nine-MAC window. The channel pool sums all 196 activation codes and divides by 196 with rounding. The same MAC then multiplies the four pooled values by their dense weights and adds the dense bias.

## Follow a weight from PyTorch into the ROM

1. `TinyCNN` trains 45 scalar parameters using floating point and BCE with logits.
2. `export` computes signed weights by dividing by the per-layer scale and rounding. The convolution and dense biases are rounded in their respective accumulator units.
3. Validation activations set the common shift. The exporter writes numeric metadata to `int8.json` and two's-complement hex to `params.hex`.
4. `tiny_cnn` initializes the ROM with `$readmemh`. The bench loads the chosen model's hex into its working directory. Synthesis uses the default ROM at the project root.
5. The RTL emits an integer score. Multiplying by `score_scale` restores logit units before the dashboard applies a sigmoid.

## Follow the controller

`quality_controller` samples thresholds on start and enters INSPECTING. Its signed comparators check the score on prediction valid. The watchdog counts while waiting for inference. The decision is held in a terminal state until the host acknowledges it. Follow FAULT in `steelvision_top` to see how a partial tile gets discarded. Sheet sorting uses the highest-priority tile disposition.

## Read a test and understand what it proves

`tb_units.sv` drives signed extremes, wraparound, rounding, clipping and controller boundaries directly. `verification/check.py` uses NumPy sliding windows to calculate expected feature maps and scores. Icarus simulates the register transfers and returns an ordered trace. The verifier compares all 784 activated convolution values per tile, then all four pool codes and the dense score. It also checks valid/ready behavior, a partial-frame reset and injected input stalls. A separate held-out run compares scores on all 960 synthetic test tiles.

Open `results/inspection.vcd` in a local VCD viewer. Add signals `clk`, `s_valid`, `s_ready`, `dut.cnn.state`, `dut.cnn.acc`, `dut.cnn.channel`, `feature_valid`, `decision_valid` and `cycles`. The dense accumulator becomes the tile score when the final channel is consumed.

## Synthesis and deployment

Yosys converts the design and fixed ROM into a network of Xilinx 7-series primitives. The multiplication uses one DSP48E1 in this mapping. The tile buffer uses distributed RAM. The 100 MHz simulation clock describes the testbench stimulus. An implementation flow would need pin constraints, placement, routing and timing analysis before reporting an FPGA clock limit. A production application also needs calibrated imagery, a line encoder and deployment validation on independent steel products and conditions.
