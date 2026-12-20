# Interview guide

## 60-second opening

> I built SteelVision, a simulated steel-surface inspection line that takes camera images, checks eight tiles per sheet and routes each sheet to dispatch, review, or reject. I trained a compact CNN in PyTorch and exported its weights to a SystemVerilog accelerator that executes convolution, activation, pooling and the dense classifier with one reused signed MAC. I compared the simulated RTL with an independent NumPy golden model and matched all 960 held-out synthetic scores. I also trained the same architecture on real SteelBlastQC images, splitting by source photo, and measured 85% accuracy on the real pilot. The accelerator took 8,105 cycles per tile, and Yosys mapped the design to 417 LUTs and one DSP. The live dashboard exposes tile decisions, timing and traces so I can walk through the hardware and its limitations.

## Walkthrough

Open the dashboard in **RTL simulation**. Start the synthetic line and pause on a defect sheet. Explain the colored boundaries, peak tile score and actual simulator cycle count. Open **Hardware**, run verification and download the waveform. Open **Performance** to compare synthetic FP32/INT8 metrics and the two real-data experiments. Switch to **Shot-blast quality** and show how the same accelerator runs an alternate ROM.

The steel use case is inline triage. Flagging suspicious areas gives a quality operator a region to inspect and a traceable record. Small fixed-point hardware can provide predictable arithmetic and latency close to the camera. A line encoder and calibrated camera would be needed to match future position reports to physical coil coordinates. The simulated plant has no equipment outputs.

## Technical questions

1. **What did you implement in RTL?** A complete INT8 CNN datapath and a tile-level quality decision FSM. Python supplies camera frames and combines tile decisions per sheet.
2. **What is the CNN topology?** One four-channel valid 3×3 convolution, ReLU and requantization, global average pooling, and a four-input dense layer with one logit.
3. **Why start with 16×16 tiles?** The tile buffer holds only 256 bytes and the model associates scores with tile coordinates. Small tiles limit context and can lose long defects.
4. **How many learned parameters are there?** 36 convolution weights, four biases, four dense weights and one dense bias, for 45 parameters.
5. **Why is the accumulator wider than 8 bits?** Each signed multiply can produce a 16-bit value. Nine products and a bias need extra bits before requantization.
6. **How do negative inputs and weights work?** Both use two's-complement INT8. The 16-bit product is sign-extended before the INT32 addition.
7. **Where is the input zero point?** Camera byte 128 maps to signed zero. The signed tensor has zero point 0 and scale 1/128.
8. **How is requantization performed?** ReLU, add half an output LSB for a nonzero shift, right shift and clamp to 127. Widening prevents overflow on an INT32 maximum plus a rounding offset.
9. **How were the scales set?** Weight scale is maximum absolute value divided by 127. The activation shift comes from the validation accumulator distribution. Bias scales follow the products they accumulate.
10. **How does pooling work?** Sum 196 activated values per channel and apply rounded integer division by 196. The result feeds the dense MAC.
11. **What is the MAC count?** Four channels × 196 positions × nine taps, plus four dense products, gives 7,060 MACs per tile.
12. **Where do 8,105 cycles come from?** 256 loads, one initialization, 7,840 convolution and activation cycles, four pooling cycles, and four dense cycles.
13. **Is 100 MHz measured hardware frequency?** It is the simulation clock. At that period the core latency is 81.05 µs per tile. No placed-and-routed FPGA clock limit was measured.
14. **Why reuse one MAC?** It limits arithmetic resources and simplifies sequencing. Parallel taps would reduce compute cycles and require more multiplier and memory bandwidth.
15. **How is a tile accepted?** Its score must be at or below the lower configured threshold. Above the upper threshold it is rejected, and between the cutoffs it goes to review.
16. **What does FAULT mean?** The RTL faults on invalid input, invalid threshold ordering or timeout. The Python line also faults and pauses when the simulation fails.
17. **What does bit-exact verification prove?** That specified HDL and NumPy operations produce identical integer results on the tested fixtures. Classification correctness is measured separately against labels.
18. **What did the real-image test show?** The synthetic-trained model scored 48.44% on an external balanced audit. A separately trained shot-blast model scored 85% on 60 crops from 15 held-out source photos in a grouped pilot.
19. **How did you avoid data leakage?** Synthetic train, validation and test sheets are generated independently before tiling. The real pilot assigns identifiable source-photo groups before cropping into accelerator tiles.
20. **What can the real overlay tell an operator?** Which tile the model scores most strongly. SteelBlastQC provided image-level labels for this task, so tile boundaries are localization hints.
21. **What did synthesis report?** The default configuration mapped to 417 logic LUTs, 219 flip-flops, one DSP48E1, 14 distributed RAM primitives and zero block RAMs. Utilization is separate from physical timing.
22. **How would a RISC-V processor drive it?** A bus wrapper could expose start, status, two thresholds, buffer addresses, the cycle counter and an interrupt status. Then firmware and bus transactions would be simulated end to end.
23. **What would you change for industrial use?** Collect labeled production photos across coils, lighting and surface grades, validate recall at the required false reject rate, then integrate an encoder, verified controller interfaces and physical FPGA timing.
24. **What did quantization change?** Synthetic held-out accuracy moved from 94.90% to 95.31% in this split. The real pilot's FP32 and INT8 confusion matrices were identical. Both are measured on the provided subsets.
