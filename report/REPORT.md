# VTA on PYNQ-Z2: Running ResNet-18 on the Versatile Tensor Accelerator

EECE 573 class project · Binghamton University, SUNY · Fall 2026

## Summary

A trained ResNet-18 image classifier was compiled with Apache TVM v0.8.0 on an Ubuntu 20.04 laptop and run on the Versatile Tensor Accelerator (VTA), an open-source deep-learning accelerator, on a PYNQ-Z2 FPGA board. It correctly classified the tutorial's cat photo (top prediction: tiger cat) at 815.35 ms per image.

The accelerator came from the pre-built VTA bitstream for the PYNQ (configuration 1x16_i8w8a32), since building a custom bitstream was out of scope. The laptop compiles the network; the board runs it, and the two talk over the network through remote procedure calls (RPC).

Seven of the eight test milestones passed, including all three that the assignment required: programming the FPGA over RPC, a single convolution layer on the VTA, and full ResNet-18 inference. The blocked matrix multiply test (Milestone 6) passed in the simulator but gave wrong results on the FPGA, and its cause was not found.

The whole setup and test flow was then packaged as one re-runnable script, so the project can be reproduced from a fresh laptop and a freshly flashed board.

## 1. Introduction

Neural networks spend most of their time multiplying and adding large arrays of numbers. A general-purpose CPU does this one small step at a time, so dedicated accelerators are built to do many multiply-adds in parallel. An FPGA is a convenient place to build such an accelerator, because its logic can be configured for exactly that job.

The hard part is not only the hardware but the path from a trained model to that hardware. A framework such as MXNet describes the trained model as a graph of high-level layers, but the accelerator can run only a small set of its own low-level instructions. Bridging that gap takes two things: a compiler that converts the model into the accelerator's instructions, and a way to send the compiled model to the board and run it there.

This project builds that whole path for one accelerator and one board:

- **Accelerator:** the VTA, from the Apache TVM project, using its pre-built PYNQ bitstream.
- **Board:** a PYNQ-Z2 (Xilinx Zynq XC7Z020: two ARM cores plus FPGA fabric). The course tutorial targets the PYNQ-Z1; the Z2 uses the same chip and the same pre-built bitstream.
- **Compiler:** Apache TVM v0.8.0, running on an Ubuntu 20.04 laptop.
- **Workload:** ResNet-18, an 18-layer image classifier trained on ImageNet's 1000 classes.

The assignment specified three milestones, which this report marks with an asterisk (\*):

1. Program the FPGA with the VTA bitstream over RPC (Milestone 2\*).
2. Run a single convolution layer on the VTA and check its result (Milestone 7\*).
3. Run full ResNet-18 inference on the VTA (Milestone 8\*).

The course tutorial adds five more tests around those three, for eight milestones in total.

**Scope.** Generating a custom VTA bitstream (synthesizing the hardware with Vivado) was confirmed to be out of scope, so the board uses the pre-built bitstream. The Vivado block design is still shown in Section 3, to explain what the hardware contains.

**Report outline.** Sections 2 to 4 explain the VTA, its hardware design and how TVM compiles a model for it. Section 5 describes the laptop and board setup, and Section 6 the script that automates it. Sections 7 to 9 give the results, discuss them, and conclude.

## 2. Background: the Versatile Tensor Accelerator

The VTA keeps the hardware simple and moves the model-specific work into the compiler. It is described in Moreau et al., *A Hardware–Software Blueprint for Flexible Deep Learning Specialization* (arXiv:1807.04188).

### 2.1 What the VTA is

- **Programmable.** The hardware understands only four kinds of instruction: **load**, **GEMM** (general matrix multiply), **ALU** (element-wise arithmetic) and **store**. Software decides how to combine them, so a new layer type needs new software, not new hardware.
- **Not tied to ResNet.** Any network whose layers reduce to convolution, matrix multiplication and element-wise operations can use it. The VTA paper reports ResNet-18, -34 and -50, MobileNet and a generative network.
- **Shares work with the CPU.** Layers that the accelerator does not handle well run on the board's ARM CPU instead. In ResNet-18 it is the first convolution, whose 3 input channels do not fit the VTA's blocks of 16 (Section 4.3).

### 2.2 Architecture

The VTA is built from four modules that run at the same time and hand work to each other:

*Table 1. The four VTA modules and what each one does.*

| Module | Job |
| --- | --- |
| Fetch | Reads the instruction stream from DRAM and sends each instruction to the right command queue |
| Load | Copies input and weight tiles from DRAM into on-chip buffers |
| Compute | Runs the GEMM core (matrix multiply) and the tensor ALU (bias, ReLU, scaling) |
| Store | Writes finished results from the output buffer back to DRAM |

The modules communicate in two ways:

- **Command queues** carry instructions from fetch to load, compute and store.
- **Dependency queues** between neighboring modules (load to compute, compute to load, compute to store and store to compute) carry "ready" tokens. A module waits for a token before it reads or overwrites a shared buffer, which prevents data hazards.

The on-chip buffers (SRAM) hold the input, weight, accumulator and micro-op data. Work is also split into **two contexts** (virtual threads): while compute works on one buffer, load can fill the other, so loading, computing and storing overlap instead of waiting for each other.

This project uses the PYNQ configuration **1x16_i8w8a32**:

- **1x16:** the GEMM core multiplies a batch of 1 by a block of 16. Each step is a 16-element input vector times a 16×16 weight tile.
- **i8 w8:** inputs and weights are 8-bit integers (int8).
- **a32:** results accumulate in 32-bit integers (int32), so long sums of products do not overflow.

![Figure 1. VTA architecture: four modules linked by command and dependency queues](images/fig1_vta_architecture.svg)

*Figure 1. VTA architecture: four modules linked by command and dependency queues*

Fetch sends each instruction down a command queue; data enters through load, is multiplied and post-processed in compute, and leaves through store, while the dashed dependency queues keep the modules from overrunning each other.

### 2.3 How data flows through the VTA

Every layer that runs on the VTA follows the same four steps:

1. **Stream in.** Load copies input and weight tiles from DRAM into the on-chip buffers.
2. **Compute.** The GEMM core multiplies a 16-element int8 input vector by a 16×16 weight tile and adds the result to the int32 accumulators.
3. **Post-process.** The ALU adds the bias, applies ReLU, and scales the int32 values back down to int8 (requantization), so the next layer receives int8 inputs again.
4. **Stream out.** Store writes the int8 results to DRAM, where the next layer picks them up.

Inputs and weights stream through the chip, partial sums stay on the chip, and only finished results go back to DRAM.

### 2.4 Dataflow type: output stationary

Accelerators are often described by which data stays in place while the rest moves past it:

*Table 2. Three common accelerator dataflows; VTA is output stationary.*

| Dataflow | Stays in place | Moves |
| --- | --- | --- |
| Weight stationary | Weights | Inputs and partial sums |
| Input stationary | Inputs | Weights and partial sums |
| **Output stationary (VTA)** | **Partial sums, in the accumulators** | **Inputs and weights** |

A convolution adds up many products for each output value. Keeping that running sum in the on-chip accumulators means it is never written to DRAM and read back between steps, which saves the slowest kind of memory traffic. The loop order comes from the compiler's schedule, so other dataflows are possible, but the VTA's accumulator design favours output stationary.

## 3. The VTA hardware design in Vivado

The pre-built bitstream that runs on the board is the compiled form of a hardware design. To see what that design contains, VTA's own Vivado script (vivado.tcl) was run locally in Vivado 2020.1 WebPACK for the same configuration, 1x16_i8w8a32_15_15_18_17. The resulting block design is shown in Figure 2. It was used only to examine the hardware; the board runs the pre-built bitstream of the same configuration, and the synthesis and implementation flow is outside this project's scope.

The blocks fall into four groups, which match the architecture in Section 2.2:

*Table 3. The main groups of blocks in the Vivado block design (Figure 2).*

| Group | Blocks | Role |
| --- | --- | --- |
| ARM and clocks | pll_clk, proc_sys_reset, the Zynq processing system, axi_xbar | Clock and reset for the FPGA logic; axi_xbar carries the ARM's control signals to the four VTA modules |
| Fetch | fetch_0, load_queue, gemm_queue, store_queue | fetch_0 reads instructions and fills the three command queues |
| Load, compute, store | load_0, compute_0, store_0, and the l2g, g2l, g2s, s2g FIFOs | The three working modules; the FIFOs are the dependency queues between them |
| Memory | inp_mem, wgt_mem, out_mem, axi_smc0 | On-chip block RAM for inputs, weights and outputs; axi_smc0 links the modules to DRAM through the Zynq |

The four numbers at the end of the configuration name (15_15_18_17) are the on-chip buffer sizes as powers of two: micro-op 2^15 bytes (32 KB), input 2^15 (32 KB), weight 2^18 (256 KB) and accumulator 2^17 (128 KB). They have to match the vta_config.json settings used by the compiler, which is why the laptop and board must use the same configuration (Section 5.3).

![Vivado block design of the VTA: Zynq processing system, AXI interconnects, the fetch, load, compute and store HLS cores, the FIFO command and dependency queues, and the block-memory buffers](images/fig2_vivado_block_design.png)

*Figure 2. Vivado block design of the VTA (configuration 1x16_i8w8a32_15_15_18_17), generated by VTA's vivado.tcl in Vivado 2020.1.*

## 4. From a trained model to VTA instructions

TVM is the compiler that turns a trained network into something the VTA can run. It works like a translator between two languages: it reads the model, rewrites it to fit the hardware, and writes out instructions for the chosen target.

### 4.1 The four compile steps

The ResNet-18 used here is the pre-trained resnet18_v1 model from MXNet's Gluon model zoo. TVM compiles it in four steps:

1. **Import.** The model becomes a Relay graph, TVM's own description of the layers and how they connect. Because TVM can read many frameworks, the later steps do not depend on where the model came from.
2. **Quantize.** Weights and activations are converted from 32-bit floating point to 8-bit integers. The VTA only multiplies int8 values, which keeps its hardware small and fast. The tutorial's settings scale values with a global scale of 8.0 and skip the first convolution layer, which stays in floating point on the CPU.
3. **Pack.** Data is rearranged so channels come in blocks of 16, to match the 16-wide vectors of the GEMM core. Packing starts after the network's first max-pooling layer and stops before its global average pooling, so everything in between is offloaded to the VTA.
4. **Schedule.** Each offloaded layer is cut into tiles that fit the on-chip buffers, and each tile becomes a sequence of load, GEMM, ALU and store instructions. This is how any supported layer maps onto the same four instruction types.

A different model changes the graph and the number of tiles, not the hardware.

### 4.2 Two kinds of output

The compiled ResNet-18 has two parts:

- **VTA instructions** for the middle of the network, which run on the FPGA.
- **Ordinary CPU code** for the layers that stay off the VTA (the first convolution, the final pooling and the classifier layer) and for launching the VTA's work. This part runs on the board's ARM CPU.

The CPU code is produced with **LLVM**, a compiler toolkit built around its own language, **LLVM IR** (intermediate representation): a low-level description of a program that does not belong to any one processor. TVM translates its part of the network into LLVM IR, and LLVM translates that IR into machine code for a specific CPU, here the board's ARM cores. This is why LLVM must be installed before TVM is built: TVM's build is pointed at it.

![Figure 3. Compile flow: one trained model becomes VTA instructions and ARM code](images/fig3_compile_flow.svg)

*Figure 3. Compile flow: one trained model becomes VTA instructions and ARM code*

The four TVM steps turn the float model into int8 blocks; after that, each layer goes one of two ways: packed convolution layers become VTA instructions for the FPGA, and the rest become ordinary ARM code through LLVM.

### 4.3 Why the first layer runs on the CPU

ResNet-18's first convolution takes the raw image, which has only 3 input channels (red, green and blue). The VTA works in blocks of 16 channels, so this layer does not fit its block shape. Padding 3 channels up to 16 would waste most of the work, so the compiler leaves the layer on the CPU: it is skipped by quantization, kept outside the packed region, and compiled through LLVM. After that layer the channel counts are multiples of 16, and the VTA takes over.

## 5. System setup

Running the model takes two computers and a link between them. The **laptop (host)** does the heavy compiling; the **PYNQ-Z2 board** only runs the result, using its FPGA for the VTA layers and its ARM CPU for the rest.

![Figure 4. System setup: what runs on the laptop and what runs on the board](images/fig4_system_setup.svg)

*Figure 4. System setup: what runs on the laptop and what runs on the board*

All compiling happens on the laptop. Over the network link it sends finished modules and input data to the board's RPC server, and the board runs them on VTA and sends back the results and timing.

### 5.1 The laptop

Each piece of laptop software exists for a specific reason, and they are installed in this order:

*Table 4. Software on the laptop (host) and why each piece is needed.*

| Component | What it is | Why it is needed |
| --- | --- | --- |
| Ubuntu 20.04 | The Linux operating system, here installed on a dedicated external SSD | TVM and the VTA tools are developed on Linux, and the course specifies this version so the build finds the libraries it expects |
| LLVM 10 | The compiler toolkit from Section 4.2 | TVM generates the board's CPU code through it, so it must be present when TVM is built |
| TVM v0.8.0 | The compiler, built from source | Built with LLVM, RPC, the graph executor, the profiler and the VTA functional simulator turned on |
| tvmenv | A Python virtual environment: a private folder of packages, separate from the system's Python | TVM v0.8 needs particular versions (for example numpy 1.23.5), and the ResNet-18 script needs MXNet and Pillow; keeping them separate means they cannot break, or be broken by, other software |

**Testing the laptop alone first.** The VTA functional simulator is a software model of the accelerator that runs on the laptop's CPU. It executes the same VTA instructions and gives the same results as the hardware, only much more slowly. If a test fails in the simulator, the problem is in the software setup; if it passes there but fails on the board, the problem is in the hardware or the connection. This split proved useful for Milestone 6 (Section 8.1).

### 5.2 The board

*Table 5. Software and files on the PYNQ-Z2 board.*

| Component | What it is | Why it is needed |
| --- | --- | --- |
| PYNQ v2.5 image | A Linux distribution for Zynq boards (Ubuntu 18.04 with Python 3.6), written to the micro-SD card | The ARM CPU needs an operating system to run the RPC server and the TVM runtime, and something has to load the FPGA; PYNQ provides both |
| Network link | An Ethernet cable from the board to the same router as the laptop | The two computers share no storage; the network carries every command, file and result |
| TVM runtime | The part of TVM that runs an already-compiled model, built on the board with the FPGA backend (USE_VTA_FPGA) turned on | It loads the compiled code, manages memory shared with the FPGA, and drives the VTA hardware |
| VTA bitstream | The file that configures the FPGA fabric as the VTA (1x16_i8w8a32_15_15_18_17.bit) | Without it the FPGA is blank and there is no accelerator to send work to |

**Booting the board.** The boot jumper is set to SD and the power jumper to USB. The SD card goes into the slot under the board, and the board is powered from the laptop through the PROG-UART micro-USB port. Its Ethernet port is connected to the router.

**The network.** The tutorial connects the board directly to the laptop with a cable and fixed addresses. That works too, but this project connected the board through a router instead: the board gets its address from the router, and the laptop finds it there and reaches it over SSH. A side benefit is that the board can download its own copy of TVM through the router.

**Building the runtime on the board.** The TVM source is placed on the board and the runtime is compiled there with the FPGA backend enabled. For this TVM release the tutorial requires a **two-pass build**: build once, clean, then build again. A first pass that ends in errors is expected.

### 5.3 Matching the configuration on both sides

The compiler lays out data and writes instructions for one exact hardware shape: block size, data widths and buffer sizes. That shape is written down in a small settings file, **vta_config.json**, and the laptop and the board each keep a copy. Both must describe the same shape as the bitstream, here the pynq configuration (a 1×16 block, int8 inputs and weights, int32 accumulators). The simulator test uses a separate setting (target "sim") and switches back to "pynq" before the board tests.

The board's RPC server compares the configuration the laptop sends with its own copy and rebuilds its runtime when they differ. When it does, it rewrites its copy in its own format, with the same settings but different spacing. A check on the configuration therefore has to compare the settings, not the exact text of the file.

### 5.4 The RPC link

**RPC (remote procedure call)** lets the laptop call functions that actually run on the board. Compiling is heavy work, so it stays on the laptop, and the board only runs the result. The RPC server is started on the board (port 9091) and needs administrator rights, because it loads the FPGA. The laptop connects, sends the bitstream and then the model, and gets the results back.

*Table 6. What each RPC call from the laptop makes the board do.*

| The laptop calls… | …and the board does |
| --- | --- |
| Program the FPGA with the VTA bitstream | Loads the bitstream, and the FPGA becomes the VTA |
| Upload the compiled model | Saves the file and loads it into the TVM runtime |
| Run the model on an input image | Runs the VTA layers on the FPGA and the rest on the ARM CPU |
| Fetch the output | Sends the prediction scores back to the laptop |

The pre-built bitstream itself is downloaded by the laptop the first time a test programs the FPGA, then sent to the board over this link.

## 6. Automating the setup and tests

After every milestone had been run by hand, the whole flow was packaged as one shell script, run_vta_pynq.sh, published with a README. Started once, by command or by double-clicking it, it takes a fresh Ubuntu 20.04 laptop and a freshly flashed board all the way to the ResNet-18 cat result and then the user's own images. The user only answers its questions.

### 6.1 What the script does

With no arguments, the script first lists what it is about to do and asks for one confirmation. It then runs these stages in order:

1. **Laptop packages.** Installs the build tools, LLVM, Python development files and a few network tools with the system package manager.
2. **TVM on the laptop.** Downloads TVM v0.8.0 with its submodules (including the VTA hardware files), turns on the five build options from Section 5.1, and compiles it.
3. **Python environment.** Creates tvmenv, installs the packages, and checks that Python can import TVM and VTA with LLVM and RPC enabled.
4. **Milestone 1.** Runs the two simulator tests on the laptop.
5. **Find the board.** Locates the board on the local network (Section 6.2).
6. **Board setup.** Sets up password-free SSH login, puts TVM on the board, and runs the two-pass runtime build.
7. **RPC server.** Starts the server on the board and waits until it answers.
8. **Milestones 2 to 8.** Checks that the laptop's and board's VTA settings match, then runs every FPGA test in order.
9. **Custom images.** Classifies each photo in a custom images folder on the FPGA (Section 7.3).

Each test's output is saved to its own log file, and a failed test is recorded as FAIL without stopping the run. Milestone 6 can therefore fail while Milestones 7 and 8 still run. Every stage can also be run by name on its own, for example only the FPGA tests.

The questions the user answers are:

- the one confirmation;
- the laptop's administrator password, for installing packages;
- on first use, a confirmation of the board's identity and SSH's own host-key question;
- the board password, once to copy an SSH key and once per run to start the RPC server.

### 6.2 Design choices

- **Safe to run again.** Every stage checks first and skips work that is already done, so a second run rebuilds nothing and only repeats the tests. An interrupted build is finished, a missing submodule is fetched, and each run's logs are kept in a new folder. Only one copy can run at a time.
- **Finds the board by itself.** A board's address is assigned by the router and can change, so it is not written into the script. The script tries, in order: the address it found last time, the host name the PYNQ image announces, and finally a scan of the local network for a device that answers SSH and serves a Jupyter page on port 9090, which every PYNQ image does.
- **Uses only the right board.** On first use the script shows the board's SSH host-key fingerprint and asks the user to confirm it. Host keys are created when the SD card is flashed, so they identify one physical board. After that, any other device, such as a classmate's PYNQ on the same network, is refused, and the password is never sent to it.
- **Protects the user's privacy.** The script writes nothing into its own folder. Addresses, fingerprints and logs are kept in a private folder in the user's home directory, so none of them can end up in the published repository. The board password is typed hidden and passed to the board only through SSH's input, never on a command line or in a file. Login uses a separate SSH key made only for the board.
- **Leaves nothing exposed.** The RPC server runs with administrator rights and has no login, so anyone on the network could send it work while it runs. The script stops the server at the end of any run that started it, including after an error or Ctrl+C.

## 7. Results

Seven of the eight milestones passed, including all three required ones (\*). Each milestone is a separate script from the TVM tutorials; the chapter numbers refer to the course tutorial.

*Table 7. Results of the eight milestone tests on the simulator and the FPGA.*

| Milestone | Test | Runs on | Tutorial | Result |
| --- | --- | --- | --- | --- |
| 1 | Functional simulator: vector add and convolution benchmark | Laptop only | Ch. 6 | Pass |
| 2\* | Program the FPGA over RPC | Board | Ch. 10 | Pass |
| 3 | Convolution benchmark on the FPGA | Board | Ch. 10 | Pass |
| 4 | Vector add | Board | Ch. 11 | Pass |
| 5 | Matrix multiply | Board | Ch. 12 | Pass |
| 6 | Blocked matrix multiply | Board | Ch. 13 | **Fail** (passes in the simulator) |
| 7\* | Single 2D convolution layer, checked against a CPU reference | Board | Ch. 14 | Pass |
| 8\* | ResNet-18 inference on a cat photo | Board | Ch. 15 | Pass |

### 7.1 What each test shows

- **Milestone 1** proves the toolchain works before any hardware is involved. The vector add ends with "Successful vector add test!" and the convolution benchmark prints a pass line for each layer. Any speed numbers here are simulator speed, not hardware speed.
- **Milestone 2\*** proves the laptop can reach the board over RPC and make it load the bitstream. The script prints nothing when it works; the board's log shows the FPGA being programmed. Every later test depends on this link.
- **Milestone 3** proves the programmed FPGA actually runs convolution layers, and reports each layer's measured throughput in GOPS (billions of operations per second).
- **Milestone 4** is the simplest complete computation: two vectors added by the VTA's ALU, which exercises the whole load, compute and store path.
- **Milestone 5** runs a matrix multiplication on the GEMM core, the VTA's main compute unit, and verifies the result.
- **Milestone 6** splits large matrices into blocks that fit the on-chip buffers and multiplies them block by block. On the FPGA its result did not match the CPU reference (Section 8.1).
- **Milestone 7\*** compiles one 2D convolution layer, runs it on the VTA and checks it against a reference computed on the CPU. It printed "Successful 2D convolution test!", showing that the accelerator computes correctly.
- **Milestone 8\*** runs the whole network end to end (next section).

### 7.2 ResNet-18 on the cat photo

ResNet-18 was compiled on the laptop and run on the board, with the middle layers on the VTA and the first convolution and final layers on the ARM CPU. Its top five predictions for the tutorial's cat photo were, in order: **tiger cat**, Egyptian cat, tabby, lynx and weasel. The first three are all ImageNet cat classes, so the result is correct. Inference took **815.35 ms per image**, as measured by the tutorial script.

### 7.3 Custom images

To check that the result was not specific to the tutorial's photo, the same compiled network classified six publicly available photos downloaded from the web. The tutorial script was copied with a few small changes: it reads the image path given to it instead of downloading the cat photo, converts every image to three colour channels (RGB), and no longer checks that a cat was found.

*Table 8. ResNet-18 predictions on the FPGA for the six custom images.*

| Photo | Top prediction | Next four predictions |
| --- | --- | --- |
| Church | church | monastery, palace, castle, bell cote |
| Hockey | hockey puck | broom, plunger, ladle, shovel |
| Monarch butterfly | monarch butterfly | admiral, ringlet, lycaenid, sulphur butterfly |
| Spider web | spider web | honeycomb, partridge, quail, bustard |
| Vizsla (dog) | vizsla | Rhodesian ridgeback, Weimaraner, Chesapeake Bay retriever, Ibizan hound |
| Chicken and waffles | plate | wooden spoon, ladle, chocolate sauce, pizza |

Five of the six top predictions name the subject exactly. The sixth is also reasonable: ImageNet has no "chicken and waffles" class, so the network described the scene with the closest classes it knows (plate, wooden spoon). Every image took between 815.42 and 817.10 ms, essentially the same time as the cat, as expected for a fixed network and fixed image size.

## 8. Discussion

### 8.1 Milestone 6: correct in the simulator, wrong on the FPGA

The blocked matrix multiply was the only test that failed. On the FPGA its output did not match the CPU reference, at every matrix size tried; in one run, 438 of the 1024 output elements were wrong. The same script passes in the functional simulator. The cause was not determined.

What the evidence does say:

- **The compiler side is not the problem.** The simulator runs the very same VTA instructions and gets the right answer, so the program TVM generated is correct. The difference lies somewhere on the board: the hardware, its runtime, or how data moves between the ARM's memory and the FPGA.
- **The board is not generally broken.** Milestones 5 and 7 also use the GEMM core and pass on the FPGA, and so does the full ResNet-18 network. Whatever goes wrong is specific to how this test uses the hardware.
- **It does not affect the other results.** Each milestone is an independent script that compiles and runs its own program, so a failure in Milestone 6 does not carry into Milestones 7 and 8.

Possible causes worth checking, none of them confirmed:

- A difference between how the tutorial's blocked schedule uses the buffers and dependency queues and what the pre-built bitstream expects.
- A problem with how the board shares memory between the ARM and the FPGA for this access pattern, so the FPGA reads data that is not up to date.
- A version difference between the pre-built bitstream and the TVM v0.8.0 runtime that only this test exposes.

Power-cycling the board and re-running did not change the outcome: the test still failed after a fresh boot. That makes a one-off glitch, such as a bad start-up state of the FPGA, unlikely, and points toward a systematic cause like those above. The next check would be to map which output positions are wrong, to see whether they line up with particular blocks.

### 8.2 Lessons learned

- **Test in the simulator first.** It separates software problems from hardware problems, and it is what showed that Milestone 6's fault lies on the board.
- **Both sides must agree on the configuration.** The compiler, the runtime and the bitstream all assume one hardware shape, and a mismatch causes failures that are hard to trace. Checking that agreement explicitly is worth the effort.

### 8.3 Limitations

- The hardware is the pre-built bitstream, so no changes to the accelerator itself were possible or measured.
- Only one network (ResNet-18) and one board were tested, and the course tutorial was written for the PYNQ-Z1 rather than the Z2.
- No CPU-only baseline was timed, so this report does not claim a speed-up from the accelerator; the 815 ms figure is the measured end-to-end inference time on the board.

## 9. Conclusion and future work

The project met its goal. TVM v0.8.0 compiled a trained ResNet-18 on a laptop, and the VTA accelerator, loaded onto the PYNQ-Z2's FPGA from the pre-built bitstream, ran it over RPC and classified the test image correctly in 815.35 ms. All three required milestones passed, along with four of the five additional tests. The one failure, the blocked matrix multiply, was narrowed down to the board side, because the identical program is correct in the simulator.

The work also produced a single, re-runnable script that reproduces the whole setup and every test from a fresh laptop and board, finds the board on the network by itself, and keeps the user's information private.

Natural next steps:

1. **Find the cause of the Milestone 6 failure**, starting with the check of which output positions are wrong (Section 8.1).
2. **Generate a custom bitstream.** The usual flow runs high-level synthesis (HLS) on the four VTA modules and then builds the full design in Vivado, starting from the block design in Section 3. A custom build would allow changing the configuration, for example the buffer sizes.
3. **Tune and measure performance.** TVM's auto-tuning (the last chapter of the course tutorial) can search for faster schedules for each layer, and a CPU-only run of the same network would show how much the VTA speeds it up.

## References

1. T. Moreau, T. Chen, L. Vega, J. Roesch, E. Yan, L. Zheng, J. Fromm, Z. Jiang, L. Ceze, C. Guestrin and A. Krishnamurthy, "A Hardware–Software Blueprint for Flexible Deep Learning Specialization," arXiv:1807.04188, 2019. [arxiv.org/abs/1807.04188](https://arxiv.org/abs/1807.04188)
2. T. Chen et al., "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning," OSDI 2018, arXiv:1802.04799. [arxiv.org/abs/1802.04799](https://arxiv.org/abs/1802.04799)
3. Apache TVM v0.8.0 source code and VTA tutorials. [github.com/apache/tvm/tree/v0.8.0](https://github.com/apache/tvm/tree/v0.8.0)
4. *TVM-VTA on PYNQ-Z1: Complete Lab Tutorial*, Version 2, Apache TVM v0.8.0 teaching edition (course material).
5. PYNQ-Z2 setup guide. [pynq.readthedocs.io](https://pynq.readthedocs.io)
6. AMD Vivado Design Suite HL WebPACK 2020.1 (free edition), used only to view the VTA block design.

## AI assistance

Claude Opus 5.5 and Claude Sonnet 5.5 (Anthropic) were used to help develop this project, including the setup script, its README, the presentation and this report. Using AI tools was permitted and encouraged by the course instructor.
