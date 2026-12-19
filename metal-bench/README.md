# Metal SwiGLU benchmark

Run `./run.sh` on a Mac with Metal, Xcode command-line tools, and Rust 1.85 or later. The script removes its temporary build directory.

The benchmark uses synthetic FP32 gate and value arrays. Each array has 19,968 values per token. The preceding Glimmer projections have an input width of 6,656.

The fused path computes SiLU and multiplies its result by the value in one Metal dispatch. The separate path uses two serial dispatches and a Metal buffer for the SiLU result. Both paths use the same arrays and the same SiLU expression.

The Rust host compares all output values with an FP64 CPU reference. It uses five warmup command buffers and 31 timed command buffers per variant. It alternates the variant order for each sample.

[Results](results.txt) show median times from an Apple M4 Pro. The GPU column uses Metal command-buffer timestamps. Wall time includes command encoding, submission, and the CPU wait. Each command buffer can run the epilogue multiple times on the same arrays. The script divides the time by the number of repetitions.

The test excludes the matrix multiplications, weight loads, and the rest of inference. Repeated dispatches can reuse cached data.
