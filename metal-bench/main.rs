use std::{
    ffi::{CString, c_char, c_int, c_void},
    ptr::{self, NonNull},
    time::Instant,
};

const PROJECTION_INPUT_WIDTH: usize = 6_656;
const PROJECTION_OUTPUT_WIDTH: usize = 19_968;
const SAMPLES: usize = 31;

unsafe extern "C" {
    fn metal_bench_create(
        source_path: *const c_char,
        gate: *const f32,
        value: *const f32,
        count: usize,
    ) -> *mut c_void;
    fn metal_bench_destroy(handle: *mut c_void);
    fn metal_bench_run(
        handle: *mut c_void,
        fused: c_int,
        repetitions: usize,
        gpu_seconds: *mut f64,
        output: *mut f32,
    ) -> c_int;
}

struct MetalBench {
    handle: NonNull<c_void>,
    count: usize,
}

impl MetalBench {
    fn new(source_path: &CString, gate: &[f32], value: &[f32]) -> Self {
        assert_eq!(gate.len(), value.len());
        let handle = unsafe {
            metal_bench_create(
                source_path.as_ptr(),
                gate.as_ptr(),
                value.as_ptr(),
                gate.len(),
            )
        };
        Self {
            handle: NonNull::new(handle).expect("Metal benchmark setup failed"),
            count: gate.len(),
        }
    }

    fn run(&self, fused: bool, repetitions: usize, output: Option<&mut [f32]>) -> (f64, f64) {
        let output = output.map_or(ptr::null_mut(), |buffer| {
            assert_eq!(buffer.len(), self.count);
            buffer.as_mut_ptr()
        });
        let mut gpu_seconds = 0.0;
        let start = Instant::now();
        let success = unsafe {
            metal_bench_run(
                self.handle.as_ptr(),
                c_int::from(fused),
                repetitions,
                &mut gpu_seconds,
                output,
            )
        };
        assert_eq!(success, 1, "Metal benchmark command failed");
        assert!(gpu_seconds > 0.0, "Metal returned no GPU timing");
        let microseconds_per_run = 1e6 / repetitions as f64;
        (
            gpu_seconds * microseconds_per_run,
            start.elapsed().as_secs_f64() * microseconds_per_run,
        )
    }
}

impl Drop for MetalBench {
    fn drop(&mut self) {
        unsafe { metal_bench_destroy(self.handle.as_ptr()) };
    }
}

fn input(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state >> 8) as f32 / (1 << 24) as f32 * 16.0 - 8.0
}

fn verify(bench: &MetalBench, gate: &[f32], value: &[f32], repetitions: usize) {
    let mut separate = vec![0.0_f32; gate.len()];
    let mut fused = vec![0.0_f32; gate.len()];
    bench.run(false, repetitions, Some(&mut separate));
    bench.run(true, repetitions, Some(&mut fused));

    let mut max_cpu_error = 0.0_f64;
    let mut max_kernel_error = 0.0_f32;
    for index in 0..gate.len() {
        let gate = f64::from(gate[index]);
        let expected = gate / (1.0 + (-gate).exp()) * f64::from(value[index]);
        for actual in [separate[index], fused[index]] {
            let error = (f64::from(actual) - expected).abs();
            assert!(
                error <= 2e-6 + 2e-6 * expected.abs(),
                "output {index}: expected {expected}, got {actual}"
            );
            max_cpu_error = max_cpu_error.max(error);
        }
        max_kernel_error = max_kernel_error.max((fused[index] - separate[index]).abs());
    }
    println!(
        "Maximum absolute error: {max_cpu_error:.3e} vs CPU, {max_kernel_error:.3e} across GPU variants"
    );
}

#[derive(Default)]
struct Timings {
    gpu: Vec<f64>,
    wall: Vec<f64>,
}

impl Timings {
    fn add(&mut self, (gpu, wall): (f64, f64)) {
        self.gpu.push(gpu);
        self.wall.push(wall);
    }

    fn report(&mut self, method: &str) -> (f64, f64) {
        self.gpu.sort_unstable_by(f64::total_cmp);
        self.wall.sort_unstable_by(f64::total_cmp);
        let gpu_median = self.gpu[SAMPLES / 2];
        let wall_median = self.wall[SAMPLES / 2];
        println!(
            "{method:>8}: GPU {gpu_median:8.3} us [{:.3}, {:.3} IQR], wall {wall_median:8.3} us",
            self.gpu[SAMPLES / 4],
            self.gpu[3 * SAMPLES / 4],
        );
        (gpu_median, wall_median)
    }
}

fn main() {
    let source_path = CString::new(
        std::env::args()
            .nth(1)
            .expect("expected path to kernels.metal"),
    )
    .expect("invalid kernel source path");
    println!(
        "SwiGLU FP32 after two projections, K={PROJECTION_INPUT_WIDTH}, N={PROJECTION_OUTPUT_WIDTH}"
    );
    println!("Projection matrix multiply excluded. Each result is per epilogue.");

    // Use repeated submissions to approximate single-token wait latency, and
    // use batched dispatches to amortize submission overhead separately.
    for (tokens, repetitions) in [(1, 1), (1, 128), (32, 32), (256, 8)] {
        let count = tokens * PROJECTION_OUTPUT_WIDTH;
        println!(
            "\n{tokens} token(s), {repetitions} epilogue(s) per command buffer, {SAMPLES} samples per variant"
        );
        let mut state = 0x021a_9f3d;
        let gate: Vec<f32> = (0..count).map(|_| input(&mut state)).collect();
        let value: Vec<f32> = (0..count).map(|_| input(&mut state)).collect();
        let bench = MetalBench::new(&source_path, &gate, &value);
        verify(&bench, &gate, &value, repetitions);

        for _ in 0..5 {
            bench.run(true, repetitions, None);
            bench.run(false, repetitions, None);
        }

        let mut fused = Timings::default();
        let mut separate = Timings::default();
        for sample in 0..SAMPLES {
            if sample % 2 == 0 {
                fused.add(bench.run(true, repetitions, None));
                separate.add(bench.run(false, repetitions, None));
            } else {
                separate.add(bench.run(false, repetitions, None));
                fused.add(bench.run(true, repetitions, None));
            }
        }

        let (fused_gpu, fused_wall) = fused.report("fused");
        let (separate_gpu, separate_wall) = separate.report("separate");
        println!(
            "Separate/fused median ratios: {:.2}x GPU, {:.2}x wall",
            separate_gpu / fused_gpu,
            separate_wall / fused_wall,
        );
    }
}
