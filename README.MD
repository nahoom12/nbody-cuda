# N-Body Simulation: CPU vs CUDA

A gravitational N-body simulation written three ways, and benchmarked against each other:

1. **Sequential CPU** (C++), with an optional real-time OpenGL view
2. **Naive CUDA**: one GPU thread per particle, every read from global memory
3. **Tiled CUDA**: the same kernel, but particles are loaded in 256-particle tiles into shared memory, with an optional fast-math (`rsqrtf`) version

All versions do the same O(N²) all-pairs force calculation, so their results can be compared directly.

---

## Contents

- [Repository layout](#repository-layout)
- [The physics](#the-physics)
- [The three implementations](#the-three-implementations)
- [Requirements](#requirements)
- [Building and running](#building-and-running)
- [Running on Google Colab](#running-on-google-colab)
- [Results](#results)
- [Correctness checks](#correctness-checks)
- [Notes and known differences](#notes-and-known-differences)

---

## Repository layout

```
nbody-cuda/
├── include/
│   ├── nbody.h                 Particle struct (position, velocity, mass, acceleration)
│   ├── nbody_cuda.h            runCudaSimulation() + CudaBenchmarkResult
│   ├── nbody_cuda_tiled.h      runCudaSimulationTiled(), NBODY_TILE = 256
│   └── visualization.h         runVisualization()
├── src/
│   ├── nbody_cpu.cpp           CPU physics: calculateForces(), updateParticles()
│   ├── nbody_cuda.cu           Naive CUDA kernels + host driver
│   ├── nbody_cuda_tiled.cu     Tiled CUDA kernels (shared memory, optional rsqrtf)
│   ├── visualization.cpp       GLFW/OpenGL window that animates the CPU simulation
│   ├── main_cpu.cpp            CPU benchmark program (+ visualization)
│   ├── main.cpp                Naive CUDA benchmark program
│   └── main_tiled.cpp          CPU vs naive vs tiled vs tiled+rsqrtf comparison
├── nbody_benchmark_colab.ipynb Colab notebook: naive CUDA vs CPU
├── nbody_tiled_colab.ipynb     Colab notebook: all four versions, N up to 50,000
├── results/                    Benchmark CSVs (see "Results")
└── report/
    ├── Technical_Report.docx   Written report
    └── figures/                Timing, speedup and per-interaction plots
```

---

## The physics

Each particle `i` feels the gravitational pull of every other particle `j`:

```
                 G · mⱼ · (rⱼ − rᵢ)
aᵢ  =   Σ    ───────────────────────────
       j≠i    ( |rⱼ − rᵢ|² + ε² )^(3/2)
```

- **ε (epsilon) = 0.1** is a *softening* term. It stops the force from blowing up when two particles get very close, and it makes the self-term (`j = i`) exactly zero.
- **Integration** is semi-implicit (symplectic) Euler. Velocity is updated first, then position uses the new velocity:

  ```
  v += a · dt
  x += v · dt
  ```

### Simulation parameters

| Parameter | Value | Where |
|---|---|---|
| `G` | 1.0 | all mains |
| `epsilon` | 0.1 | all mains |
| `dt` | 0.001 | benchmarks (`0.01` in the visualization window) |
| `steps` | 100 | fixed in `main.cpp` / `main_cpu.cpp`, argument in `main_tiled.cpp` |
| `totalMass` | 1.0 (100 in `main_cpu.cpp`, see [notes](#notes-and-known-differences)) | mass per particle = `totalMass / N` |
| Random seed | 42 | `std::srand(42)`, so every run starts from the same state |

### Initial conditions

Particles are placed in a thin, rotating disc:

- radius `r` uniformly between 1 and 10, angle `θ` between 0 and 2π
- `z` within ±0.1 (thin disc)
- velocity is a rigid rotation `v = ω × r` with `ω = √(G·M / 10³)`

---

## The three implementations

### 1. Sequential CPU (`src/nbody_cpu.cpp`)

Two nested loops over all particle pairs, then a loop to update positions. This is the reference the GPU versions are compared against.

### 2. Naive CUDA (`src/nbody_cuda.cu`)

- One thread per particle, 256 threads per block, `⌈N / 256⌉` blocks.
- Each thread loops over all `N` particles and reads every one of them **from global memory**.
- Two kernels per time step: `calculateForcesCUDA` then `updateParticlesCUDA`.
- Data is copied to the GPU once, all steps run on the GPU, and the result is copied back once.

### 3. Tiled CUDA (`src/nbody_cuda_tiled.cu`)

Same idea as the naive version, but threads in a block **share** the work of reading particles.

Each block has one shared-memory array, `__shared__ float4 tile[256]` (x, y, z, mass packed into 16 bytes). The kernel walks through the particles 256 at a time:

```cpp
for (int base = 0; base < N; base += 256) {
    tile[threadIdx.x] = particles[base + threadIdx.x];   // 1. each thread loads ONE particle
    __syncthreads();                                     // 2. wait until the tile is full
    for (int k = 0; k < 256; k++)                        // 3. every thread uses all 256
        accumulate force from tile[k] into ax, ay, az;   //    (fast shared-memory reads)
    __syncthreads();                                     // 4. wait before overwriting the tile
}
write ax, ay, az for my particle;
```

Key points:

- **Block size = tile size = 256**, so there is exactly one thread per tile slot and the whole tile is filled in one step.
- **Number of tiles = ⌈N / 256⌉.** For N = 1000 that is 4: particles 0–255, 256–511, 512–767, 768–999.
- **The tile is overwritten every iteration.** Shared memory is small (about 48 KB per block by default), so all N particles can't be held at once. Once a tile has been used, its contribution is already added into the thread's `ax`, `ay`, `az` registers, so its slots can be reused. Each block uses only 4 KB, whatever N is.
- **Two barriers.** The first makes sure the tile is full before anyone reads it. The second makes sure everyone has finished reading before anyone overwrites it.
- **No early return.** Threads with `i ≥ N` stay in the loop (`active = false`) because every thread must reach `__syncthreads()`. Slots past the end (`j ≥ N`) are filled with zeros (mass 0), so they add no force.
- **Every block loads every particle**, because each block needs all N particles to compute forces on its own 256. A particle is therefore read from global memory once per block instead of once per thread.
- **Blocks are independent.** `__syncthreads()` only synchronizes threads inside one block. Blocks don't need to stay in step, because each has its own tile and writes results for different particles.

#### Fast-math variant (`FAST` template parameter)

`calculateForcesTiledCUDA<bool FAST>` is compiled twice. The host chooses which one to launch with the `fastMath` argument of `runCudaSimulationTiled(...)`:

| `FAST` | Computes `1 / r³` as | Notes |
|---|---|---|
| `false` | `G·m / powf(d², 1.5f)` | Same math as the naive and CPU versions |
| `true` | `inv = rsqrtf(d²); G·m·inv·inv·inv` | One hardware reciprocal-square-root plus two multiplies. Much faster, slightly less precise |

Because `FAST` is a template parameter, the unused branch is removed at compile time, so there is no branch inside the inner loop.

---

## Requirements

| What | For |
|---|---|
| `g++` with C++17 | CPU program |
| GLFW 3 + OpenGL (`libglfw3-dev`, `libgl-dev` on Ubuntu/Debian) | CPU program's visualization window |
| NVIDIA GPU + CUDA Toolkit (`nvcc`) | Naive and tiled CUDA programs |
| Google account | Optional: run the GPU code on a free Colab T4 GPU instead |

Ubuntu/Debian setup for the CPU program:

```bash
sudo apt install g++ libglfw3-dev libgl-dev
```

---

## Building and running

Run all commands from the repository root. Create the output folder first:

```bash
mkdir -p build
```

### CPU benchmark + visualization

`main_cpu.cpp` `#include`s `nbody_cpu.cpp` and `visualization.cpp` directly, so it is built from one file:

```bash
g++ -O2 -std=c++17 -Iinclude src/main_cpu.cpp -lglfw -lGL -o build/nbody_cpu

./build/nbody_cpu 1000            # N = 1000: benchmark, then open the window
./build/nbody_cpu 1000 --no-vis   # benchmark only (no window, e.g. over SSH)
```

| Argument | Default | Meaning |
|---|---|---|
| 1st | 500 | Number of particles `N` |
| 2nd | (none) | `--no-vis` skips the OpenGL window |

The window animates the disc live using the CPU physics. Close it to exit.

### Naive CUDA benchmark

```bash
nvcc -O2 -arch=native -std=c++17 -Iinclude src/main.cpp src/nbody_cuda.cu -o build/nbody_cuda

./build/nbody_cuda 5000           # N = 5000 (default 1000), 100 steps
```

It runs a 5-step warm-up first, then prints the kernel time and total time.

### Tiled CUDA comparison (main benchmark)

```bash
nvcc -O2 -arch=native -std=c++17 -Iinclude \
     src/main_tiled.cpp src/nbody_cuda.cu src/nbody_cuda_tiled.cu src/nbody_cpu.cpp \
     -o build/nbody_tiled

./build/nbody_tiled 10000 100 5000
```

| Argument | Default | Meaning |
|---|---|---|
| 1st | 1000 | Number of particles `N` |
| 2nd | 100 | Number of time steps |
| 3rd | 5000 | Largest N for which the slow CPU version is also run |

From the same starting state, it runs:

1. Naive CUDA
2. Tiled CUDA (`powf`)
3. Tiled CUDA + `rsqrtf`
4. CPU (only if `N ≤ cpuMax`)

Example output:

```
===== TILED CUDA BENCHMARK =====
Particles: 1000
Steps: 100
CPU time: ... ms
Naive kernel time: ... ms
Tiled kernel time: ... ms
Tiled + rsqrtf kernel time: ... ms
Diff tiled vs naive: ...
Diff rsqrtf vs naive: ...
Diff naive vs CPU: ...
================================
RESULT N=1000 cpu_ms=... naive_ms=... naive_total_ms=... tiled_ms=... ...
```

The last `RESULT` line is a single machine-readable line that the Colab notebook parses into a CSV.

### What the times mean

| Field | Measures |
|---|---|
| `kernelMs` / `*_ms` | GPU time for all steps, measured with CUDA events. Excludes memory copies |
| `totalMs` / `*_total_ms` | Wall-clock time for allocate + copy to GPU + all steps + copy back |
| `cpu_ms` | Wall-clock time of the CPU loop (`std::chrono::steady_clock`) |

> If `-arch=native` isn't supported by your `nvcc`, replace it with your GPU's architecture, e.g. `-arch=sm_75` for a T4.

---

## Running on Google Colab

No local GPU is needed. Both notebooks contain their own copy of the source code (written out with `%%writefile`), so they run on their own:

1. Open the notebook in Google Colab.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**.

| Notebook | What it does |
|---|---|
| `nbody_benchmark_colab.ipynb` | Naive CUDA vs CPU for N = 500, 1000, 2000, 5000. Downloads `benchmark_colab.csv` |
| `nbody_tiled_colab.ipynb` | CPU, naive, tiled and tiled + rsqrtf for N = 500 … 50,000. Prints a table, plots a log-log chart and downloads `benchmark_tiled.csv` |

> The notebooks hold a snapshot of the code. If you change a file in `src/` or `include/`, update the matching `%%writefile` cell too.

---

## Results

### Tiled benchmark (`results/benchmark_tiled.csv`, Colab, 100 steps, kernel time in ms)

| N | CPU | Naive CUDA | Tiled CUDA | Tiled + rsqrtf | Tiled vs naive | rsqrtf vs CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 796.4 | 40.50 | 28.51 | 5.96 | 1.42× | 134× |
| 1,000 | 3,231.9 | 55.15 | 34.52 | 6.77 | 1.60× | 478× |
| 2,000 | 15,033.6 | 117.68 | 70.19 | 13.14 | 1.68× | 1,144× |
| 5,000 | 87,275.9 | 241.70 | 125.57 | 23.00 | 1.92× | 3,795× |
| 10,000 | – | 461.48 | 284.84 | 55.56 | 1.62× | – |
| 20,000 | – | 1,118.00 | 942.02 | 225.15 | 1.19× | – |
| 50,000 | – | 7,376.71 | 5,710.46 | 1,422.37 | 1.29× | – |

`–` means the CPU run was skipped (`N > cpuMax`).

Main takeaways:

- **Any GPU version beats the CPU by a wide margin.** At N = 5,000 the naive kernel is about 360× faster than the CPU.
- **Tiling alone gives about 1.2–1.9×** over the naive kernel by replacing global-memory reads in the inner loop with shared-memory reads.
- **`rsqrtf` gives a further 4–5×** on top of tiling. Once memory is no longer the bottleneck, the expensive `powf` call is.

### Other result files

| File | Contents |
|---|---|
| `results/benchmark_tiled.csv` | The table above, including total times and accuracy differences |
| `results/naive_run1.csv`, `naive_run2.csv`, `naive_run3.csv` | Three Colab runs of naive CUDA vs CPU (N = 500–5,000) with kernel and total speedups |
| `results/benchmark.csv` | CPU-only timings on a local Intel i7-1365U (`g++ -O2`) |
| `results/cpu_local.csv` | Three repeated local CPU runs per N, with the final position of particle 0 |

The plots in `report/figures/` (`fig1_time.png`, `fig2_speedup.png`, `fig3_per_interaction.png`) and the full discussion are in `report/Technical_Report.docx`.

---

## Correctness checks

`main_tiled.cpp` runs every version from the **same** starting particles and prints the largest difference in any position coordinate (`maxDiff`) after all steps:

| Comparison | Result in `benchmark_tiled.csv` |
|---|---|
| Tiled vs naive | `0.0` for every N, so the results are identical |
| Tiled + rsqrtf vs naive | between `7e-12` and `2.4e-07`, which is only floating-point rounding |

The CPU and naive GPU results are also compared (`Diff naive vs CPU`) whenever the CPU version runs.

---

## Notes and known differences

- **`totalMass` differs in `main_cpu.cpp`.** It is set to `100` there (which gives a livelier visualization), while `main.cpp`, `main_tiled.cpp` and the notebooks use `1.0`. CPU timings aren't affected, but positions from `main_cpu.cpp` won't match the GPU programs.
- **Self-interaction.** The CPU and naive kernels skip `j == i`. The tiled kernel doesn't need to skip it, because with softening the self-term is exactly zero (`dx = dy = dz = 0`).
- **Memory layout.** Particles are stored as an array of structs (`Particle[]`, 40 bytes each). Splitting positions into a separate `float4` array would make the tile loads fully coalesced, which is a possible next optimization.
- **Accuracy.** Everything uses single precision (`float`).
- **Notebook copies.** The notebooks contain their own copy of the code; see [Running on Google Colab](#running-on-google-colab).
