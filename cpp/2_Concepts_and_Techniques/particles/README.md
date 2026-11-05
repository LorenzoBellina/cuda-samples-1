# particles - Particles

## Description

This sample uses CUDA to simulate and visualize a large set of particles and their physical interaction.  Adding "-particles=<N>" to the command line will allow users to set # of particles for simulation.  This example implements a uniform grid data structure using either atomic operations or a fast radix sort from the Thrust library

## Key Concepts

Graphics Interop, Data Parallel Algorithms, Physically-Based Simulation, Performance Strategies

## Supported SM Architectures

[SM 5.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 5.2 ](https://developer.nvidia.com/cuda-gpus)  [SM 5.3 ](https://developer.nvidia.com/cuda-gpus)  [SM 6.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 6.1 ](https://developer.nvidia.com/cuda-gpus)  [SM 7.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 7.2 ](https://developer.nvidia.com/cuda-gpus)  [SM 7.5 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.6 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.7 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.9 ](https://developer.nvidia.com/cuda-gpus)  [SM 9.0 ](https://developer.nvidia.com/cuda-gpus)

## Supported OSes

Linux, Windows

## Supported CPU Architecture

x86_64, armv7l

## CUDA APIs involved

### [CUDA Runtime API](http://docs.nvidia.com/cuda/cuda-runtime-api/index.html)
cudaGraphicsUnmapResources, cudaMemcpy, cudaFree, cudaGraphicsResourceGetMappedPointer, cudaGraphicsMapResources, cudaDeviceSynchronize, cudaMemset, cudaMemcpyToSymbol, cudaGraphicsGLRegisterBuffer, cudaGraphicsUnregisterResource, cudaMalloc, cudaInit, cudaGLInit

## Dependencies needed to build/run
[X11](../../../README.md#x11), [OpenGL](../../../README.md#opengl), [Freeglut](../../../README.md#freeglut), [GLEW](../../../README.md#glew)

## Prerequisites

Download and install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) for your corresponding platform.
Make sure the dependencies mentioned in [Dependencies]() section above are installed.

## References (for more details)

[whitepaper](./doc/particles.pdf)

## Benchmark options (project extensions)

Headless runs use `-benchmark`; the options below are added on top of the original `-n`, `-grid`, `-i`.

| Option | Default | Meaning |
|---|---|---|
| `-mode=<name>` | `base` | collision kernel variant: `base` = original sync-free gather kernel, `ldg` = same with `const __restrict__` + `__ldg` (read-only data cache), `smem` = neighbour positions of the block cached in shared memory; atomic variants: `scatter` = each thread adds its force to its neighbours with `atomicAdd`, `half` = half-shell (each contact pair computed once, `atomicAdd` on both particles), `half-smem` = `half` with `atomicAdd_block` on a shared memory accumulator for pairs inside the block, `half-warp` = `half` with warp-aggregated atomics (cooperative groups) |
| `-block=<k>` | `64` | threads per block of the collision kernel (multiple of 32) |
| `-smemcap=<k>` | `10 * block` | `smem` only: shared memory per block, in particle positions (16 bytes each, at most 6320 = 99 KB) |
| `-warmup=<k>` | `10` | warm-up steps; the system is then reset to the same initial state |
| `-dump=<file>` | | write the final positions (float4 per particle) |
| `-compare=<file>` | | compare the final positions with a dump, exit code 1 if any particle differs more than `-tol` |
| `-tol=<x>` | `1e-3` | per-component position tolerance for `-compare` |
| `-backend=<b>` | `gpu` | `gpu` (CUDA) or `omp` (CPU, OpenMP version of the same algorithm, `particleSystem_omp.cpp`) |
| `-threads=<k>` | all cores | OpenMP threads (same as `OMP_NUM_THREADS`) |
| `-schedule=<kind>[:<chunk>]` | `static` | OpenMP schedule of the collide loop (`static`, `dynamic`, `guided`), which uses `schedule(runtime)` |
| `-sort=<s>` | `std` | OpenMP sort phase: `std` = serial `std::sort` (Step 1 reference, CSV mode `base`), `radix` = parallel LSD radix sort (CSV mode `radix`) |

Each run prints the mean GPU time of every phase (integrate, hash, sort, reorder, collide), measured with
CUDA events without synchronizing inside the loop, and a `CSV,...` line to collect results with `grep "^CSV"`.

Example: validate a variant against the baseline (use few iterations: the system is chaotic and float
differences grow over time).

```
particles -benchmark -n=65536 -i=50 -dump=base.bin
particles -benchmark -n=65536 -i=50 -mode=<variant> -compare=base.bin
```

`ldg` and `smem` sum the forces in the same order as `base` and give bit-identical results (`-tol=0`).
The `smem` kernel copies, for each block, the 9 contiguous strips of sorted particles that contain the
neighbour cells of its particles (one strip per `dz, dy` pair, found by binary search on the sorted hashes)
and reads positions from shared memory; blocks whose strips do not fit read from global memory. With
`-mode=smem` the benchmark also prints a `SMEM,...` line: fraction of blocks served by shared memory and
neighbour position loads of the gather loop in `base` versus global loads of `smem` (host-side replay of
the last frame).

The atomic variants accumulate forces in a separate array (cleared before the kernel) and a second kernel
writes the new velocities; both are included in the collide time. They add the same force terms as `base`
(Newton's third law holds exactly in floating point for the DEM force), but in an order that depends on
scheduling, so they match `base` only within rounding: use a tolerance with `-compare` (max position
difference ~1e-7 after 10 steps, growing over time because of the chaotic dynamics). They also print an
`ATOMIC,...` line: contact pairs of the last frame and the resulting per-thread `atomicAdd` operations per
frame in global and shared memory (host-side replay; for `half-warp` the count is before aggregation).

The OpenMP backend gives bit-identical results for any number of threads and schedule, and matches the GPU
within rounding (max position difference ~1e-5 after 25 steps, ~1e-3 after 50 because of the chaotic dynamics).
`-sort=radix` replaces the serial sort with a parallel, stable radix sort on the cell hash (per-thread
histograms, exclusive prefix sum, scatter; 2 passes of 9 bits with the 64^3 grid) and gives the same
bit-identical results.
`scaling_omp.ps1` runs the strong and weak scaling series and writes them to a CSV file (`-Sort radix` for the
parallel sort).
On Windows the OpenMP backend is built with `/openmp:llvm` (OpenMP 3.x runtime, needed by `omp_set_schedule`);
CMake copies `libomp140.x86_64.dll` next to the executable.
