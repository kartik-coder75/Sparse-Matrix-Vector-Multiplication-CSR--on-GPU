# Sparse Matrix-Vector Multiplication (CSR) on the GPU

Course project for **Parallel and GPU Computing (26ECAC304)**.

We implement sparse matrix-vector multiplication (SpMV) in CUDA using the CSR format, write two GPU kernels (scalar and vector), compare them with NVIDIA's cuSPARSE library, and study how row length and irregular memory access affect speed. Everything runs on a free Google Colab GPU (Tesla T4).

**Authors:** [Arun Hadimani](https://github.com/Arunh8623)

## Contents

- [Aim](#aim)
- [Background](#background)
- [What we built](#what-we-built)
- [Repository layout](#repository-layout)
- [How to run it](#how-to-run-it)
- [Method](#method)
- [Results](#results)
- [Analysis](#analysis)
- [Limitations](#limitations)
- [Industry relevance](#industry-relevance)

## Aim

Implement SpMV on the GPU, check it against a CPU reference, and study how irregular memory access affects speed.

## Background

### SpMV

Multiplying a matrix `A` by a vector `x` gives a vector `y`. Each entry is a row of `A` multiplied element by element with `x` and summed:

```
y[row] = A[row][0]*x[0] + A[row][1]*x[1] + ...
```

A matrix is **sparse** when almost all of its entries are zero (a social network, a physics grid, a user-item table). Storing the zeros wastes memory and bandwidth: a dense 1M x 1M float matrix takes 4 TB, while the same matrix with 8 non-zeros per row needs about 68 MB when only the non-zeros are stored.

### CSR (Compressed Sparse Row)

CSR stores three arrays. For this 4x4 matrix:

```
[5 0 0 1]
[0 2 0 0]
[0 0 0 0]
[3 0 4 6]
```

| Array | Contents | Meaning |
|---|---|---|
| `values` | `[5, 1, 2, 3, 4, 6]` | the non-zeros, row by row |
| `col_idx` | `[0, 3, 1, 0, 2, 3]` | the column of each value |
| `row_ptr` | `[0, 2, 3, 3, 6]` | row `i` is `values[row_ptr[i] .. row_ptr[i+1]-1]` |

Row 3 spans positions 3 to 5 (`row_ptr[3]=3`, `row_ptr[4]=6`), so `y[3] = 3*x[0] + 4*x[2] + 6*x[3]`. The empty row 2 appears as `row_ptr[2] = row_ptr[3]`.

The inner loop of every kernel is `sum += values[j] * x[col_idx[j]]`. Because `col_idx[j]` jumps around, the reads from `x` are **irregular**. This is what the project studies.

### GPU ideas used

- Threads run in **warps** of 32 that execute together. If one thread in a warp has more work, the others wait.
- **Coalesced access:** when a warp's 32 threads read 32 neighbouring addresses, the hardware serves them in few memory transactions. Scattered reads (uncoalesced) need many.
- SpMV does about 2 floating-point operations per 12 bytes it reads, so it is **memory-bound**: bandwidth, not arithmetic, limits it.

## What we built

| Piece | Description |
|---|---|
| Matrix generator | 10 CSR test matrices with different sizes and row-length patterns |
| CPU reference | Plain loop over CSR with double accumulation, used to verify every GPU result |
| **Scalar kernel** | One thread per row |
| **Vector kernel** | One warp per row: the 32 lanes stride through the row, then combine partial sums with a warp shuffle (`__shfl_down_sync`) |
| cuSPARSE | `cusparseSpMV` (default algorithm) as a library baseline |
| Timing | CUDA events, 10 warm-up launches, then the average of 100 launches (host-to-device copies excluded) |
| Metrics | time (ms), effective GB/s, GFLOP/s |

**Scalar kernel** (suits short rows):

```cuda
__global__ void spmv_scalar(int n, const int* rp, const int* ci,
                            const float* v, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.f;
        for (int j = rp[row]; j < rp[row + 1]; j++) sum += v[j] * x[ci[j]];
        y[row] = sum;
    }
}
```

Problems: load imbalance (a warp waits for its longest row) and uncoalesced access (neighbouring threads read memory a whole row apart).

**Vector kernel** (suits long rows):

```cuda
__global__ void spmv_vector(int n, const int* rp, const int* ci,
                            const float* v, const float* x, float* y) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    if (warp < n) {
        float sum = 0.f;
        for (int j = rp[warp] + lane; j < rp[warp + 1]; j += 32) sum += v[j] * x[ci[j]];
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) y[warp] = sum;
    }
}
```

It improves coalescing (the lanes read consecutive entries) and shares a long row among 32 threads. On short rows most lanes are idle.

## Repository layout

```
.
├── README.md
├── src/spmv.cu                     CUDA program: generator, CPU check, kernels, cuSPARSE, timing
├── notebook/SpMV_CSR_GPU.ipynb     Colab notebook that runs everything end to end
├── scripts/plot_results.py         Rebuilds the table and the row-length plot from the CSV
├── results/
│   ├── results.csv                 Results of the T4 run (30 rows)
│   ├── console_output.txt          Raw program output of the same run
│   └── row_length.png              Row-length plot generated from the CSV
├── slides/SpMV_CSR_GPU.pptx        Presentation (6 slides)
└── screenshots/                    Screenshots from the Colab run
```

## How to run it

### Option A: Colab notebook (recommended)

1. Open `notebook/SpMV_CSR_GPU.ipynb` in [Google Colab](https://colab.research.google.com/) (File > Upload notebook, or open it from GitHub).
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run all cells. The run takes about a minute because the CPU builds and checks the matrices.

### Option B: command line on any machine with an NVIDIA GPU

```bash
nvcc -O3 -arch=sm_75 src/spmv.cu -o spmv -lcusparse   # change sm_75 to match your GPU
./spmv                                                # prints the table, writes results.csv
```

To redraw the plot from the repository's CSV:

```bash
pip install pandas matplotlib
python scripts/plot_results.py
```

## Method

- **Test GPU:** Tesla T4, CUDA 13.0, compiled with `-arch=sm_75`. Float values and 32-bit indices.
- **Matrices** (square, random column positions, fixed seed 42):

| Group | Matrices | Purpose |
|---|---|---|
| Row length | 2, 4, 16, 32, 128, 512 non-zeros per row (uniform) | effect of row length |
| Imbalance | power-law row lengths, average about 16, longest row 5,399 | load imbalance |
| Size | 10K, 100K, 1M rows with 8 per row | effect of matrix size |

- **Correctness:** every GPU result is compared to the CPU reference using relative error, with a pass threshold of 1e-3.
- **GFLOP/s** = 2 x non-zeros / time.
- **GB/s** = (12 x non-zeros + 8 x rows + 4) bytes / time. This is an *effective* figure, an estimate of the data each kernel must move (value, column index and one read of `x` per non-zero, plus row pointers and output). It is not measured DRAM bandwidth, because reads of `x` often hit cache.

## Results

All 30 runs match the CPU reference (maximum relative error about 2e-6). GFLOP/s for each kernel, with the fastest in **bold**:

| Matrix | Rows | Non-zeros | Scalar | Vector | cuSPARSE |
|---|---:|---:|---:|---:|---:|
| short_len2 | 1,000,000 | 1,999,999 | 12.38 | 2.55 | **13.25** |
| short_len4 | 1,000,000 | 3,999,997 | 16.07 | 5.96 | **17.93** |
| mid_len16 | 500,000 | 7,999,884 | **35.75** | 22.08 | 28.17 |
| mid_len32 | 500,000 | 15,999,440 | 12.67 | **29.89** | 28.13 |
| long_len128 | 200,000 | 25,591,813 | 16.94 | **35.19** | 29.49 |
| long_len512 | 50,000 | 25,470,120 | 17.03 | **36.44** | 30.05 |
| powerlaw_avg16 | 500,000 | 7,752,644 | 18.41 | 19.93 | **28.58** |
| size10k_len8 | 10,000 | 79,968 | **19.89** | 13.15 | 10.91 |
| size100k_len8 | 100,000 | 799,972 | **35.53** | 13.88 | 28.75 |
| size1M_len8 | 1,000,000 | 7,999,965 | 15.20 | 9.91 | **21.86** |

Full times (ms) and GB/s for every kernel are in [`results/results.csv`](results/results.csv).

![Effect of row length on SpMV performance](screenshots/row_length_plot.png)

## Analysis

1. **Scalar wins on short rows, vector wins on long rows.** The crossover lies between 16 and 32 non-zeros per row. At 2 per row scalar reaches 12.4 GFLOP/s against 2.6 for vector, because a warp assigned a 2-entry row leaves 30 of 32 lanes idle. At 512 per row vector reaches 36.4 against 17.0 for scalar, because its lanes read consecutive memory (coalesced) while scalar threads read far apart.
2. **Load imbalance hurts scalar.** On the power-law matrix (average 15.5 per row, longest row 5,399) scalar falls from 35.8 GFLOP/s (uniform, 16 per row) to 18.4. One thread is stuck on a huge row while its warp-mates wait. Vector degrades less (22.1 to 19.9) and cuSPARSE holds at 28.6 because it adapts to the matrix.
3. **SpMV is memory-bound.** The best runs reach about 220 GB/s of the T4's roughly 320 GB/s peak, but only about 36 GFLOP/s of a peak near 8,000 GFLOP/s. That is under 0.5% of compute peak, so bandwidth and access pattern decide the speed.
4. **cuSPARSE is the most consistent, not always the fastest.** It beats both hand-written kernels on the very short rows, the power-law matrix and the 1M-row matrix, but loses to vector on long rows and to scalar on the 10K and 100K matrices.
5. **Matrix size matters.** With 8 non-zeros per row, scalar is slow at 10K rows (too little work to fill the GPU), fastest at 100K and slower again at 1M.

## Limitations

- **Hypotheses we did not profile.** The scalar peak at 16 non-zeros per row and its drop at 32 may be an L1 cache footprint effect, and the drop at 1M rows may be because `x` (4 MB) no longer fits in the T4's L2 cache. We did not verify either with a profiler such as Nsight Compute.
- **GB/s is an estimate** (see [Method](#method)). Values above the DRAM peak are possible when `x` is served from cache.
- The generator removes duplicate column indices, so the 512-per-row matrix averages 509.4 and other non-zero counts are slightly below rows x row length.
- Results come from one Colab T4 session. Colab GPUs differ between sessions, so absolute numbers will vary, though the trends should hold.
- Only float (single precision), one matrix structure family (random columns) and no real-world matrices were tested.

## Industry relevance

SpMV is the core operation behind scientific simulation (finite-element and finite-difference solvers), graph analytics (each PageRank iteration is an SpMV over the link matrix) and large recommendation models (sparse user-item and feature matrices). Choosing a kernel by row-length distribution, or using a library such as cuSPARSE that does it automatically, is a real design decision in these systems.

## References

- NVIDIA CUDA Toolkit documentation, <https://docs.nvidia.com/cuda/>
- NVIDIA cuSPARSE documentation, <https://docs.nvidia.com/cuda/cusparse/>
- N. Bell and M. Garland, *Efficient Sparse Matrix-Vector Multiplication on CUDA*, NVIDIA Technical Report NVR-2008-004, 2008 (introduces the scalar and vector CSR kernels).
