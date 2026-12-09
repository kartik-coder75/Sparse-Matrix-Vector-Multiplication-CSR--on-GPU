// SpMV (CSR) on the GPU: scalar kernel, vector (warp-per-row) kernel, cuSPARSE reference.
// Generates 10 test matrices, checks every GPU result against a CPU reference,
// times kernels with CUDA events and writes results.csv.
//
// Build:  nvcc -O3 -arch=sm_75 spmv.cu -o spmv -lcusparse     (sm_75 = Tesla T4)
// Run:    ./spmv
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <cuda_runtime.h>
#include <cusparse.h>

#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA error: %s (line %d)\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
#define CKS(x) do{cusparseStatus_t s=(x); if(s!=CUSPARSE_STATUS_SUCCESS){printf("cuSPARSE error %d (line %d)\n",(int)s,__LINE__);exit(1);}}while(0)

struct CSR { int n, nnz; std::vector<int> rp, ci; std::vector<float> v; };

// mode 0: every row has exactly `param` entries (uniform)
// mode 1: power-law row lengths (Pareto, alpha=2) with mean about `param`
CSR make_matrix(int n, int mode, double param, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> col(0, n - 1);
    std::uniform_real_distribution<float> val(0.f, 1.f);
    std::uniform_real_distribution<double> u01(1e-9, 1.0);
    CSR A; A.n = n; A.rp.assign(n + 1, 0);
    std::vector<int> tmp;
    for (int r = 0; r < n; r++) {
        int len;
        if (mode == 0) len = (int)param;
        else { len = (int)((param / 2.0) / sqrt(u01(rng))); if (len > 20000) len = 20000; }
        if (len > n) len = n;
        tmp.resize(len);
        for (auto &c : tmp) c = col(rng);
        std::sort(tmp.begin(), tmp.end());
        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());   // drop duplicate columns
        for (int c : tmp) { A.ci.push_back(c); A.v.push_back(val(rng)); }
        A.rp[r + 1] = (int)A.ci.size();
    }
    A.nnz = (int)A.ci.size();
    return A;
}

// CPU reference (double accumulation)
void spmv_cpu(const CSR &A, const std::vector<float> &x, std::vector<double> &y) {
    for (int r = 0; r < A.n; r++) {
        double s = 0;
        for (int j = A.rp[r]; j < A.rp[r + 1]; j++) s += (double)A.v[j] * x[A.ci[j]];
        y[r] = s;
    }
}

// ---- Kernel 1: scalar CSR, one thread per row ----
__global__ void spmv_scalar(int n, const int *rp, const int *ci, const float *v,
                            const float *x, float *y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.f;
        for (int j = rp[row]; j < rp[row + 1]; j++) sum += v[j] * x[ci[j]];
        y[row] = sum;
    }
}

// ---- Kernel 2: vector CSR, one warp per row + warp shuffle sum ----
__global__ void spmv_vector(int n, const int *rp, const int *ci, const float *v,
                            const float *x, float *y) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    if (warp < n) {
        float sum = 0.f;
        for (int j = rp[warp] + lane; j < rp[warp + 1]; j += 32) sum += v[j] * x[ci[j]];
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) y[warp] = sum;
    }
}

// CUDA-event timing: 10 warm-up launches, then the average of `iters` launches
template <class F> float time_ms(F f, int iters = 100) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 10; i++) f();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}

struct Spec { const char *name; int n; int mode; double p; };

int main() {
    Spec specs[] = {
        {"short_len2",       1000000, 0, 2},
        {"short_len4",       1000000, 0, 4},
        {"mid_len16",         500000, 0, 16},
        {"mid_len32",         500000, 0, 32},
        {"long_len128",       200000, 0, 128},
        {"long_len512",        50000, 0, 512},
        {"powerlaw_avg16",    500000, 1, 16},
        {"size10k_len8",       10000, 0, 8},
        {"size100k_len8",     100000, 0, 8},
        {"size1M_len8",      1000000, 0, 8},
    };
    FILE *csv = fopen("results.csv", "w");
    fprintf(csv, "matrix,rows,nnz,avg_len,max_len,kernel,ms,GBps,GFLOPs,max_rel_err,check\n");

    cusparseHandle_t h; CKS(cusparseCreate(&h));
    const int BS = 128;

    for (auto &s : specs) {
        CSR A = make_matrix(s.n, s.mode, s.p, 42);
        int n = A.n, nnz = A.nnz, maxlen = 0;
        for (int r = 0; r < n; r++) maxlen = std::max(maxlen, A.rp[r + 1] - A.rp[r]);

        std::mt19937 rng(7); std::uniform_real_distribution<float> u(0.f, 1.f);
        std::vector<float> x(n); for (auto &e : x) e = u(rng);
        std::vector<double> yref(n); spmv_cpu(A, x, yref);

        int *d_rp, *d_ci; float *d_v, *d_x, *d_y;
        CK(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CK(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CK(cudaMalloc(&d_v,  nnz * sizeof(float)));
        CK(cudaMalloc(&d_x,  n * sizeof(float)));
        CK(cudaMalloc(&d_y,  n * sizeof(float)));
        CK(cudaMemcpy(d_rp, A.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ci, A.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v,  A.v.data(),  nnz * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x,  x.data(),    n * sizeof(float), cudaMemcpyHostToDevice));

        // cuSPARSE setup
        cusparseSpMatDescr_t mat; cusparseDnVecDescr_t vx, vy;
        CKS(cusparseCreateCsr(&mat, n, n, nnz, d_rp, d_ci, d_v, CUSPARSE_INDEX_32I,
                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        CKS(cusparseCreateDnVec(&vx, n, d_x, CUDA_R_32F));
        CKS(cusparseCreateDnVec(&vy, n, d_y, CUDA_R_32F));
        float alpha = 1.f, beta = 0.f; size_t bsz = 0; void *buf = nullptr;
        CKS(cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta,
                                    vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &bsz));
        CK(cudaMalloc(&buf, bsz > 0 ? bsz : 1));

        int gridS = (n + BS - 1) / BS;
        long long thr = (long long)n * 32;
        int gridV = (int)((thr + BS - 1) / BS);

        auto runScalar = [&]() { spmv_scalar<<<gridS, BS>>>(n, d_rp, d_ci, d_v, d_x, d_y); };
        auto runVector = [&]() { spmv_vector<<<gridV, BS>>>(n, d_rp, d_ci, d_v, d_x, d_y); };
        auto runCusp   = [&]() { cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx,
                                              &beta, vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, buf); };

        const char *names[3] = {"scalar", "vector", "cusparse"};
        for (int k = 0; k < 3; k++) {
            CK(cudaMemset(d_y, 0, n * sizeof(float)));
            if (k == 0) runScalar(); else if (k == 1) runVector(); else runCusp();
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            std::vector<float> y(n);
            CK(cudaMemcpy(y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
            double maxerr = 0;
            for (int r = 0; r < n; r++)
                maxerr = std::max(maxerr, fabs(y[r] - yref[r]) / (fabs(yref[r]) + 1e-6));

            float ms = (k == 0) ? time_ms(runScalar) : (k == 1) ? time_ms(runVector) : time_ms(runCusp);
            double bytes  = 12.0 * nnz + 8.0 * n + 4.0;   // val+col+x gather per nnz, plus rowptr and y
            double gbps   = bytes / ms / 1e6;
            double gflops = 2.0 * nnz / ms / 1e6;
            const char *ok = (maxerr < 1e-3) ? "PASS" : "FAIL";
            printf("%-16s %-9s n=%-8d nnz=%-9d avg=%-7.1f max=%-6d %8.4f ms %7.1f GB/s %7.2f GFLOP/s err=%.1e %s\n",
                   s.name, names[k], n, nnz, (double)nnz / n, maxlen, ms, gbps, gflops, maxerr, ok);
            fprintf(csv, "%s,%d,%d,%.2f,%d,%s,%.5f,%.2f,%.3f,%.2e,%s\n", s.name, n, nnz,
                    (double)nnz / n, maxlen, names[k], ms, gbps, gflops, maxerr, ok);
        }
        cusparseDestroySpMat(mat); cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy);
        cudaFree(buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_x); cudaFree(d_y);
    }
    fclose(csv); cusparseDestroy(h);
    return 0;
}
