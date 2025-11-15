// ;-*- mode: c;-*-
// Matrix multiply device code
#include <assert.h>
#include <math.h>
#include "../src/utils.h"
#include "../src/types.h"
#include "mytypes.h"
#include <cublas_v2.h>
#include <stdlib.h>
using namespace std;

#include <stdio.h>

#ifdef NAIVE
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {

    int I =  blockIdx.y*blockDim.y + threadIdx.y;
    int J =  blockIdx.x*blockDim.x + threadIdx.x;

    if((I < N) && (J < N)){
        _FTYPE_ _c = 0;
        for (unsigned int k = 0; k < N; k++) {
            _FTYPE_ a = A[I * N + k];
            _FTYPE_ b = B[k * N + J];
            _c += a * b;
        }
        C[I * N + J] = _c;
    }
}

#elif defined(SMEM)
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {
    int by = blockIdx.y, bx = blockIdx.x;
    int ty = threadIdx.y, tx = threadIdx.x;

    // working on C[I, J]
    int I = BLOCKSIZE * by + ty;
    int J = BLOCKSIZE * bx + tx;

    __shared__ _FTYPE_ As[BLOCKSIZE][BLOCKSIZE];
    __shared__ _FTYPE_ Bs[BLOCKSIZE][BLOCKSIZE];

    _FTYPE_ acc = 0.0;
    for (int phrase = 0; phrase < (N + BLOCKSIZE - 1) / BLOCKSIZE; phrase++){
        int tiledCol = phrase * BLOCKSIZE + tx;
        int tiledRow = phrase * BLOCKSIZE + ty;

        As[ty][tx] = (I < N && tiledCol < N) ? A[I * N + tiledCol] : (_FTYPE_)0.0;
        Bs[ty][tx] = (tiledRow < N && J < N) ? B[tiledRow * N + J] : (_FTYPE_)0.0;
        __syncthreads();

        for (int k = 0; k < BLOCKSIZE; k++){
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (I < N && J < N) {
        C[I * N + J] = acc;
    }

}

#elif defined(TWODTILING)
__launch_bounds__((BLOCKSIZE / TW) * (BLOCKSIZE / TW), 4)
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B){
    int by = blockIdx.y, bx = blockIdx.x;
    int ty = threadIdx.y, tx = threadIdx.x;

    __shared__ _FTYPE_ As[BLOCKSIZE][BLOCKSIZE];
    __shared__ _FTYPE_ Bs[BLOCKSIZE][BLOCKSIZE];

    _FTYPE_ aReg[TW];
    _FTYPE_ bReg[TW];
    _FTYPE_ acc[TW][TW];

    // Each thread computes a TW×TW micro-tile inside the block tile.
    #pragma unroll
    for (int mi = 0; mi < TW; ++mi)
    #pragma unroll
    for (int nj = 0; nj < TW; ++nj)
        acc[mi][nj] = (_FTYPE_)0;

    int blockRow = by * BLOCKSIZE;
    int blockCol = bx * BLOCKSIZE;
    int threadRow0 = blockRow + ty * TW;
    int threadCol0 = blockCol + tx * TW;

    int threadsPerDim = blockDim.x; // == blockDim.y == BLOCKSIZE / TW
    int numTilesK = (N + BLOCKSIZE - 1) / BLOCKSIZE;

    #pragma unroll
    for (int tile = 0; tile < numTilesK; ++tile) {
        int aColBase = tile * BLOCKSIZE;
        int bRowBase = tile * BLOCKSIZE;

    
        for (int r = ty; r < BLOCKSIZE; r += threadsPerDim) {
            int globalRowA = blockRow + r;
            int globalRowB = bRowBase + r;

            for (int c = tx; c < BLOCKSIZE; c += threadsPerDim) {
                int globalColA = aColBase + c;
                int globalColB = blockCol + c;

                // Store A tiles transposed (column-major) to match consumption order.
                As[c][r] = (globalRowA < N && globalColA < N)
                            ? A[globalRowA * N + globalColA]
                            : (_FTYPE_)0;
                // Store B tiles row-major so Bs[k][sharedCol] reads fetch B[k][col].
                Bs[r][c] = (globalRowB < N && globalColB < N)
                            ? B[globalRowB * N + globalColB]
                            : (_FTYPE_)0;
            }
        }
        __syncthreads(); 

        #pragma unroll
        for (int k = 0; k < BLOCKSIZE; ++k) {
            #pragma unroll
            for (int mi = 0; mi < TW; ++mi) {
                int sharedRow = ty * TW + mi;
                aReg[mi] = As[k][sharedRow];
            }
            #pragma unroll
            for (int nj = 0; nj < TW; ++nj) {
                int sharedCol = tx * TW + nj;
                bReg[nj] = Bs[k][sharedCol];
            }
            #pragma unroll
            for (int mi = 0; mi < TW; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < TW; ++nj) {
                    acc[mi][nj] = fmaf(aReg[mi], bReg[nj], acc[mi][nj]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < TW; ++mi) {
        int globalRow = threadRow0 + mi;
        if (globalRow >= N) continue;
        #pragma unroll
        for (int nj = 0; nj < TW; ++nj) {
            int globalCol = threadCol0 + nj;
            if (globalCol < N)
                C[globalRow * N + globalCol] = acc[mi][nj];
        }
    }
}

#else
//You should be changing the kernel here for the non naive implementation.
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {
    
    extern __shared__ _FTYPE_ sharedmm[];
    // Ping-pong buffers: allocate space for two sets of A and B tiles
    int tileA_size = TILEDIM_M * TILEDIM_K;
    int tileB_size = TILEDIM_K * TILEDIM_N;
    int tile_size = tileA_size + tileB_size;
    
    _FTYPE_ *As_ping = sharedmm;
    _FTYPE_ *Bs_ping = sharedmm + tileA_size;
    _FTYPE_ *As_pong = sharedmm + tile_size;
    _FTYPE_ *Bs_pong = sharedmm + tile_size + tileA_size;

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    int blockRow = by * TILEDIM_M;
    int blockCol = bx * TILEDIM_N;
    int threadRow0 = blockRow + ty * TILESCALE_M;
    int threadCol0 = blockCol + tx * TILESCALE_N;
    

    _FTYPE_ cReg[TILESCALE_M][TILESCALE_N] = {0.0};
    _FTYPE_ aReg[TILESCALE_M] = {0.0};
    _FTYPE_ bReg[TILESCALE_N] = {0.0};

    int numBlocks = (N + TILEDIM_K - 1) / TILEDIM_K;
    
    // Process tiles with ping-pong buffering
    for (int iter = 0; iter < numBlocks; iter++) {
        int blockID = iter * TILEDIM_K;
        
        // Determine which buffer to use for current computation
        _FTYPE_ *As_comp = (iter % 2 == 0) ? As_ping : As_pong;
        _FTYPE_ *Bs_comp = (iter % 2 == 0) ? Bs_ping : Bs_pong;
        
        // Load current tile into computation buffer (if first iteration, load into ping)
        if (iter == 0) {
            //load A into shared memory (ping)
            for (int i = 0; i < TILESCALE_M; i++) {
                for (int j = 0; j < TILESCALE_K; j++) {
                    int globalRow = threadRow0 + i;
                    int globalCol = blockID + tx * TILESCALE_K + j;
                    int smRow = ty * TILESCALE_M + i;
                    int smCol = tx * TILESCALE_K + j;
                    if (globalRow < N && globalCol < N) {
                        As_comp[smRow * TILEDIM_K + smCol] = A[globalRow * N + globalCol];
                    } else {
                        As_comp[smRow * TILEDIM_K + smCol] = (_FTYPE_)0;
                    }
                }
            }
            //load B into shared memory (ping)
            for (int i = 0; i < TILESCALE_K; i++) {
                for (int j = 0; j < TILESCALE_N; j++) {
                    int globalRow = blockID + ty * TILESCALE_K + i;
                    int globalCol = threadCol0 + j;
                    int smRow = ty * TILESCALE_K + i;
                    int smCol = tx * TILESCALE_N + j;
                    if (globalRow < N && globalCol < N) {
                        Bs_comp[smRow * TILEDIM_N + smCol] = B[globalRow * N + globalCol];
                    } else {
                        Bs_comp[smRow * TILEDIM_N + smCol] = (_FTYPE_)0;
                    }
                }
            }
        }
        __syncthreads();
        
        // Compute using current buffer
        #pragma unroll
        for (int kk = 0; kk < TILEDIM_K; ++kk) {
            #pragma unroll
            for (int mi = 0; mi < TILESCALE_M; ++mi) {
                aReg[mi] = As_comp[(ty * TILESCALE_M + mi) * TILEDIM_K + kk];
            }

            #pragma unroll
            for (int nj = 0; nj < TILESCALE_N; ++nj) {
                bReg[nj] = Bs_comp[kk * TILEDIM_N + (tx * TILESCALE_N + nj)];
            }
            #pragma unroll
            for (int mi = 0; mi < TILESCALE_M; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < TILESCALE_N; ++nj) {
                    cReg[mi][nj] += aReg[mi] * bReg[nj];
                }
            }
        }
        
        // Load next tile into the other buffer (if not last iteration)
        // This overlaps with computation in the next iteration
        if (iter < numBlocks - 1) {
            int nextBlockID = (iter + 1) * TILEDIM_K;
            _FTYPE_ *As_next = (iter % 2 == 0) ? As_pong : As_ping;
            _FTYPE_ *Bs_next = (iter % 2 == 0) ? Bs_pong : Bs_ping;
            
            //load A into shared memory (next buffer)
            #pragma unroll
            for (int i = 0; i < TILESCALE_M; i++) {
                for (int j = 0; j < TILESCALE_K; j++) {
                    int globalRow = threadRow0 + i;
                    int globalCol = nextBlockID + tx * TILESCALE_K + j;
                    int smRow = ty * TILESCALE_M + i;
                    int smCol = tx * TILESCALE_K + j;
                    
                    As_next[smRow * TILEDIM_K + smCol] = (globalRow < N && globalCol < N) ? 
                                                    A[globalRow * N + globalCol] : (_FTYPE_)0;
                
                }
            }
            //load B into shared memory (next buffer)
            #pragma unroll
            for (int i = 0; i < TILESCALE_K; i++) {
                for (int j = 0; j < TILESCALE_N; j++) {
                    int globalRow = nextBlockID + ty * TILESCALE_K + i;
                    int globalCol = threadCol0 + j;
                    int smRow = ty * TILESCALE_K + i;
                    int smCol = tx * TILESCALE_N + j;
                    
                    Bs_next[smRow * TILEDIM_N + smCol] = (globalRow < N && globalCol < N) ? 
                                                    B[globalRow * N + globalCol] : (_FTYPE_)0;
                    
                }
            }
        }
        __syncthreads();
    }
    
    #pragma unroll
    for (int mi = 0; mi < TILESCALE_M; ++mi) {
        int gr = threadRow0 + mi;
        if (gr >= N) continue;
        #pragma unroll
        for (int nj = 0; nj < TILESCALE_N; ++nj) {
            int gc = threadCol0 + nj;
            if (gc < N) C[gr * N + gc] = cReg[mi][nj];
        }
    }
}

#endif

#ifdef CUBLAS
namespace
{
inline void checkCublas(cublasStatus_t status, const char *where)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        printf("cuBLAS error at %s (code %d)\n", where, static_cast<int>(status));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
}
} // namespace

void matMul_cublas(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B)
{
    cublasHandle_t handle;
    checkCublas(cublasCreate(&handle), "cublasCreate");

#ifndef _DOUBLE
    const float alpha = 1.0f;
    const float beta = 0.0f;
    checkCublas(cublasSgemm(handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            N,
                            N,
                            N,
                            &alpha,
                            B,
                            N,
                            A,
                            N,
                            &beta,
                            C,
                            N),
                "cublasSgemm");
#else
    const double alpha = 1.0;
    const double beta = 0.0;
    checkCublas(cublasDgemm(handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            N,
                            N,
                            N,
                            &alpha,
                            B,
                            N,
                            A,
                            N,
                            &beta,
                            C,
                            N),
                "cublasDgemm");
#endif

    checkCublas(cublasDestroy(handle), "cublasDestroy");
}
#endif // CUBLAS

