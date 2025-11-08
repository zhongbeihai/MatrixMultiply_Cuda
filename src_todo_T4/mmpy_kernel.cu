// ;-*- mode: c;-*-
// Matrix multiply device code
#include <assert.h>
#include <math.h>
#include "../src/utils.h"
#include "../src/types.h"
#include "mytypes.h"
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

#else
//You should be changing the kernel here for the non naive implementation.
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {
    
    extern __shared__ _FTYPE_ sharedmm[];
    // Ping-pong buffers: allocate space for two sets of A and B tiles
    int tileA_size = TILESCALE_M * TILESCALE_K;
    int tileB_size = TILESCALE_K * TILESCALE_N;
    int tile_size = tileA_size + tileB_size;
    
    _FTYPE_ *As_ping = sharedmm;
    _FTYPE_ *Bs_ping = sharedmm + tileA_size;
    _FTYPE_ *As_pong = sharedmm + tile_size;
    _FTYPE_ *Bs_pong = sharedmm + tile_size + tileA_size;

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    int blockRow = by * TILESCALE_M;
    int blockCol = bx * TILESCALE_N;
    int threadRow0 = blockRow + ty * TILEDIM_M;
    int threadCol0 = blockCol + tx * TILEDIM_N;
    

    _FTYPE_ cReg[TILEDIM_M][TILEDIM_N] = {0.0};
    _FTYPE_ aReg[TILEDIM_M] = {0.0};
    _FTYPE_ bReg[TILEDIM_N] = {0.0};

    int numBlocks = (N + TILESCALE_K - 1) / TILESCALE_K;
    
    // Process tiles with ping-pong buffering
    for (int iter = 0; iter < numBlocks; iter++) {
        int blockID = iter * TILESCALE_K;
        
        // Determine which buffer to use for current computation
        _FTYPE_ *As_comp = (iter % 2 == 0) ? As_ping : As_pong;
        _FTYPE_ *Bs_comp = (iter % 2 == 0) ? Bs_ping : Bs_pong;
        
        // Load current tile into computation buffer (if first iteration, load into ping)
        if (iter == 0) {
            //load A into shared memory (ping)
            for (int i = 0; i < TILEDIM_M; i++) {
                for (int j = 0; j < TILEDIM_K; j++) {
                    int globalRow = threadRow0 + i;
                    int globalCol = blockID + tx * TILEDIM_K + j;
                    int smRow = ty * TILEDIM_M + i;
                    int smCol = tx * TILEDIM_K + j;
                    if (globalRow < N && globalCol < N) {
                        As_comp[smRow * TILESCALE_K + smCol] = A[globalRow * N + globalCol];
                    } else {
                        As_comp[smRow * TILESCALE_K + smCol] = (_FTYPE_)0;
                    }
                }
            }
            //load B into shared memory (ping)
            for (int i = 0; i < TILEDIM_K; i++) {
                for (int j = 0; j < TILEDIM_N; j++) {
                    int globalRow = blockID + ty * TILEDIM_K + i;
                    int globalCol = threadCol0 + j;
                    int smRow = ty * TILEDIM_K + i;
                    int smCol = tx * TILEDIM_N + j;
                    if (globalRow < N && globalCol < N) {
                        Bs_comp[smRow * TILESCALE_N + smCol] = B[globalRow * N + globalCol];
                    } else {
                        Bs_comp[smRow * TILESCALE_N + smCol] = (_FTYPE_)0;
                    }
                }
            }
        }
        __syncthreads();
        
        // Compute using current buffer
        #pragma unroll
        for (int kk = 0; kk < TILESCALE_K; ++kk) {
            #pragma unroll
            for (int mi = 0; mi < TILEDIM_M; ++mi) {
                aReg[mi] = As_comp[(ty * TILEDIM_M + mi) * TILESCALE_K + kk];
            }

            #pragma unroll
            for (int nj = 0; nj < TILEDIM_N; ++nj) {
                bReg[nj] = Bs_comp[kk * TILESCALE_N + (tx * TILEDIM_N + nj)];
            }
            #pragma unroll
            for (int mi = 0; mi < TILEDIM_M; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < TILEDIM_N; ++nj) {
                    cReg[mi][nj] += aReg[mi] * bReg[nj];
                }
            }
        }
        
        // Load next tile into the other buffer (if not last iteration)
        // This overlaps with computation in the next iteration
        if (iter < numBlocks - 1) {
            int nextBlockID = (iter + 1) * TILESCALE_K;
            _FTYPE_ *As_next = (iter % 2 == 0) ? As_pong : As_ping;
            _FTYPE_ *Bs_next = (iter % 2 == 0) ? Bs_pong : Bs_ping;
            
            //load A into shared memory (next buffer)
            for (int i = 0; i < TILEDIM_M; i++) {
                for (int j = 0; j < TILEDIM_K; j++) {
                    int globalRow = threadRow0 + i;
                    int globalCol = nextBlockID + tx * TILEDIM_K + j;
                    int smRow = ty * TILEDIM_M + i;
                    int smCol = tx * TILEDIM_K + j;
                    if (globalRow < N && globalCol < N) {
                        As_next[smRow * TILESCALE_K + smCol] = A[globalRow * N + globalCol];
                    } else {
                        As_next[smRow * TILESCALE_K + smCol] = (_FTYPE_)0;
                    }
                }
            }
            //load B into shared memory (next buffer)
            for (int i = 0; i < TILEDIM_K; i++) {
                for (int j = 0; j < TILEDIM_N; j++) {
                    int globalRow = nextBlockID + ty * TILEDIM_K + i;
                    int globalCol = threadCol0 + j;
                    int smRow = ty * TILEDIM_K + i;
                    int smCol = tx * TILEDIM_N + j;
                    if (globalRow < N && globalCol < N) {
                        Bs_next[smRow * TILESCALE_N + smCol] = B[globalRow * N + globalCol];
                    } else {
                        Bs_next[smRow * TILESCALE_N + smCol] = (_FTYPE_)0;
                    }
                }
            }
        }
        __syncthreads();
    }
    
    #pragma unroll
    for (int mi = 0; mi < TILEDIM_M; ++mi) {
        int gr = threadRow0 + mi;
        if (gr >= N) continue;
        #pragma unroll
        for (int nj = 0; nj < TILEDIM_N; ++nj) {
            int gc = threadCol0 + nj;
            if (gc < N) C[gr * N + gc] = cReg[mi][nj];
        }
    }
}
#endif