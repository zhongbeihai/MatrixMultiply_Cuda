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
    int tileA_size = TILEDIM_M * TILEDIM_K;
    int tileB_size = TILEDIM_K * TILEDIM_N;
    int tile_size = tileA_size + tileB_size;
    
    _FTYPE_ *As_ping = sharedmm;
    _FTYPE_ *Bs_ping = sharedmm + tileA_size;
    _FTYPE_ *As_pong = sharedmm + tile_size;
    _FTYPE_ *Bs_pong = sharedmm + tile_size + tileA_size;

    // working on C[I, J]
    int I = BLOCKSIZE * by + ty;
    int J = BLOCKSIZE * bx + tx;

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
                    if (globalRow < N && globalCol < N) {
                        As_next[smRow * TILEDIM_K + smCol] = A[globalRow * N + globalCol];
                    } else {
                        As_next[smRow * TILEDIM_K + smCol] = (_FTYPE_)0;
                    }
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
                    if (globalRow < N && globalCol < N) {
                        Bs_next[smRow * TILEDIM_N + smCol] = B[globalRow * N + globalCol];
                    } else {
                        Bs_next[smRow * TILEDIM_N + smCol] = (_FTYPE_)0;
                    }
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