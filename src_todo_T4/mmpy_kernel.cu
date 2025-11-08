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
    _FTYPE_ *As = sharedmm;
    _FTYPE_ *Bs = sharedmm + TILESCALE_M * TILESCALE_K;

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    int blockRow = by * TILESCALE_M;
    int blockCol = bx * TILESCALE_N;

    int threadRow0 = blockRow + ty * TILEDIM_M;
    int threadCol0 = blockCol + tx * TILEDIM_N;

    _FTYPE_ cReg[TILEDIM_M][TILEDIM_N] = {0.0};
    _FTYPE_ aReg[TILEDIM_M] = {0.0};
    _FTYPE_ bReg[TILEDIM_N] = {0.0};


    for (int blockID = 0; blockID < N; blockID += TILESCALE_K) {
        //load A into shared memory
        for (int i = 0; i < TILEDIM_M; i++) {
            for (int j = 0; j < TILEDIM_K; j++) {
                int globalRow = threadRow0 + i;
                int globalCol = blockID + tx * TILEDIM_K + j;
                int smRow = ty * TILEDIM_M + i;
                int smCol = tx * TILEDIM_K + j;
                if (globalRow < N && globalCol < N) {
                    As[smRow * TILESCALE_K + smCol] = A[globalRow * N + globalCol];
                } else {
                    As[smRow * TILESCALE_K + smCol] = (_FTYPE_)0;
                }
            }
        }
        //load B into shared memory
        for (int i = 0; i < TILEDIM_K; i++) {
            for (int j = 0; j < TILEDIM_N; j++) {
                int globalRow = blockID + ty * TILEDIM_K + i;
                int globalCol = threadCol0 + j;
                int smRow = ty * TILEDIM_K + i;
                int smCol = tx * TILEDIM_N + j;
                if (globalRow < N && globalCol < N) {
                    Bs[smRow * TILESCALE_N + smCol] = B[globalRow * N + globalCol];
                } else {
                    Bs[smRow * TILESCALE_N + smCol] = (_FTYPE_)0;
                }
            }
        }
        __syncthreads();
        
        #pragma unroll
        for (int kk = 0; kk < TILESCALE_K; ++kk) {
            #pragma unroll
            for (int mi = 0; mi < TILEDIM_M; ++mi) {
                aReg[mi] = As[(ty * TILEDIM_M + mi) * TILESCALE_K + kk];
            }

            #pragma unroll
            for (int nj = 0; nj < TILEDIM_M; ++nj) {
                bReg[nj] = Bs[kk * TILESCALE_N + (tx * TILEDIM_N + nj)];
            }
            #pragma unroll
            for (int mi = 0; mi < TILEDIM_M; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < TILEDIM_N; ++nj) {
                    cReg[mi][nj] = fmaf(aReg[mi], bReg[nj], cReg[mi][nj]);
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