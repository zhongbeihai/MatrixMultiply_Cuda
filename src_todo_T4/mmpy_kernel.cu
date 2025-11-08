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
    // int threadRow0 = blockRow + ty * TILEDIM_M;
    // int threadCol0 = blockCol + tx * TILEDIM_N;
    int threadRow0 = blockRow + tx * TILEDIM_M;
    int threadCol0 = blockCol + tx * TILEDIM_N;
    

    _FTYPE_ c[TILEDIM_M][TILEDIM_N] = {0.0};
    _FTYPE_ aReg[TILEDIM_M] = {0.0};
    _FTYPE_ bReg[TILEDIM_N] = {0.0};

    for (int kk = 0; kk < (N + TILESCALE_K - 1) / TILESCALE_K ; kk++){
        int a_col = kk * TILESCALE_K, b_row = kk * TILESCALE_K;

        for (int r = ty; r < TILESCALE_K; r += (TILESCALE_K / TILEDIM_K)) {
            for (int ccol = tx; ccol < TILESCALE_N; ccol += (TILESCALE_N / TILEDIM_N)) {
                int aRow = blockRow + r;
                int aCol = a_col + ccol;
                As[r * TILESCALE_M + ccol] =
                    (aRow < N && aCol < N) ? A[aRow * N + aCol] : (_FTYPE_)0;
                    
                int bRow = b_row + r;
                int bCol = blockCol + ccol;
                Bs[r * TILESCALE_N + ccol] =
                    (bRow < N && bCol < N) ? B[bRow * N + bCol] : (_FTYPE_)0;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILESCALE_K; ++k) {

            #pragma unroll
            for (int mi = 0; mi < TILEDIM_M; ++mi) {
                int r = (ty * TILEDIM_M + mi);
                aReg[mi] = As[r * TILESCALE_K + k];
            }

            #pragma unroll
            for (int nj = 0; nj < TILEDIM_N; ++nj) {
                int ccol = (tx * TILEDIM_N + nj);
                bReg[nj] = Bs[k * TILESCALE_N + ccol];
            }

            #pragma unroll
            for (int mi = 0; mi < TILEDIM_M; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < TILEDIM_N; ++nj) {
                    c[mi][nj] = fmaf(aReg[mi], bReg[nj], c[mi][nj]);
                }
            }
        }
        __syncthreads(); 
    }

    #pragma unroll
    for (int mi = 0; mi < TILEDIM_M; ++mi) {
        int gr = + + mi;
        if (gr >= N) continue;
        #pragma unroll
        for (int nj = 0; nj < TILEDIM_N; ++nj) {
            int gc = threadCol0 + nj;
            if (gc < N) C[gr * N + gc] = c[mi][nj];
        }
    }
}
#endif