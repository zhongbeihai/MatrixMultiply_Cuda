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
__global__ void matMul_sm(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {
    __shared__ _FTYPE_ As[TW][TW], Bs[TW][TW];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int row = by * TW + ty; // this thread computes C[row, col]
    int col = bx * TW + tx;

    _FTYPE_ c = (_FTYPE_)0;
    for (int kk = 0; kk < (N + TW - 1) / TW ; kk++){
        int a_col = kk * TW + tx, b_row = kk * TW + ty;

        As[ty][tx] =  (row < N && a_col < N) ? A[row * N + a_col] : 0;
        Bs[ty][tx] =  (b_row < N && col < N) ? B[b_row * N + col] : 0;
        __syncthreads();

        #pragma unroll
        for(int i = 0; i < TW; i++){
            c += As[ty][i] * Bs[i][tx];
        }
        __syncthreads();
    }

    if (row < N && col < N) C[row * N + col] = c;
}
#endif
