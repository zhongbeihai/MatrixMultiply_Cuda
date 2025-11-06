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
    // extern __shared__ _FTYPE_ As[BLOCKSIZE][BLOCKSIZE], Bs[BLOCKSIZE][BLOCKSIZE];
    extern __shared__ _FTYPE_ sharedmm[];
    _FTYPE_ *As = sharedmm;
    _FTYPE_ *Bs = sharedmm + BLOCKSIZE * BLOCKSIZE;

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    int row = by * BLOCKSIZE + ty;
    int col = bx * BLOCKSIZE + tx;

    _FTYPE_ Cij = (_FTYPE_)0;
    for (int kk = 0; kk < (N + BLOCKSIZE - 1) / BLOCKSIZE ; kk++){
        int a_col = kk * BLOCKSIZE + tx, b_row = kk * BLOCKSIZE + ty;

        As[ty* BLOCKSIZE + tx] =  (row < N && a_col < N) ? A[row * N + a_col] : 0;
        Bs[ty* BLOCKSIZE + tx] =  (b_row < N && col < N) ? B[b_row * N + col] : 0;
        __syncthreads();

        #pragma unroll
        for(int i = 0; i < BLOCKSIZE; i++){
            Cij += As[ty * BLOCKSIZE + i] * Bs[i * BLOCKSIZE + tx];
        }
        __syncthreads();
    }

    if (row < N && col < N) C[row * N + col] = Cij;
}
#endif
