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
#endif
