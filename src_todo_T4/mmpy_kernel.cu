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
// __global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {

//     int I =  blockIdx.y*blockDim.y + threadIdx.y;
//     int J =  blockIdx.x*blockDim.x + threadIdx.x;

//     if((I < N) && (J < N)){
//         _FTYPE_ _c = 0;
//         for (unsigned int k = 0; k < N; k++) {
//             _FTYPE_ a = A[I * N + k];
//             _FTYPE_ b = B[k * N + J];
//             _c += a * b;
//         }
//         C[I * N + J] = _c;
//     }
// }

__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {
    //dynamic shared memory
    extern __shared__ _FTYPE_ shared_mem[];
    _FTYPE_ (*A_shared)[TILESCALE_K] = (_FTYPE_ (*)[TILESCALE_K])shared_mem;
    _FTYPE_ (*B_shared)[TILESCALE_N] = (_FTYPE_ (*)[TILESCALE_N])(shared_mem + TILESCALE_M * TILESCALE_K);

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int I = by * TILESCALE_M + ty;
    int J = bx * TILESCALE_N + tx;
    _FTYPE_ Cij = 0;
    // calculate block by block
    if((I < N) && (J < N)){
        for (unsigned int kk = 0; kk < N/TILESCALE_K; kk++) {
            A_shared[ty][tx] = A[I * N + kk*TILESCALE_K + tx];
            B_shared[ty][tx] = B[(kk*TILESCALE_K + ty) * N + J];
            __syncthreads();
            for (unsigned int k = 0; k < TILESCALE_K; k++) {
                Cij += A_shared[ty][k] * B_shared[k][tx];
            }
            __syncthreads();
        }
        C[I * N + J] = Cij;
    }
}
#endif
