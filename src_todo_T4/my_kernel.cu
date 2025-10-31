#include <cuda.h>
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