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
    const int STRIDE_B = BLOCKSIZE + 1;
    _FTYPE_ *Bs = sharedmm + BLOCKSIZE * BLOCKSIZE;

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    int blockRow = by * BLOCKSIZE;
    int blockCol = bx * BLOCKSIZE;
    int threadRow0 = blockRow + ty * TM;
    int threadCol0 = blockCol + tx * TN;

    _FTYPE_ c[TM][TN] = {0.0};
    _FTYPE_ aReg[TM] = {0.0};
    _FTYPE_ bReg[TN] = {0.0};

    for (int kk = 0; kk < (N + BLOCKSIZE - 1) / BLOCKSIZE ; kk++){
        int a_col = kk * BLOCKSIZE, b_row = kk * BLOCKSIZE;

        for (int r = ty; r < BLOCKSIZE; r += (BLOCKSIZE / TM)) {
            #pragma unroll
            for (int ccol = tx; ccol < BLOCKSIZE; ccol += (BLOCKSIZE / TN)) {
                int aRow = blockRow + r;
                int aCol = a_col + ccol;
                As[r * BLOCKSIZE + ccol] =
                    (aRow < N && aCol < N) ? A[aRow * N + aCol] : (_FTYPE_)0;

                int bRow = b_row + r;
                int bCol = blockCol + ccol;
                Bs[r * STRIDE_B + ccol] =                    
                    (bRow < N && bCol < N) ? B[bRow * N + bCol] : (_FTYPE_)0;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BLOCKSIZE; ++k) {

            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                int r = (ty * TM + mi);
                aReg[mi] = As[r * BLOCKSIZE + k];
            }

            #pragma unroll
            for (int nj = 0; nj < TN; ++nj) {
                int ccol = (tx * TN + nj);
                bReg[nj] = Bs[k * STRIDE_B + ccol];
            }

            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < TN; ++nj) {
                    c[mi][nj] = fmaf(aReg[mi], bReg[nj], c[mi][nj]);
                }
            }
        }
        __syncthreads(); 
    }

    #pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
        int gr = threadRow0 + mi;
        if (gr >= N) continue;
        #pragma unroll
        for (int nj = 0; nj < TN; ++nj) {
            int gc = threadCol0 + nj;
            if (gc < N) C[gr * N + gc] = c[mi][nj];
        }
    }
}
#endif
