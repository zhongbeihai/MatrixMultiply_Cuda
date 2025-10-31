#include <cuda.h>

__global__ void matMul_sm(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B);