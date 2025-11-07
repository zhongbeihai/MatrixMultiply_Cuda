
#include "mytypes.h"
#include <stdio.h>

// void setGrid(int n, dim3 &blockDim, dim3 &gridDim)
// {

//    // set your block dimensions and grid dimensions here
//    gridDim.x = n / TILEDIM_N;
//    gridDim.y = n / TILEDIM_M;

//    // you can overwrite blockDim here if you like.
//    if (n % TILEDIM_N != 0)
//       gridDim.x++;
//    if (n % TILEDIM_M != 0)
//       gridDim.y++;
// }


void setGrid(int n, dim3& blockDim, dim3& gridDim) {
    blockDim.x = TILESCALE_N / TILEDIM_N;
    blockDim.y = TILESCALE_M / TILEDIM_M;

    gridDim.x = (n + TILESCALE_N - 1) / TILESCALE_N;
    gridDim.y = (n + TILESCALE_M - 1) / TILESCALE_M;
}