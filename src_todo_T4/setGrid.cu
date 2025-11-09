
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
    blockDim.x = TILEDIM_N / TILESCALE_N;
    blockDim.y = TILEDIM_M / TILESCALE_M;

    gridDim.x = (n + TILEDIM_N - 1) / TILEDIM_N;
    gridDim.y = (n + TILEDIM_M - 1) / TILEDIM_M;
}
