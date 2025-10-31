
#include "mytypes.h"
#include <stdio.h>

void setGrid(int n, dim3 &blockDim, dim3 &gridDim)
{

   // set your block dimensions and grid dimensions here
   // Block dimensions must be >= TILESCALE_M and TILESCALE_N for proper coverage
   // Recommended: blockDim.x = TILEDIM_N (or TILESCALE_N), blockDim.y = TILEDIM_M (or TILESCALE_M)
   blockDim.x = TILEDIM_N;  // Must be >= TILESCALE_N
   blockDim.y = TILEDIM_M;  // Must be >= TILESCALE_M
   
   // Calculate grid dimensions based on tile sizes
   gridDim.x = n / TILEDIM_N;
   gridDim.y = n / TILEDIM_M;

   // Round up if not evenly divisible
   if (n % TILEDIM_N != 0)
      gridDim.x++;
   if (n % TILEDIM_M != 0)
      gridDim.y++;
}
