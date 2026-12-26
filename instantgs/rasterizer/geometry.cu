#include "rasterizer/walk.cuh"
namespace disc {
__global__ void queryCUDA(const __grid_constant__ Workspace w, TileGrid grid) {
    walk<false>(w, grid);
}
} // namespace disc
