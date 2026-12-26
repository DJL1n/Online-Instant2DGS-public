#include "rasterizer/walk.cuh"
namespace disc {
__global__ void renderCUDA(const __grid_constant__ Workspace w, TileGrid grid) {
    walk<true>(w, grid);
}
} // namespace disc
