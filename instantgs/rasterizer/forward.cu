#include "rasterizer/walk.cuh"
namespace disc {
template<bool N> __global__ void renderCUDA(const __grid_constant__ Workspace w, TileGrid grid) {
    walk<true,N>(w, grid);
}
} // namespace disc
