#include <stddef.h>
#include <stdint.h>

typedef struct {
    unsigned x, y, z;
} dim3;

void __pcudaPushCallConfiguration(dim3 grid, dim3 block, size_t shared_mem, void* stream);

void mim_pcuda_launch_config(uint64_t n_groups, uint64_t n_items, size_t shared_mem, void* stream) {
    dim3 grid  = {(unsigned)n_groups, 1, 1};
    dim3 block = {(unsigned)n_items, 1, 1};
    __pcudaPushCallConfiguration(grid, block, shared_mem, stream);
}
