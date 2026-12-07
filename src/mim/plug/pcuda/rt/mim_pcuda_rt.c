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

// AdaptiveCpp sets this to 1 in the device copy of a kernel and to 0 in the host copy.
extern int __acpp_sscp_is_device;

// These exist only on the device, so the host copy must not reach them.
uint64_t __acpp_sscp_get_group_id_x(void);
uint64_t __acpp_sscp_get_local_id_x(void);

__attribute__((always_inline)) uint64_t mim_pcuda_group_id(void) {
    return __acpp_sscp_is_device ? __acpp_sscp_get_group_id_x() : 0;
}

__attribute__((always_inline)) uint64_t mim_pcuda_item_id(void) {
    return __acpp_sscp_is_device ? __acpp_sscp_get_local_id_x() : 0;
}
