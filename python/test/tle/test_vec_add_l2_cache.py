# Copyright 2026- Xcoresigma Technology Co., Ltd
import torch
import torch_npu  # noqa
import triton
import triton.language as tl
import triton.experimental.tle as tle


@triton.jit
def add_kernel_l2_disable(x_ptr,  # *Pointer* to first input vector.
                          y_ptr,  # *Pointer* to second input vector.
                          output_ptr,  # *Pointer* to output vector.
                          n_elements,  # Size of the vector.
                          BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
                          ):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    a_ub = tle.dsa.alloc([BLOCK_SIZE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    b_ub = tle.dsa.alloc([BLOCK_SIZE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    c_ub = tle.dsa.alloc([BLOCK_SIZE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)

    tail_size = tl.minimum(n_elements - block_start, BLOCK_SIZE)

    # Loads and the store all bypass L2.
    tle.dsa.copy(x_ptr + offsets, a_ub, [tail_size], cache_modifier=".l2_disable")
    tle.dsa.copy(y_ptr + offsets, b_ub, [tail_size], cache_modifier=".l2_disable")

    tle.dsa.add(a_ub, b_ub, c_ub)
    tle.dsa.copy(c_ub, output_ptr + offsets, [tail_size], cache_modifier=".l2_disable")


def custom_func(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel_l2_disable[grid](x, y, output, n_elements, BLOCK_SIZE=128)
    return output


def test_add_l2_disable():
    torch.manual_seed(0)
    size = 1024
    x = torch.rand(size, dtype=torch.float).npu()
    y = torch.rand(size, dtype=torch.float).npu()
    output_triton = custom_func(x, y)

    torch.testing.assert_close(output_triton, x + y)


if __name__ == "__main__":
    test_add_l2_disable()
