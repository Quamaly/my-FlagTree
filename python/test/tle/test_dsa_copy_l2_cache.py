"""Regression tests for the Ascend L2-disable cache modifier.

Run from the FlagTree repository root after rebuilding or reinstalling FlagTree::

    python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

To test directly against the existing local build tree::

    cmake --build build/cmake.linux-aarch64-cpython-3.11 --target triton -j 8
    PYTHONPATH=build/lib.linux-aarch64-cpython-311 \
        python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

The tests only compile kernels to TTIR and do not require an available NPU.
"""

import pytest
import triton
import triton.experimental.tle as tle
import triton.language as tl

from triton.compiler.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton._C.libtriton import ir, tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir


class Options:
    num_warps = 4
    num_stages = 3
    num_ctas = 1
    cluster_dims = (1, 1, 1)
    enable_fp_fusion = True
    debug = False


def compile_kernel(kernel, signature=None):
    src = ASTSource(kernel, signature or {"src": "*fp32"}, {})
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    # tle.dsa.* emits tile.* ops; load that dialect the way tle_compile does.
    if hasattr(tle_ir, "dsa_ir"):
        tle_ir.dsa_ir.load_tile_dialects(context)
    ascend_ir.load_dialects(context)
    return str(ast_to_ttir(kernel, src, context, Options(), {}, {}))


@triton.jit
def copy_default(src):
    offsets = tl.arange(0, 128)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src + offsets, dst, [128])


@triton.jit
def copy_disable_l2(src):
    offsets = tl.arange(0, 128)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src + offsets, dst, [128], cache_modifier=".l2_disable")


@triton.jit
def load_store_disable_l2(src, dst):
    offsets = tl.arange(0, 128)
    value = tl.load(src + offsets, cache_modifier=".l2_disable")
    tl.store(dst + offsets, value, cache_modifier=".l2_disable")


@triton.jit
def copy_invalid_modifier(src):
    offsets = tl.arange(0, 128)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src + offsets, dst, [128], cache_modifier=".invalid")


def test_dsa_copy_l2_cache_mode_attribute():
    default_ir = compile_kernel(copy_default)
    disable_ir = compile_kernel(copy_disable_l2)

    assert "l2_cache_mode" not in default_ir
    assert "l2_cache_mode = 4 : i32" in disable_ir


def test_load_store_l2_cache_modifier():
    module = compile_kernel(load_store_disable_l2, {"src": "*fp32", "dst": "*fp32"})

    assert module.count("cacheModifier = l2_disable") == 2


def test_dsa_copy_rejects_invalid_cache_modifier():
    with pytest.raises(Exception, match=r"Cache modifier \.invalid not supported"):
        compile_kernel(copy_invalid_modifier)
