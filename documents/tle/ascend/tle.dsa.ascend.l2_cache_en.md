# Ascend L2 Cache Control

[中文](tle.dsa.ascend.l2_cache.md)

## 1. Overview

The Ascend backend can request that a single GM transfer disable or bypass L2 caching. This feature is available on Ascend 910B, Ascend 910C, and Ascend 950 through three API forms:

1. `cache_modifier` on `tl.load` / `tl.store`;
2. `cache_modifier` on `tle.dsa.copy`;
3. compatibility pointer hints through `tl.compile_hint` or `tle.dsa.ascend.compile_hint`.

New code should prefer the operation-local `cache_modifier=".l2_disable"`. The leading `.` is mandatory. Unknown modifiers and unsupported targets fail compilation instead of silently ignoring the request.

## 2. `tl.load` and `tl.store`

### 2.1 GM Load

```python
x_gm = x_ptr + offsets
x = tl.load(
    x_gm,
    mask=mask,
    other=0.0,
    cache_modifier=".l2_disable",
)
```

The modifier applies only to this GM-to-on-chip load.

### 2.2 GM Store

```python
z_gm = z_ptr + offsets
tl.store(
    z_gm,
    value,
    mask=mask,
    cache_modifier=".l2_disable",
)
```

The modifier applies only to this on-chip-to-GM store. Load and store policies are independent: disabling L2 for an input load does not implicitly disable it for an output store, or vice versa.

## 3. `tle.dsa.copy`

`tle.dsa.copy` supports this modifier for transfers with exactly one GM endpoint.

### 3.1 GM to On-Chip Memory

```python
x_ub = tle.dsa.alloc(
    [BLOCK_SIZE],
    dtype=tl.float16,
    mem_addr_space=tle.dsa.ascend.UB,
)
tle.dsa.copy(
    x_gm,
    x_ub,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

### 3.2 On-Chip Memory to GM

```python
tle.dsa.copy(
    z_ub,
    z_gm,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

Supported paths include GM → UB, GM → L1/CBUF, and UB/L1/CC → GM. Local-to-local and GM-to-GM transfers do not support this modifier.

## 4. Compatibility `compile_hint` Form

Use the lower-level compatibility form when a hint must be attached independently to an existing pointer value:

```python
x_gm = x_ptr + offsets
tl.compile_hint(
    x_gm,
    "l2_cache_mode",
    tle.dsa.ascend.L2_CACHE_MODE_DISABLE,
)
x = tl.load(x_gm, mask=mask, other=0.0)
```

The same interface is exported through the Ascend namespace:

```python
tle.dsa.ascend.compile_hint(
    x_gm,
    "l2_cache_mode",
    tle.dsa.ascend.L2_CACHE_MODE_DISABLE,
)
```

A store pointer is annotated in the same way:

```python
z_gm = z_ptr + offsets
tl.compile_hint(
    z_gm,
    "l2_cache_mode",
    tle.dsa.ascend.L2_CACHE_MODE_DISABLE,
)
tl.store(z_gm, value, mask=mask)
```

The constants are:

- `L2_CACHE_MODE_NORMAL = 0`: normal L2 cache behavior;
- `L2_CACHE_MODE_DISABLE = 4`: request L2 disable or bypass.

These values are compiler/backend address encodings, not AscendC `CacheMode` enum values.

When using `compile_hint`:

- attach the hint to the final GM pointer expression that is actually accessed;
- place it before the `tl.load` or `tl.store` that consumes the pointer;
- if a loop reconstructs or advances the pointer, annotate every pointer value used for an access;
- do not attach `l2_cache_mode` to the tensor returned by `tl.load`.

## 5. Semantics and Constraints

`.l2_disable` only requests a different L2 cache policy for the selected GM transfer. It does not change:

- pointer address calculation;
- mask, boundary-check, or padding behavior;
- loaded or stored values and data types;
- synchronization or memory ordering;
- cache contents unrelated to the selected transfer.

It is not a volatile access, cache flush, cache invalidation, global cache switch, or memory-ordering primitive, and it does not guarantee a performance improvement.

Common mistakes include:

- writing `"l2_disable"` without the leading `.`;
- annotating a loaded tensor instead of the GM pointer;
- annotating a scalar pointer with `compile_hint`: the hint has to sit on a block of pointers such as `x_ptr + offsets`, otherwise the kernel does not compile;
- assuming an input-load modifier also applies to an output store;
- treating numeric value `4` as a public AscendC enum value;
- treating a source annotation or successful compilation as proof of changed hardware behavior;
- comparing baseline and bypass with different warmup, L2-clearing policies, or stale Triton caches;
- bypassing stores by default: on the workload below the store hint takes effect but makes the kernel slower (section 6.3).

## 6. Verification

### 6.1 Compilation and IR

After compilation to TTIR, check for:

- `cacheModifier = l2_disable` on `tl.load` / `tl.store`;
- `l2_cache_mode = 4 : i32` on `tle.dsa.copy` / `compile_hint`.

The repository provides three focused regressions:

```bash
# Check tle.dsa.copy and tl.load/tl.store lowering (TTIR only, no NPU needed)
python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

# Check tle.dsa.copy(cache_modifier=".l2_disable") end to end on an NPU
python -m pytest -q python/test/tle/test_vec_add_l2_cache.py

# Check the compile_hint route on an NPU: the B-pointer hint in a MatMul, and a
# kernel whose hinted operand has a static base offset
python -m pytest -q python/test/tle/test_compile_hint.py -k l2_cache_mode
```

### 6.2 Correctness

Compare both normal and bypass variants against the same PyTorch NPU reference. L2 control must not alter numerical results. The complete repository example is `python/tutorials/tle/09-tle-set-l2-cache.py`. Its default workload is an FP16 `8192 x 8192` add with 48 programs and `BLOCK_SIZE=16384`; it requests L2 bypass only for the one-pass x/y input loads and leaves the output store in normal mode.

The bypass specialization uses pointer hints while preserving identical computation and tiling:

```python
if DISABLE_L2:
    tl.compile_hint(x_gm, "l2_cache_mode", tle.dsa.ascend.L2_CACHE_MODE_DISABLE)
    tl.compile_hint(y_gm, "l2_cache_mode", tle.dsa.ascend.L2_CACHE_MODE_DISABLE)
```

### 6.3 Hardware Performance

Use fresh, separate Triton caches for baseline and bypass, for example:

```bash
export TRITON_ALWAYS_COMPILE=1
export TRITON_CACHE_DIR=/tmp/triton_cache_l2_normal
```

Use a different directory, such as `/tmp/triton_cache_l2_bypass`, for the bypass run.

Collect hardware data with:

```bash
msprof op \
  --kernel-name=<kernel_name> \
  --output=<output_dir> \
  --aic-metrics=BasicInfo,L2Cache,Memory,PipeUtilization,ArithmeticUtilization \
  --warm-up=5 \
  --launch-count=1 \
  python3 <application.py>
```

Compare `Task Duration(us)` in `OpBasicInfo.csv`, read/write hit, miss, and hit rate in `L2Cache.csv`, and the values in `Memory.csv`. A source annotation or successful compilation alone does not prove that hardware behavior changed; verify it with data from the target device.

Five independent normal/bypass `msprof op` pairs were collected for the default tutorial workload on Ascend 910B1:

| Metric | Normal | L2 bypass |
|---|---:|---:|
| Median Task Duration | 256.305 us | 179.584 us |
| Mean Task Duration | 257.225 us | 179.712 us |
| Coefficient of variation | 0.91% | 0.49% |
| x/y L2 read miss allocations | 2,097,153 | 2 |
| Per-core mean GM-to-UB bandwidth range | 20.59–21.61 GB/s | 29.14–30.14 GB/s |

The five paired duration reductions were 30.41%, 31.47%, 29.45%, 29.37%, and 29.93%, with a median of 29.93%. This establishes one-pass sequential inputs with no reuse as a positive L2-bypass workload. Do not generalize this gain to workloads that benefit from L2 reuse.

Bypassing the store is a separate decision. A `tle.dsa.copy` add over the same FP16 `8192 x 8192` inputs (64 programs, `BLOCK_SIZE=16384`), with the loads and the store bypassed independently, gave these medians of 3 pairs each on the same device:

| Bypassed transfers | Task Duration | x/y L2 read miss allocations | L2 write miss allocations |
|---|---:|---:|---:|
| none | 268.8 us | 2,097,154 | 262,144 |
| the two input loads | 187.2 us (-30.4%) | 2 | 262,144 |
| the output store | 318.1 us (+18.3%) | 2,097,154 | 0 |

The store hint does reach the hardware (write allocations drop to 0), but the kernel gets slower: without L2 write combining the output costs more than the loads save. Leave stores in normal mode unless a measurement on the target workload shows otherwise.

The hint is only carried when both the flir `TritonToLinalg` conversion and the `FlagTree-AscendNPU-IR` lowering of this change set are in the build. With the stock CANN toolchain the kernels compile and run correctly, but the hint is dropped and the hardware behavior does not change.

Reproduction also requires a `bishengir-compile` that matches the current FlagTree branch. The backend prefers the compiler found through `PATH`. If it selects a CANN compiler without the branch's final `l2_cache_mode` encoding, the TTIR hint can be present while hardware L2 read misses remain unchanged. Check `which bishengir-compile`, use a fresh Triton cache, and confirm the effect in `L2Cache.csv`.
