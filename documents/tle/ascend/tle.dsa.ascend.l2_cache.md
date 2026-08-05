# Ascend L2 Cache 控制

[English](tle.dsa.ascend.l2_cache_en.md)

## 1. 概述

Ascend 后端支持为单次 GM 数据搬运请求禁用或绕过 L2 Cache。该能力适用于 Ascend 910B、Ascend 910C 和 Ascend 950，可通过以下三类接口使用：

1. `tl.load` / `tl.store` 的 `cache_modifier`；
2. `tle.dsa.copy` 的 `cache_modifier`；
3. `tl.compile_hint` 或 `tle.dsa.ascend.compile_hint` 的兼容指针 Hint。

推荐新代码优先使用操作级 `cache_modifier=".l2_disable"`。`.l2_disable` 前面的 `.` 不能省略；未知 modifier 或不支持的目标会在编译阶段报错，不会静默忽略。

## 2. `tl.load` 和 `tl.store`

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

该 modifier 只作用于本次 GM 到片上存储的 load。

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

该 modifier 只作用于本次片上存储到 GM 的 store。load 和 store 的 L2 策略相互独立：为输入 load 设置 `.l2_disable` 不会自动影响输出 store，反之亦然。

## 3. `tle.dsa.copy`

`tle.dsa.copy` 支持恰好包含一个 GM endpoint 的搬运。

### 3.1 GM 到片上存储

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

### 3.2 片上存储到 GM

```python
tle.dsa.copy(
    z_ub,
    z_gm,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

支持的路径包括 GM → UB、GM → L1/CBUF，以及 UB/L1/CC → GM。local → local 和 GM → GM 不支持该 modifier。

## 4. `compile_hint` 兼容形式

当 Hint 需要独立附着到已有指针值时，可以使用较低层的兼容形式：

```python
x_gm = x_ptr + offsets
tl.compile_hint(
    x_gm,
    "l2_cache_mode",
    tle.dsa.ascend.L2_CACHE_MODE_DISABLE,
)
x = tl.load(x_gm, mask=mask, other=0.0)
```

也可以通过 Ascend 导出的同一接口调用：

```python
tle.dsa.ascend.compile_hint(
    x_gm,
    "l2_cache_mode",
    tle.dsa.ascend.L2_CACHE_MODE_DISABLE,
)
```

store 指针的用法相同：

```python
z_gm = z_ptr + offsets
tl.compile_hint(
    z_gm,
    "l2_cache_mode",
    tle.dsa.ascend.L2_CACHE_MODE_DISABLE,
)
tl.store(z_gm, value, mask=mask)
```

常量定义如下：

- `L2_CACHE_MODE_NORMAL = 0`：正常 L2 Cache 行为；
- `L2_CACHE_MODE_DISABLE = 4`：请求禁用或绕过 L2 Cache。

这些数值是编译器/后端的地址编码值，不是 AscendC `CacheMode` 枚举值。

使用 `compile_hint` 时需要注意：

- Hint 必须附着到实际访问 GM 的最终指针表达式上；
- Hint 必须位于消费该指针的 `tl.load` 或 `tl.store` 之前；
- 如果循环中每次重新构造或推进指针，应对每个实际访问的指针值设置 Hint；
- 不要把 `l2_cache_mode` 设置在 `tl.load` 返回的 tensor 上。

## 5. 语义和限制

`.l2_disable` 仅请求改变所选 GM 搬运的 L2 Cache 行为，不会改变：

- 指针地址计算；
- mask、boundary check 或 padding 行为；
- load/store 的数值和数据类型；
- 同步或内存顺序；
- 与本次搬运无关的 Cache 内容。

它不是 volatile 访问、Cache flush、Cache invalidation、全局 Cache 开关或内存序原语，也不保证性能一定提升。

常见错误包括：

- 写成 `"l2_disable"`，遗漏开头的 `.`；
- 将 Hint 设置在 load 结果而不是 GM 指针上；
- 用 `compile_hint` 标注标量指针：Hint 必须放在指针 block 上（例如 `x_ptr + offsets`），否则 kernel 无法编译；
- 认为 input load 的 modifier 会自动应用到 output store；
- 将数值 `4` 当成 AscendC 公共枚举值；
- 仅凭源码标注或编译成功判断硬件行为已经改变；
- baseline 与 bypass 使用不同的 warmup、L2 清理策略或旧的 Triton 编译缓存；
- 默认对 store 做 bypass：在下面的 workload 上 store 的 Hint 会生效，但会让 kernel 变慢（见 6.3）。

## 6. 验证

### 6.1 编译和 IR

编译到 TTIR 后可以检查：

- `tl.load` / `tl.store`：`cacheModifier = l2_disable`；
- `tle.dsa.copy` / `compile_hint`：`l2_cache_mode = 4 : i32`。

仓内回归分为三部分：

```bash
# 检查 tle.dsa.copy 与 tl.load/tl.store 的 lowering（只编译到 TTIR，不需要 NPU）
python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

# 在 NPU 上端到端检查 tle.dsa.copy(cache_modifier=".l2_disable") 的数值正确性
python -m pytest -q python/test/tle/test_vec_add_l2_cache.py

# 在 NPU 上检查 compile_hint 路径：MatMul 中 B 指针上的 Hint，以及 Hint 操作数基址偏移为静态值的 kernel
python -m pytest -q python/test/tle/test_compile_hint.py -k l2_cache_mode
```

### 6.2 正确性

正常模式和 bypass 模式都应与同一个 PyTorch NPU 参考结果比较。L2 控制不应改变数值结果。仓内完整示例见 `python/tutorials/tle/09-tle-set-l2-cache.py`；其默认场景为 FP16 `8192 x 8192` Add、48 个 program、`BLOCK_SIZE=16384`，只对没有数据复用的 x/y 输入 load 请求 L2 bypass，输出 store 保持正常策略。

该示例的 bypass 路径使用指针 Hint，与普通路径保持相同的计算和 tiling：

```python
if DISABLE_L2:
    tl.compile_hint(x_gm, "l2_cache_mode", tle.dsa.ascend.L2_CACHE_MODE_DISABLE)
    tl.compile_hint(y_gm, "l2_cache_mode", tle.dsa.ascend.L2_CACHE_MODE_DISABLE)
```

### 6.3 硬件性能

baseline 和 bypass 应使用新鲜且相互独立的 Triton Cache，例如：

```bash
export TRITON_ALWAYS_COMPILE=1
export TRITON_CACHE_DIR=/tmp/triton_cache_l2_normal
```

切换到 bypass 运行时改用另一个目录，例如 `/tmp/triton_cache_l2_bypass`。

使用 `msprof op` 采集：

```bash
msprof op \
  --kernel-name=<kernel_name> \
  --output=<output_dir> \
  --aic-metrics=BasicInfo,L2Cache,Memory,PipeUtilization,ArithmeticUtilization \
  --warm-up=5 \
  --launch-count=1 \
  python3 <application.py>
```

重点比较 `OpBasicInfo.csv` 的 `Task Duration(us)`、`L2Cache.csv` 的读写 hit/miss/hit rate，以及 `Memory.csv`。源码存在 modifier 或编译成功都不能单独证明硬件行为发生变化，最终应以真实硬件数据为准。

在 Ascend 910B1 上对上述默认教程场景进行 5 组独立 normal/bypass `msprof op` 配对采集，结果如下：

| 指标 | Normal | L2 bypass |
|---|---:|---:|
| Task Duration 中位数 | 256.305 us | 179.584 us |
| Task Duration 平均值 | 257.225 us | 179.712 us |
| 变异系数（CV） | 0.91% | 0.49% |
| x/y L2 read miss allocate | 2,097,153 | 2 |
| 每核 GM → UB 平均带宽范围 | 20.59–21.61 GB/s | 29.14–30.14 GB/s |

5 组配对的耗时降低分别为 30.41%、31.47%、29.45%、29.37% 和 29.93%，中位数为 29.93%。该结果说明一次性顺序读取、没有输入复用的 Add 是 L2 bypass 的正面使用场景；不应把该收益外推到具有 L2 复用的其他 workload。

是否对 store 做 bypass 需要单独决策。在同一设备上，用 `tle.dsa.copy` 实现的 Add（输入同为 FP16 `8192 x 8192`，64 个 program，`BLOCK_SIZE=16384`），load 与 store 分别旁路，各 3 组的中位数如下：

| 旁路的搬运 | Task Duration | x/y L2 read miss allocate | L2 write miss allocate |
|---|---:|---:|---:|
| 无 | 268.8 us | 2,097,154 | 262,144 |
| 两个输入 load | 187.2 us（-30.4%） | 2 | 262,144 |
| 输出 store | 318.1 us（+18.3%） | 2,097,154 | 0 |

store 上的 Hint 确实到达了硬件（write allocate 降为 0），但 kernel 变慢：缺少 L2 写合并后，输出的代价超过了 load 节省的时间。除非在目标 workload 上实测有收益，否则 store 保持普通模式。

只有当构建中的 flir `TritonToLinalg` 转换和 `FlagTree-AscendNPU-IR` 的 lowering 都包含本特性时，Hint 才会被传递；使用 CANN 自带的工具链时 kernel 能正确编译运行，但 Hint 被丢弃，硬件行为不会改变。

性能复现还必须确保最终 `bishengir-compile` 与当前 FlagTree 分支匹配。后端会优先使用 `PATH` 中的 `bishengir-compile`；如果误用不包含 `l2_cache_mode` 最终编码的 CANN 默认编译器，TTIR 中即使存在 Hint，硬件 L2 read miss 也不会改变。运行前应同时检查 `which bishengir-compile`、使用新 Triton Cache，并通过 `L2Cache.csv` 验证真实硬件效果。
