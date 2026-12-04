# Multi-Backend AMD (ROCm/HIP) Support Alongside NVIDIA CUDA: Architectural Design

> **Design Goal — PyTorch-Style Multi-Backend Execution (Not a One-Way Port):**  
> Lemma should run identically on NVIDIA (CUDA/NVRTC) and AMD (ROCm/HIPRTC) from the same Python code—auto-detecting the active GPU backend out of the box (`LEMMA_DEVICE=auto`), exposing clean backend introspection (`gpu.device_info()`, `lemma doctor`), and allowing explicit backend selection (`LEMMA_DEVICE=cuda|hip|gpu|cpu`, `LEMMA_BACKEND=cuda|hip`) with zero regressions to NVIDIA CUDA.
>
> **Primary AMD Bring-Up Target:** Linux + **AMD Instinct MI300X** (`gfx942`, CDNA3, Wave64, 192 GB HBM3 @ 5.3 TB/s, 64 KB LDS/CU, up to 304 CUs across 8 XCDs in SPX or 38 CUs/XCD in CPX, 256 MB Infinity Cache MALL, ROCm 6.1+/7.x, full `rocprofv3` + `rocprof-compute` support).  
> **Portability:** Generalizes cleanly to all ROCm 6.1+/7.x CDNA2/3/4 and RDNA2/3/4 GPUs, while keeping Phase 0 CPU-only TCB development and CI running cleanly on macOS/Linux machines without AMD hardware.

---

## 1. Executive Summary & Core Thesis

Lemma is a **formally verified stochastic compiler**: an LLM writes low-level GPU kernels for specialized tensor shapes, a strict front end (`libclang` + `kernels.py`, or legacy `cuda.py`) lifts the kernel into a pure equational IR over $\mathbb{R}$, **Bend** formally proves equivalence to the Python spec, and the GPU executes the **exact byte-for-byte source text** that was lifted and proved.

This architecture creates four defining properties for adding AMD ROCm/HIP as a first-class backend alongside NVIDIA CUDA:
1. **The entire mathematical & verification core is already 100% hardware-agnostic.** `core.py`, `compiler.py`, `grad.py`, `prove.py`, `autoprove.py`, `normal.py`, `algebra.py`, `sumproof.py`, `recur.py`, `ipoly.py`, `nn/`, `optim.py`, and all `.bend` modules contain zero vendor assumptions.
2. **The GPU-facing surface is tiny (~6 files), but lives inside the Tier 2 Trusted Computing Base (TCB).** A naive ROCm addition using `cupy-rocm` crashes on CUDA-specific queries and **violates Lemma's core TCB soundness invariant**: CuPy's ROCm compiler (`cupy/cuda/compiler.py:_convert_to_hip_source`) mutates raw source strings and injects headers before invoking `hiprtc`, compiling different text than `libclang` lifted.
3. **Lemma's kernel language is already a strict intersection subset of CUDA C++14 and header-free HIPRTC C++ (ROCm 6.1+).** Both NVIDIA and AMD backends compile the exact same verbatim source language—no `hipify` source-to-source translation is needed or permitted.
4. **Strategic payoff on MI300X & AMD:** AMD's traditional ML weakness is vendor kernel-library coverage (rocBLAS/MIOpen/hipBLASLt/Triton-ROCm trailing cuBLAS/cuDNN on fused small-batch ops, recurrent scans, custom decode paths, and non-flagship GPUs). Because Lemma uses **zero vendor math libraries**, it turns AMD's library gap into a structural advantage—while narrowing the TCB parser-to-compiler gap because both `libclang` and AMD's `hiprtc` share the open-source Clang/LLVM lineage (versus `libclang` vs. NVIDIA's proprietary EDG-based NVRTC).

---

## 2. Ground-Truth Codebase Coupling Audit

| Layer | Files | Exact NVIDIA/CUDA Coupling | TCB Tier |
|---|---|---|---|
| **Parser & Screening** | [clang.py](../lemma/clang.py), [libclang_tree.py](../lemma/libclang_tree.py) | `_ARGS = ["-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib", "-std=c++14", ...]`; synthetic `PRELUDE`; `screen()` allowlist (`_CUDA_WORDS`); `without_compiler_hints()` strips `#pragma unroll` and `__restrict__`; `clang.py:625` misses `NoOp` `const`-qualification overload hijacking; `libclang_tree.py:235` drops `IfStmt.hasInit`. | **Tier 2 (TCB)** |
| **Lifters** | [kernels.py](../lemma/kernels.py), [cuda.py](../lemma/cuda.py) | `kernels.py:450` checks `1 <= block <= 1024`; no static `__shared__` byte-limit metadata; `float4` desugared in `clang.py:516-520` without mandatory static `offset % 4 == 0` proof (relies on NVIDIA hardware trap); legacy `cuda.py` bypasses `clang.screen()` (`__*` names and `RESERVED` unchecked on locals/loops). | **Tier 2 (TCB)** |
| **Runtime & Launcher** | [gpu.py](../lemma/gpu.py), [tensor.py](../lemma/tensor.py) | Hardcoded `import cupy as cp`; `cp.RawModule(code=src, options=("--std=c++14",), name_expressions=names)`; `cupy_backends.cuda.api.driver.launchKernel`; `_Packed.views` + `cp.asnumpy`; `Resident.download` imports `cupy`; magic `_TO_DEVICE, _TO_HOST = 1, 2`; `if stream.ptr:` CUDA legacy default-stream assumption; `tensor.py:245` lacks `bound <= INT_MAX` check; `as_index` assumes `values.stream` is current stream. | **Tier 2 (TCB)** |
| **Verification Gate, Control & CLI** | [verify.py](../lemma/verify.py), [compiler.py](../lemma/compiler.py), [control_compile.py](../lemma/control_compile.py), [cli.py](../lemma/cli.py), [\_\_main\_\_.py](../lemma/__main__.py) | Hardcoded `device == "gpu"` checks in `verify.py:293`, `verify.py:445`, and `control_compile.py:86`; hardcoded `candidate.cu` globs across `verify.py:74,158,172,205` and `compiler.py:416,429`; `cli.py:287` calls `llm._instructions()` with zero args; `lemma doctor` checks only `cupy`. | **Tier 2 (TCB)** |
| **LLM Compiler & Profiling** | [llm.py](../lemma/llm.py), [agent_workspace.py](../lemma/agent_workspace.py), [kernel_tools.ts](../lemma/kernel_tools.ts), [AGENT_GUIDE.md](../lemma/AGENT_GUIDE.md) | `llm.py:108` hardcodes `"A warp whose 32 lanes..."` (`c * 128 + lane * 4`); `agent_workspace.py:59-62` imports `cupy` and reads `device.compute_capability` / `SMs`; `llm.py:259` and `agent_workspace.py:48` hardcode `ncu`/`nsys`; `check_source()` reports zero timing/register feedback (leaving default `LEMMA_PI_WORKSPACE=0` blind, contradicting [flat-compilation.md](flat-compilation.md)); `_write_check_script` forwards only 4 env vars. | **Tier 2 / Untrusted Proposer** |
| **Packaging, CI & Tests** | [pyproject.toml](../pyproject.toml), [test_llm_cuda_only.py](../tests/test_llm_cuda_only.py), [test_float4.py](../tests/test_float4.py), [test_kv_cache.py](../tests/test_kv_cache.py), [test_kernels.py](../tests/test_kernels.py), [test_libclang.py](../tests/test_libclang.py), [test_admission.py](../tests/test_admission.py), [check_tier1_pr.py](../scripts/check_tier1_pr.py) | Five tests monkeypatch `gpu.available` with zero-arg `lambda: True`; `test_float4.py:165` directly imports `cupy` and calls `gpu._Packed(cp, ...)`; `test_kv_cache.py:495` and `test_kernels.py:1406` set `program.direct = None`; `test_admission.py:26` monkeypatches `GpuProgram(src, ir)`; `test_gpu.py:121` & `test_llm_cuda_only.py:59,91` match `"no proved CUDA"`. | **Tests / CI** |

---

## 3. Current Concerns (Categorized by Severity)

### 3.1 TCB Soundness Concerns (False-Positive Risks)

1. **CuPy ROCm Source Mutation Breaks Lemma's Verbatim-Source Invariant:**
   `cupy/cuda/compiler.py:_convert_to_hip_source` modifies kernel text and injects headers on ROCm. Compiling mutated text breaks the TCB invariant that only verbatim lifted source reaches the GPU compiler.
2. **Overload Hijacking & Macro Shadowing Against `hiprtc_runtime.h` (and Forgotten Legacy `cuda.py`):**
   - `clang.py:625` checks `v.op == "convert"`, missing `ArrayToPointerDecay` (`float[N]` → `float*`) and `NoOp` qualification conversions (`float*` → `const float*`). A user helper `__device__ float modff(float x, const float* p)` called with `float tmp[1]` passes `clang.py`, gets proved by Bend as returning `x`, while `hiprtc` (and `nvrtc`) resolves the call to builtin `modff(float, float*)` (Exact Match beats qualification conversion). However, blindly rejecting `float[N]`/`float*` → `const float*` would break valid repo kernels (`transformer_encoder.cu`, `image_resnet.cu`, `test_kernels.py:199`) that pass `__shared__ float[N]` to `const float*` helpers.
   - `hiprtc_runtime.h` (embedded inside `libhiprtc-builtins.so` in ROCm 6.1+) defines hundreds of global math functions, intrinsics, typedefs, and macros. Any alias macro `#define A B` in a current or future ROCm release could shadow a local variable silently in `hiprtc` while `libclang` (`-nocudainc`) sees two distinct variables.
   - Legacy `cuda.py` (when `kernels.has_launches(src)` is `False`) bypasses `clang.screen()`, never rejects `__*` identifiers, and never checks `RESERVED` on locals/loops.
3. **C++17 AST Soundness Trap (`libclang_tree.py` Drops `IfStmt.hasInit`):**
   Bumping `clang.py` from `-std=c++14` to `-std=c++17` opens an immediate total false-positive exploit: `libclang_tree.py:235-237` omits `IfStmt.hasInit`, so C++17 `if (0 == 1; nope()) s = b[t];` (3 AST children: `[init, cond, then]`) is misread by `clang.py:420-422` as `if (0 == 1) { nope(); } else { s = b[t]; }`. **`clang.py` must remain strictly on `-std=c++14` AND `libclang_tree.py` must be hardened fail-closed against `hasInit`/`isConstexpr`.**
4. **LLVM `align 16` Undefined Behavior on Misaligned `float4` Loads:**
   In HIPRTC, `float4` (`HIP_vector_type<float, 4>`) is `alignas(16)`, lowering to LLVM IR `load <4 x float>, ptr addrspace(1) %p, align 16`. Even though AMDGPU `global_load_dwordx4` does not trap on 4B-aligned addresses, dereferencing a misaligned `align 16` pointer is **LLVM UB** (`ComputeKnownBits`/`InstCombine` can fold `offset % 4` to `0` and silently compute wrong results with no hardware trap). Static proof of `offset % 4 == 0` in `kernels.py` must be **mandatory (fail-closed)**.
5. **On-Disk Binary Cache Trust Boundary (`.lemma/` Is Untrusted):**
   In Lemma, `.lemma/` is untrusted (Pi has shell/write access in workspace mode, and repos commit `.lemma/`). Loading precompiled `.hsaco` binaries from `.lemma/` would let a reward-hacking Pi or poisoned git checkout bypass Bend completely and execute arbitrary unverified machine code under `"status: verified"`.
6. **Workgroup Global-Memory Coherence (`__syncthreads()`) & `lemma_as_index` Bounds Safety:**
   - `kernels.py:132-141` permits `grid == 1` kernels to write global memory → `__syncthreads()` → cross-thread read. On CDNA3 (MI300X), a single workgroup runs on one CU (shared vL1D), while on RDNA WGP mode (2 CUs with separate L0 caches per workgroup), soundness depends on HIPRTC emitting `s_waitcnt vmcnt(0)` + L0 invalidation (`buffer_gl0_inv`/`global_inv`) + `s_barrier`.
   - `tensor.py:245` checks `bound >= 1` but not `bound <= INT_MAX` (`2**31 - 1`) or `values.n <= INT_MAX`; passing `bound > INT_MAX` into `int32` wraps negative in `lemma_as_index`, breaking the `[0, bound)` guarantee. And `_AS_INDEX` must never be compiled with `-ffast-math`.

### 3.2 ROCm / HIP Systems & ABI Traps

1. **`hipDeviceProp_t` & `hipDeviceAttribute_t` ABI Fragility in `ctypes`:**
   ROCm 6.0+ exports legacy ROCm 5 `hipGetDeviceProperties` alongside versioned `hipGetDevicePropertiesR0600`, and struct layouts drift across ROCm 6.0–7.x. Even `hipDeviceAttribute_t` enums shift across major versions (and optional attributes like `hipDeviceAttributeNumberOfXcds` don't exist in ROCm 6.1). Hardcoding a `ctypes.Structure` for `hipDeviceProp_t` WILL segfault or silently read garbage.
2. **`hipFuncGetAttributes` Wrong API & Missing SGPR/AGPR Metadata:**
   `hipFuncGetAttributes` is the Runtime API for host stubs, NOT driver-API `hipFunction_t` (fails with `hipErrorInvalidDeviceFunction`). Driver-API `hipFuncGetAttribute` returns only VGPRs—not SGPRs, AGPRs, or kernarg layout.
3. **`gcnArchName` Target-ID Feature Suffixes (`gfx942:sramecc+:xnack-`) & `HSA_OVERRIDE_GFX_VERSION`:**
   MI300X reports `gfx942:sramecc+:xnack-` (or `xnack+` under `HSA_XNACK=1`). Colons break portable filenames, while stripping features to bare `gfx942` when compiling forces conservative `xnack=any` replay codegen or `hipErrorNoBinaryForGpu`. Hardcoding ELF `EF_AMDGPU_MACH` enum tables breaks on future SKUs; reading `"amdhsa.target"` directly from HSACO `.note` is 100% future-proof and honors `HSA_OVERRIDE_GFX_VERSION`/`HSA_XNACK`.
4. **`hipModuleLaunchKernel` `extra` Buffer Silent-Zero-Fill:**
   In Code Object v4/v5, `.kernarg_segment_size` includes 256+ bytes of `hidden_*` args appended after user parameters, while `HIP_LAUNCH_PARAM_BUFFER_SIZE` checks against **explicit** user args only. Undersizing or misaligning mixed `(ptr, int, ptr)` args causes silent zero-fill and GPU page faults.
5. **Memory Pool & GC Traps (`hipMallocAsync` vs. Python `__del__`):**
   ROCm's default `hipMemPoolAttrReleaseThreshold` is `0` (flushing back to KFD on every `stream.synchronize()`, giving zero caching). Worse, calling ANY HIP API (`hipSetDevice`, `hipEventRecord`, `hipFreeAsync`) inside Python `__del__` corrupts arbitrary threads' active device or segfaults during HSA `atexit` teardown.
6. **FP32 Division/Sqrt Precision Delta:**
   NVRTC defaults to IEEE correctly-rounded 0.5-ULP FP32 `/` and `sqrtf`. HIPRTC defaults to approximate `v_rcp_f32` (~1–2.5 ULP) unless `-fhip-fp32-correctly-rounded-divide-sqrt` is passed.
7. **ROCm Library Discovery & `libhiprtc-builtins`:**
   ROCm 6.1+ header-free `hiprtc` relies on `libhiprtc-builtins.so` (embedded PCH/headers; no on-disk headers guaranteed). Mixing `libamdhip64.so` and `libhiprtc.so` from different ROCm directories crashes.

### 3.3 Codebase Integration & UX Traps

1. **`gpu.available()` Signature & Silent CPU Fallback on `LEMMA_DEVICE=hip|cuda|gpu`:**
   Five existing tests monkeypatch `gpu.available` with zero-arg `lambda: True`, so `gpu.available()` MUST remain zero-argument. Meanwhile `verify.py:293`, `verify.py:445`, and `control_compile.py:86` currently allow silent CPU fallback on explicit GPU requests unless unified via `gpu.requires_gpu(device)`.
2. **Cache Fragmentation & `LEMMA_LLM=1` Token-Burn Footgun:**
   Nested `targets/<arch>/` directories break `kernel.dir`, `has_flat_candidate`, `named_sizes`, `has_saved_text`, `compiler.py:416,429`, `pi-sessions/` relative paths, `PROOF.bend` replay, `lemma verify --save`, and 10+ existing tests. Ignoring portable `candidate.cu` under default `LEMMA_LLM=1` would unexpectedly burn Pi tokens on checked-in caches.
3. **Default-Mode Pi Blindness (`LEMMA_PI_WORKSPACE=0`) & Weight-Reupload Timing Trap:**
   Default Pi mode has NO `bash` tool and NO `check.py`, so latency/register telemetry MUST live in `check_source()`. Timing `run(inputs)` without `run.immutable_inputs = True` re-uploads 500 MB weights over PCIe on every iteration.

---

## 4. Strategic & Architectural Advantages on AMD (Especially MI300X)

1. **Turns AMD's Library Gap into Lemma's Moat:** Where PyTorch/JAX on ROCm fall back to slow unfused ops or suboptimal MIOpen/Triton paths—especially on fused training steps, recurrent scans (LIF, gated linear scans, prefix sums), small-batch decode, and KV-cache updates—Lemma synthesizes and formally verifies bespoke fused kernels with **zero vendor math-library dependencies**.
2. **Narrower TCB Front-End-to-Compiler Gap (Clang ↔ Clang) & Open Compiler Stack:** Both `libclang` and AMD `hiprtc` (COMgr) share Clang/LLVM parser & semantic-analysis lineage (unlike `libclang` vs. proprietary EDG NVRTC). The open AMDGPU stack gives exact HSACO ELF metadata (VGPR/SGPR/AGPR/LDS/scratch/kernargs) and automated ISA auditing.
3. **MI300X Memory Bandwidth & Capacity Advantage:** MI300X's **192 GB HBM3 @ 5.3 TB/s** + **256 MB Infinity Cache (MALL)** + **304 CUs** directly accelerates Lemma's core sweet spot: memory-bandwidth-bound FP32 decode, unembed (`151936 × 896`), KV-cache updates, and recurrent scans—and allows keeping much larger models & batches resident without host-mirror paging.
4. **Larger Default Static LDS Without Dynamic Shared-Memory Boilerplate:** MI300X provides **64 KB static LDS per CU** (and CDNA4 `gfx950` provides 160 KB/CU; RDNA2/3/4 provides 128 KB/WGP) vs. 48 KB default static `__shared__` on NVIDIA—allowing larger single-launch fused kernels inside Lemma's static `__shared__ float buf[N]` subset.
5. **First-Class Profiling on MI300X:** Unlike consumer RDNA GPUs, MI300X has full hardware support for both **`rocprofv3`** (timeline/kernel latency stats) and **`rocprof-compute`** (formerly Omniperf: Speed-of-Light, LDS/vL1D/L2/HBM roofline, and ATT instruction-level stall tracing).

---

## 5. Bottlenecks Analysis (MI300X-Focused)

| Bottleneck | Severity | Mechanism on MI300X (`gfx942`) & General AMD | Concrete Mitigation |
|---|---|---|---|
| **1. FP32 VALU Ceiling (No MFMA, No FP16/BF16, No Wave Shuffles)** | **Critical (large GEMM)** | Lemma lifts only FP32 scalar VALU + LDS reductions. On MI300X, FP32 VALU is ~81.7 TFLOPS vs. 163.4 TFLOPS FP32 MFMA and 1,307 TFLOPS BF16 MFMA; intra-wave reductions pay LDS + `s_barrier`. | Phase 1–2: win on bandwidth/launch-bound workloads + full HSACO VGPR/SGPR/AGPR/LDS/scratch telemetry + Phase 2 `__launch_bounds__`. Phase 3: `float4` stores, target-sound wave reductions, FP16/BF16 & MFMA/WMMA. |
| **2. HIPRTC Cold-Compile Latency (5×–15× Slower than NVRTC)** | **High (startup & Pi loop)** | COMgr runs full Clang + LLVM + AMDGPU + LLD + OCML bitcode linking (~0.5–2.5s vs. ~50–150ms for NVRTC). | Invoke HIPRTC **only after** Bend proves the candidate; use **L1 in-memory process cache** (keyed by `(sha256(src), names, target_id, flags)`) inside the default TCB—eliminating 24× recompilation on Qwen/Granite with zero TCB expansion. Optional opt-in L2 disk cache outside `.lemma/` (`LEMMA_HSACO_CACHE=1`, off by default & disabled in strict/Pi modes). |
| **3. VGPR/SGPR Pressure, Scratch Spilling & `block 1024` Resource Failures** | **High (runtime perf)** | Thread-private `float acc[N]` arrays (`llm.py:111`, e.g., Qwen `float g[24]; float u[24]`) cause aggressive AMDGPU VGPR allocation, spilling to HBM through MI300X's 32 KB vL1D, or `hipErrorLaunchOutOfResources` on `block 1024` (16 Wave64s/CU = 4 waves/SIMD). | Parse exact `.vgpr_count`, `.sgpr_count`, `.agpr_count`, `.private_segment_fixed_size` (scratch), `.group_segment_fixed_size` (LDS) directly from HSACO ELF notes + `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor` and return them to Pi in `check_kernel`. Add AST-parsed `__launch_bounds__` in Phase 2. |
| **4. Wave64 vs. Wave32 Misalignment** | **High (runtime perf)** | `llm.py:108` hardcodes 32-lane warps; shipped kernels use `block 32` (`logits`) and `block 112` (`block-dde5757e1892`), wasting 50% and 25% of SIMD lanes on MI300X Wave64. | Parameterize `llm._instructions(device_info)` on `warp_size=64` (stride `c * 256 + lane * 4` = 1024 B = 8 × 128 B L2 lines on MI300X), prefer `block` ∈ `{64, 128, 256}`, and warn whenever `block % warp_size != 0`. |
| **5. Dispatch & Allocation Overhead on Microsecond Kernels** | **Medium-High** | Microsecond kernels (10–60 µs) are exposed to ~3–8 µs AQL dispatch and `hipMalloc`/`hipFree` stalls in `resident()`. | Event-gated size-bucketed caching allocator over `hipMalloc`/`hipFree` (pure-Python `__del__`) + HSACO-verified `extra` kernarg buffers updated in-place via `ctypes` + `hipHostMallocNonCoherent` pinned staging. |
| **6. Multi-XCD L2 Thrashing on MI300X SPX Mode** | **Medium (large GEMM)** | MI300X SPX exposes 8 XCDs × 38 CUs (304 CUs), each XCD having a 4 MB L2; default round-robin block dispatch across XCDs thrashes per-XCD L2 on 2D tiled GEMMs. | Query CU count & XCD count dynamically (handles SPX=8 vs. CPX=1); document `ipoly`-compatible 1D block grouping in prompts; add Tier 1 bijective block-permutation proof lemmas in Phase 3. |
| **7. LLM Training Asymmetry & Default-Mode Profiler Blindness** | **Medium** | LLMs know CUDA far better than ROCm; default Pi mode (`LEMMA_PI_WORKSPACE=0`) has no shell. | Keep familiar CUDA∩HIP kernel syntax; return GPU event median latency + full HSACO register/LDS/spill/occupancy stats directly in `check_kernel` (works in both default & workspace modes); detect `rocprofv3`/`rocprof-compute` in workspace mode. |

---

## 6. Holistic Multi-Backend Design

### 6.1 Non-Negotiable Architectural Invariants

1. **Zero Source Rewriting for Executed Code (Strict TCB):** Only the exact ASCII byte string `src` lifted by `clang.py`/`kernels.py` (or `cuda.py`) and proved by Bend (plus trusted `_AS_INDEX`) ever reaches `hipModuleLoadData` / `hipModuleLaunchKernel` (or `RawModule`/`RawKernel`), compiled with `num_headers=0` and zero prepended headers or `hipify` rewriting. Compile-only diagnostic probes (`_probe_device`, `check_symbols`) never call `hipModuleLoad*`.
2. **Untrusted `.lemma/` Directory:** Nothing loaded from `.lemma/` is ever trusted as executable machine code. Every candidate text is re-lifted and re-proved by Bend before compilation; precompiled binaries are **never** loaded from `.lemma/`.
3. **Fail-Closed C++14 Frontend & Provable Macro/Symbol Isolation:** `clang.py` stays strictly on `-std=c++14` (immune to C++17 `IfStmt.hasInit` bugs), `libclang_tree.py` fails closed on unknown constructs, `kernels.py` proves `float4` 16-byte alignment (`offset % 4 == 0`) statically, `cuda.py` enforces symmetric identifier safety, and `backend.check_symbols()` proves zero macro or global-symbol collisions against the exact loaded `libhiprtc.so` (and `nvrtc`).
4. **Zero Fragile C Struct Bindings in `ctypes`:** `lemma/hip.py` never binds `hipDeviceProp_t` or `hipFuncAttributes` as hardcoded `ctypes.Structure`s. All kernel metadata, target IDs (`"amdhsa.target"`), and kernarg layouts come from **HSACO ELF `.note` (`NT_AMDGPU_METADATA`)**, a self-describing MessagePack schema.
5. **PyTorch-Style Transparent Backend Experience:** User code never needs vendor conditionals. With default `LEMMA_DEVICE=auto`, Lemma detects NVIDIA CUDA or AMD ROCm automatically, passes exact hardware properties (`DeviceInfo`) to Pi, and runs seamlessly on either vendor.

---

### 6.2 Architecture Overview

```mermaid
flowchart TD
    PY["Python @lm.compile<br/>(Identical User Code on NVIDIA &amp; AMD)"] --> IR["Core IR (spec.lm)<br/>Hardware-Agnostic"]
    IR --> CACHE{"Flat Cache Lookup<br/>verify.find_candidate(d, arch)<br/>candidate.&lt;arch&gt;.cu → candidate.cu"}
    CACHE -- "Miss" --> PI["Pi / LLM Proposer<br/>(DeviceInfo + Arch Rules +<br/>check_kernel Latency &amp; Resource Stats)"]
    PI --> SRC["Verbatim Kernel Source (src)<br/>CUDA ∩ HIPRTC C++14 Subset"]
    CACHE -- "Hit" --> SRC
    SRC --> SCREEN["clang.py / cuda.py Screening<br/>(Static Guard + backend.check_symbols Probe)"]
    SCREEN --> CLANG["libclang_tree.py<br/>(-x cuda -nocudainc -std=c++14)"]
    CLANG --> LIFT["kernels.py / cuda.py<br/>(Mandatory float4 % 4 == 0 + Plan.shared_bytes)"]
    LIFT --> BEND["Bend Verifier (Proof over ℝ)"]
    BEND -- "Proved Only" --> GPU["lemma/gpu.py → GpuBackend Protocol<br/>(Auto-Detects CUDA or HIP)"]
    GPU --> CUDA["CudaBackend (NVIDIA: CuPy / NVRTC)"]
    GPU --> HIP["HipBackend (AMD: lemma/hip.py — libamdhip64 + libhiprtc)<br/>HSACO ELF Parser + Event-Gated Pool + L1 In-Memory Cache"]
```

---

### 6.3 Layer 1: Unified GPU Backend Abstraction (`lemma/gpu.py` + `lemma/hip.py`)

#### Unified Device & Backend Selection (Preserving Zero-Arg `gpu.available()`)
- `LEMMA_DEVICE` accepts: `"auto"` (default — probes available GPU backend automatically), `"gpu"` (any GPU required), `"cuda"` (NVIDIA required), `"hip"` (AMD required), `"cpu"` (interpreter only).
- `LEMMA_BACKEND` (optional tie-breaker when `LEMMA_DEVICE` is `"auto"` or `"gpu"` on a multi-vendor machine): `"cuda"` or `"hip"`.
- Helpers in `lemma/gpu.py`:
  - `gpu.requires_gpu(device: str | None = None) -> bool`: reads `device` or `os.environ.get("LEMMA_DEVICE", "auto")`, returns `dev in ("gpu", "cuda", "hip")`.
  - `gpu.select_backend() -> GpuBackend | None`: reads `LEMMA_DEVICE` and `LEMMA_BACKEND`; returns `None` if `"cpu"` or if the requested vendor is unavailable (never silently substituting NVIDIA for `"hip"` or vice versa).
  - **`gpu.available() -> bool` (STRICTLY ZERO ARGUMENTS):** returns `select_backend() is not None`. Preserves 100% compatibility with all 5 existing tests that monkeypatch `gpu.available` with `lambda: True` (`test_admission.py:33`, `test_llm_cuda_only.py:56,74,89`, `test_compile.py:1307`).
  - `gpu.device_info(device_id: int = 0) -> DeviceInfo | None`: returns active backend's `DeviceInfo` (so users and tools can always inspect which backend/device is active, just like `torch.cuda.get_device_properties` / `torch.version.hip`).
- **Fail-closed across ALL call sites:**
  - `verify.py:293` & `control_compile.py:86`: check `gpu.requires_gpu(device)` (preserving `"no proved CUDA"` in the error string matched by `test_gpu.py:121`, `test_llm_cuda_only.py:59,91`, and `test_control.py:292`, and `"on the GPU"` in `kernel.detail` matched by `test_gpu.py:137`).
  - `verify.py:445` (`_candidate`): if `gpu.requires_gpu(device)` and `not gpu.available()`, **refuse installation** (`kernel.status = "rejected"`, detail `f"LEMMA_DEVICE={device}, but no matching GPU backend is available"`)—eliminating silent CPU fallback on cache hits.
  - `agent_workspace.py:18` (`_write_check_script`): forward `("LEMMA_DEVICE", "LEMMA_BACKEND", "LEMMA_CACHE", "LEMMA_RETUNE", "LEMMA_DTYPE", "LEMMA_BEND", "LEMMA_STRICT")` into `check.py`.

#### `DeviceInfo` & `KernelStats` Metadata
```python
@dataclass(frozen=True)
class DeviceInfo:
    vendor: Literal["nvidia", "amd"]
    device_id: int
    name: str                    # e.g., "AMD Instinct MI300X" or "NVIDIA GeForce RTX 5090"
    arch: str                    # filesystem-safe base ISA: "gfx942", "gfx1100", "sm_120"
    target_id: str               # exact compiler target: "gfx942:sramecc+:xnack-", "sm_120"
    arch_family: str             # "cdna2", "cdna3", "cdna4", "rdna3", "rdna4", "blackwell", ...
    compute_units: int           # SMs (NVIDIA) or CUs (AMD) — dynamic (304 SPX / 38 CPX on MI300X)
    xcd_count: int               # 8 on MI300X SPX, 1 on CPX / RDNA / NVIDIA / ROCm 6.1 fallback
    warp_size: int               # 64 (CDNA) or 32 (RDNA, NVIDIA)
    shared_mem_per_block: int    # max static LDS/SMEM per block in bytes (65536 MI300X / 49152 NV)
    shared_mem_per_cu: int       # 64KB CDNA2/3, 128KB RDNA2/3/4 WGP, 160KB CDNA4 gfx950
    max_threads_per_block: int   # 1024
    integrated: bool             # True on APUs (MI300A, Strix Halo)
    compiler_version: str        # e.g., "hiprtc-6.3" or "nvrtc-13.0"

@dataclass(frozen=True)
class KernelStats:
    name: str
    vgprs: int                   # VGPRs/thread on AMD, regs/thread on NVIDIA
    sgprs: int | None            # SGPRs/wave on AMD (None on NVIDIA)
    agprs: int | None            # AGPRs/thread on CDNA (None otherwise)
    shared_bytes: int            # static LDS / shared memory bytes
    scratch_bytes: int           # per-thread spill / local memory bytes
    max_active_blocks: int       # live occupancy per CU/SM for this launch's block size
```

#### Complete `GpuBackend` Protocol (CuPy-Free `gpu.py`)
Refactor `lemma/gpu.py` so `GpuProgram`, `Resident`, `ResidentIndex`, and `_Packed` contain **zero `import cupy`**:
1. **Unify `GpuProgram.__call__` & `GpuProgram.resident`:**
   - `_Packed` drops CuPy `self.views` and exposes raw `device_ptr(name) -> int` + `copy(...)` + `put(...)`.
   - `gpu._Packed(backend, sizes, dtype, direct=...)` takes a `GpuBackend` (or defaults to `gpu.select_backend()` when `backend is None`); update `tests/test_float4.py:165` to drop its direct `import cupy`.
   - `GpuProgram.__call__` launches via the same pre-built launch blocks (`launch_block`, with `launch_raw` fallback when `self.direct is None`), copies updated `own` buffers back via `backend.memcpy_d2h(...)`, and calls `stream.synchronize()` unconditionally before blocking D2H copies (dropping CUDA's `if stream.ptr:` quirk at `gpu.py:326`).
   - Preserves exact `GpuProgram.__init__(self, src: str, prog: Program, *, plan=None)` signature (`tests/test_admission.py:26`) and records `self.device_id = backend.current_device()`.
2. **Backend-Owning `DeviceBuffer` & Refcounted `PinnedBuffer`:**
   - `DeviceBuffer`: tracks `(ptr, nbytes, device_id, backend, _readers: set[Stream])`. Preserves object identity (`out["ret1"].alloc is keys.alloc` in `tests/test_kv_cache.py:512`). `Resident.download()` calls `self.alloc.backend.memcpy_d2h(host, self.ptr, self.n * 4, self.stream)` — zero `import cupy` inside `Resident`.
   - `PinnedBuffer`: allocates `hipHostMallocNonCoherent` (AMD) or `cp.cuda.alloc_pinned_memory` (NVIDIA), exposes a NumPy-compatible buffer via a refcounted owner object held as the NumPy array's `.base` so pinned memory is never freed while views are alive, and queues deallocation purely in Python if GC'd.
3. **Complete `GpuBackend` Method Surface:**
   - `info(device_id: int = 0) -> DeviceInfo`
   - `current_device() -> int`, `ensure_device(device_id: int) -> None` (`_ensure_context()` on CUDA; `hipSetDevice(device_id)` on HIP)
   - `current_stream(device_id: int) -> Stream` (`synchronize()`, `record() -> Event`, `wait_event(ev)`, `ptr: int`)
   - `alloc_device(nbytes: int, device_id: int, stream: Stream) -> DeviceBuffer`
   - `alloc_pinned(nbytes: int, device_id: int) -> PinnedBuffer`
   - `memcpy_h2d(dst_ptr, src_ptr, nbytes, stream=None)` & `memcpy_d2h(dst_ptr, src_ptr, nbytes, stream=None)` (backend-native enum constants; explicit `stream.synchronize()` on sync calls)
   - `compile_module(src: str, names: tuple[str, ...], device_id: int) -> CompiledModule` (`get_function(name)`, `stats(name, block) -> KernelStats`)
   - `build_launch_block(func, grid, block, arg_specs) -> LaunchBlock`, `launch_block(block, stream)`, and `launch_raw(func, grid, block, args, stream)` (preserving `program.direct = None` fallback tests in `test_kv_cache.py:495` and `test_kernels.py:1406` on both CUDA and HIP)
   - `as_index(values: Resident, bound: int) -> ResidentIndex` (validates `1 <= bound <= INT_MAX` and `values.n <= INT_MAX`; launches on `values.stream`)
   - `time_callable(fn, stream: Stream, warmup: int = 3, runs: int = 9) -> float` (GPU event median latency in ms)
   - `check_symbols(identifiers: frozenset[str], fn_names: frozenset[str], device_id: int) -> None` (cached compile-only macro & global-namespace collision verifier)

---

### 6.4 Layer 1B: Native `_HipBackend` (`lemma/hip.py`) — Solving Every ROCm Systems Landmine

1. **Deterministic Linux & Windows Library Discovery:**
   - **Linux:** Search in order: default loader (`libamdhip64.so.7`, `libamdhip64.so.6`, `libamdhip64.so`), `$ROCM_PATH/lib`, `$HIP_PATH/lib`, `/opt/rocm/lib`, `/usr/lib/x86_64-linux-gnu`, and PyTorch's bundled `_rocm_sdk_core/lib` (if present). Resolve the loaded `libamdhip64.so`'s exact directory via `dladdr(cast(lib.hipInit, c_void_p), byref(Dl_info))` (~15 lines, glibc & musl compatible) and load `libhiprtc.so` from the **exact same directory**.
   - **Windows:** Search `%HIP_PATH%\bin` / `System32` for `amdhip64_7.dll`, `amdhip64_6.dll`, `amdhip64.dll`; resolve its exact directory via `kernel32.GetModuleFileNameW(lib._handle, ...)` and load the matching major-version `hiprtc07*.dll` / `hiprtc06*.dll` from that same directory.
   - **Minimum version & `libhiprtc-builtins` gate:** Call `hipInit(0)` and `hiprtcVersion(&major, &minor)` (require `>= (6, 1)`). Run a 1-time cached probe per `device_id` (saving/restoring `hipGetDevice`/`hipSetDevice(device_id)` around it) compiling `__global__ void _p(float* o){ o[threadIdx.x] = expf(1.0f); }` with **no** `--offload-arch` (never calling `hipModuleLoadData`), which simultaneously verifies `libhiprtc-builtins` works AND yields the exact runtime HSACO metadata.
   - **Mandatory `_check(err)` wrapper** on every HIP/HIPRTC call, with explicit non-fatal handling ONLY where documented (`hipEventQuery == hipErrorNotReady` and optional `hipDeviceGetAttribute == hipErrorInvalidValue`).

2. **ABI-Immune Device Introspection (Zero `hipDeviceProp_t` Structs, Zero `EF_AMDGPU_MACH` Tables):**
   - `name`: `hipDeviceGetName(buf, 256, dev)`.
   - `target_id`, `arch`, `warp_size`: parsed directly from the 1-time probe HSACO `.note` (`NT_AMDGPU_METADATA`):
     - `target_id = meta["amdhsa.target"].split("--", 1)[1]` (e.g., `"gfx942:sramecc+:xnack-"`, automatically honoring `HSA_OVERRIDE_GFX_VERSION` and `HSA_XNACK`, 100% future-proof across every AMD SKU).
     - `arch = target_id.split(":", 1)[0]` (e.g., `"gfx942"`, filesystem-safe).
     - `warp_size = meta["amdhsa.kernels"][0][".wavefront_size"]` (`64` on MI300X, `32` on RDNA).
   - Integer attributes (`compute_units`, `shared_mem_per_block`, `max_threads_per_block`, `integrated`, optional `xcd_count`): queried via `hipDeviceGetAttribute` using a `hipRuntimeGetVersion()`-gated enum map (ROCm 6.x vs. 7.x). Optional attributes like `hipDeviceAttributeNumberOfXcds` (added in ROCm 6.2) treat `hipErrorInvalidValue` as graceful fallback (`1`), never crashing ROCm 6.1. `shared_mem_per_cu` uses `shared_mem_per_block` with arch-family table (`64 KB` CDNA2/3, `128 KB` RDNA2/3/4 WGP, `160 KB` CDNA4 `gfx950`).

3. **Zero-Dep HSACO ELF `.note` (`NT_AMDGPU_METADATA`) Parser (~70 lines of Python):**
   - Parses ELF64 `PT_NOTE` / `.note` (`name == b"AMDGPU\x00"`, `type == 32`, MessagePack payload) directly from `hiprtcGetCode()` bytes.
   - Extracts `"amdhsa.target"` and per-kernel `.name`, `.vgpr_count`, `.sgpr_count`, `.agpr_count`, `.group_segment_fixed_size` (LDS bytes), `.private_segment_fixed_size` (scratch spill bytes), `.wavefront_size`, and `.args`.
   - Combined with `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, block, 0)` for live occupancy.

4. **Exact HSACO-Driven `hipModuleLaunchKernel` `extra` Parameter Blocks:**
   - Filter out hidden kernargs (which ROCclr appends automatically):
     ```python
     explicit_args = [a for a in kmeta[".args"] if not a.get(".value_kind", "").startswith("hidden_")]
     explicit_kernarg_size = max((a[".offset"] + a[".size"] for a in explicit_args), default=0)
     ```
   - Assert `len(explicit_args) == len(arg_specs)` and every user arg's `.size` matches `8` (pointer) or `4` (`int32`).
   - For 0-arg kernels (`explicit_kernarg_size == 0`), pass `extra = None`. Otherwise allocate one persistent `ctypes.c_ubyte * explicit_kernarg_size` buffer and persistent `ctypes.c_size_t(explicit_kernarg_size)` with `extra = (c_void_p * 5)(1, addressof(buf), 2, addressof(sz), 0)`.
   - `launch_raw` packs a fresh buffer from the exact same `explicit_args` table for `program.direct = None` fallback.

5. **Mandatory Soundness Flags & FP32 Precision Policy in `hiprtcCompileProgram`:**
   - Pass verbatim `src` to `hiprtcCreateProgram(&prog, src.encode("ascii"), b"candidate.cu", 0, None, None)`.
   - **Mandatory flags (fail-closed at backend init if rejected — only probe alternative *spellings*, NEVER silently omit a soundness flag):**
     1. `f"--offload-arch={info.target_id}"`
     2. `"-std=c++17"` (ROCm 6/7 builtin header compatibility while `clang.py` enforces the stricter C++14 subset)
     3. `"-fno-strict-aliasing"` (mandatory TBAA protection for `float4*` ↔ `float*`)
     4. `"-Werror=macro-redefined"` (mandatory macro-redefinition protection)
     5. IEEE FP32 denormals: probe spelling `"-fno-gpu-flush-denormals-to-zero"` then `"-fdenormal-fp-math-f32=ieee"` — fail backend init if neither is accepted.
     - *(Note: `-Werror=shadow` is intentionally NOT passed because `clang.py:368-376` permits local variable shadowing (`base#2`, `base#3`) matching NVRTC, while macro-induced shadowing is already 100% eliminated by `check_symbols()` below.)*
   - **FP32 Division & Sqrt Precision Policy:** Pass `"-fhip-fp32-correctly-rounded-divide-sqrt"` by default on both candidate kernels and `_AS_INDEX` (matching NVRTC's IEEE 0.5-ULP `/` and `sqrtf`, preventing spurious `NumericMismatch` warnings on RMSNorm/softmax with <5% overhead since divs sit outside inner dot loops; verify via Phase 1 MI300X microbenchmark on `logits` and `attend_decode`). Expose `LEMMA_HIP_FAST_DIV=1` only as explicit opt-in for candidate kernels (NEVER applied to `_AS_INDEX`). Never pass `-ffast-math`.

6. **Provable Macro & Global-Namespace Collision Verifier (`check_symbols`):**
   - Replaces unimplementable `-E -dM` / disk-header introspection (COMgr rejects `-E -dM`, and `hiprtc_runtime.h` is embedded inside `libhiprtc-builtins.so`).
   - Maintains process-local verified sets `_verified_non_macros: set[str]` and `_verified_free_fn_names: set[str]`.
   - For any new candidate `src`, computes (after stripping comments via `clang.strip_comments(src)` so macro names in comments never trigger false rejections):
     - `unseen_ids = extract_identifiers(strip_comments(src)) - _CUDA_WORDS - THREAD - BUILTINS - _verified_non_macros`
     - `unseen_fns = user_function_names(src) - _verified_free_fn_names`
   - If either is non-empty, runs **one compile-only** `hiprtcCompileProgram` probe (NEVER calling `hiprtcGetCode` or `hipModuleLoadData`):
     ```cpp
     #ifdef <id>
     #error "LEMMA_MACRO_COLLISION: <id>"
     #endif
     ...
     struct _lemma_tag_<fn> {};
     typedef _lemma_tag_<fn> <fn>;
     ...
     __global__ void _lemma_sym_check() {}
     ```
   - Verified on Clang 21: `typedef _lemma_tag_<fn> <fn>;` fails compilation if `<fn>` collides with **any** prior function, overload, function template, variable, typedef, struct, enum, or namespace in `hiprtc`'s global namespace—and `#ifdef <id>` catches **100%** of predefined macros in every current and future ROCm release.
   - On success, adds `unseen_ids` and `unseen_fns` to the verified caches (amortizing to **zero** probes after warmup). On failure, leaves `_verified_*` untouched, parses the colliding symbol(s) from `hiprtcGetProgramLog` (bisecting if needed), and rejects `src` cleanly. *(Works identically on NVRTC as well.)*

7. **Pure-Python-`__del__` Event-Gated Caching Allocator (Zero GC/Thread/Stream/Shutdown Hazards):**
   - Built over `hipMalloc`/`hipFree` per `device_id` with power-of-two / 256-byte size buckets (avoiding `hipMallocAsync`'s default `release_threshold=0` thrashing and RDNA/Windows driver issues).
   - **Zero HIP API calls inside `__del__`:** `DeviceBuffer.__del__` ONLY does a thread-safe `retire_deque.append((ptr, bucket, device_id, tuple(readers)))` (and is a no-op if `_SHUTTING_DOWN` via `atexit`).
   - Every `DeviceBuffer` tracks `_readers: set[Stream]` (updated whenever `resident()` passes a `Resident` input to a launch on a stream; cross-stream inputs also insert `launch_stream.wait_event(ev)` or wait on all reader streams before reuse).
   - Inside `alloc_device(nbytes, device_id, stream)` (where `ensure_device(device_id)` is already active):
     1. Drain `retire_deque` entries for `device_id`: record pooled `hipEventCreateWithFlags(&ev, hipEventDisableTiming)` events on each reader stream (per-device event pool) and move `(events, ptr, bucket)` to `pending_retire`.
     2. Poll `pending_retire` via `hipEventQuery(ev)`: `hipSuccess` → all done, return events to pool and move `(ptr, bucket)` to `ready_buckets[bucket]`; `hipErrorNotReady` (`600`) → keep pending (NOT a fatal `_check` error); any other code → raise.
     3. Pop from `ready_buckets[bucket]` if non-empty, else `hipMalloc` (retrying after draining all pending events + freeing unused ready blocks on `hipErrorOutOfMemory`).
   - Result: microsecond-fast zero-sync allocation in `resident()`, 100% immune to GC thread-local `hipSetDevice` corruption, cross-stream UAF, and `atexit` segfaults.

8. **TCB-Safe L1 In-Memory HSACO Cache (and Strictly Opt-In L2):**
   - **Default (inside TCB):** Process-local L1 in-memory LRU dict keyed by `(sha256(src), names, target_id, tuple(flags))` → HSACO bytes + parsed metadata. Eliminates 24× recompilation across Qwen/Granite layers with zero TCB expansion.
   - **Optional L2 disk cache:** Strictly opt-in via `LEMMA_HSACO_CACHE=1` (default OFF; **forcibly disabled** when `LEMMA_STRICT=1` or during **any** Pi session in `agent_workspace.propose`, regardless of `LEMMA_PI_WORKSPACE`; added to `PROTECTED_ENV_VARS` in [check_tier1_pr.py](../scripts/check_tier1_pr.py)). Stored outside `.lemma/` in `$XDG_CACHE_HOME/lemma/hsaco/`, keyed by `(sha256(src), names, target_id, tuple(flags), sha256(libhiprtc_path))`.

---

### 6.5 Layer 2: TCB Parser, Screening & Lifter Hardening (`clang.py`, `libclang_tree.py`, `kernels.py`, `cuda.py`)

1. **Keep `clang.py` Strictly on `-std=c++14` + Harden `libclang_tree.py`:**
   - Do NOT bump `clang.py` or NVRTC to `-std=c++17` (eliminates the C++17 `IfStmt.hasInit` false-positive exploit).
   - As defense-in-depth in `libclang_tree.py:235`, explicitly reject any `IF_STMT` with an init statement (`;` before `)`) or `constexpr` `if`, with C++17 regression tests in [test_libclang.py](../tests/test_libclang.py).
   - Keep `-x cuda --cuda-device-only -nocudainc -nocudalib -std=c++14` in production (works on macOS/Linux without AMDGPU Clang targets); gate `-x hip --offload-arch=gfx900` parity tests in [test_libclang.py](../tests/test_libclang.py) to hosts whose system `clang` includes the AMDGPU target.

2. **Close Overload-Hijacking & Macro-Shadowing Holes Without Breaking Existing Kernels:**
   - Keep `float[N]`/`float*` → `const float*` valid for user `__device__` helpers (preserving `transformer_encoder.cu`, `image_resnet.cu`, and `tests/test_kernels.py:199`).
   - Close overload hijacking completely via two layers:
     1. **Static blocklist (CPU-only & GPU):** Ban `auto` in `VarDecl`; ban known CUDA/HIP macros & typedefs (`warpSize`, `half`, `half2`, `float2..4`, `int2..4`, `uint2..4`, `double1..4`, `char1..4`, `short1..4`, `long1..4`, `dim3`, `size_t`, `int32_t`, `uint32_t`, `int64_t`, `uint64_t`, `hipThreadIdx_*`, `hipBlockIdx_*`, `hipBlockDim_*`, `hipGridDim_*`, `HIP_SYMBOL`, `HIP_KERNEL_NAME`, `HIP_VERSION*`, `hipLaunchKernelGGL`) as **all identifiers** — and sync **ONLY these macro/typedef names** into `cuda.RESERVED` (NOT builtin function names like `min`/`max`/`all`/`any`, avoiding unnecessary `spec.lm` renaming). Ban known math/device builtins (`sinf`, `cosf`, `tanf`, `tanhf`, `modff`, `frexpf`, `sincosf`, `rsqrtf`, `rintf`, `min`, `max`, `abs`, `atomicAdd`, `shfl*`, `ballot`, `clz`, `popc`, `make_float4`, etc.) in `#define` and `FunctionDecl` names.
     2. **Dynamic exact verification (on GPU):** Invoke `backend.check_symbols(identifiers, fn_names, device_id)` before loading any kernel—mathematically proving zero macro collisions and zero global-namespace function/overload collisions against the exact loaded `libhiprtc.so` (and `nvrtc`).
   - **Harden Legacy `cuda.py`:** Enforce the exact same `__*` ban, `RESERVED` checks on locals/loops/params/kernels, and `backend.check_symbols()` check when compiling legacy single-store kernels.

3. **Mandatory Static `float4` Alignment Proof (`clang.py` + `kernels.py`):**
   - In `clang.py:vector()` (`clang.py:516-520`), tag the base `float4` load (e.g., `Node("index", "float", "const4", ...)` on `.x` or explicit alignment marker) so `kernels.py` sees the `float4` offset.
   - In `kernels.py`, enforce **`ipoly.divide(flat_offset, 4, self.hi)[1] == {}`** (fail-closed `Reject` if unprovable) for every `float4` load.
   - Update `tests/test_float4.py:87`: move `WRONG["the chunks overlap"]` (`x + t * 8 + c * 2`, misaligned) to `REFUSED`, and replace it in `WRONG` with an aligned overlapping offset (e.g., `x + t * 8 + c * 4` on overlapping chunks or `c * 0`).

4. **Static Shared-Memory Accounting (`Plan.shared_bytes`) & `lemma_as_index` Bounds Check:**
   - Compute `Plan.shared_bytes: dict[str, int]` by scanning ALL `__shared__` declarations in each kernel AST (including after early `return;`), so `GpuProgram` reports clear pre-launch errors if a kernel exceeds `device.shared_mem_per_block`.
   - Enforce `1 <= bound <= 2**31 - 1` and `values.n <= 2**31 - 1` in `tensor.py:245` and `gpu.py:as_index`, and launch `lemma_as_index` on `values.stream`.

5. **Sound `__launch_bounds__(M[, B])` Support (Phase 2 — AST-Parsed via Spelling Location, Never Regex-Stripped):**
   - Deferred to Phase 2 (after `_HipBackend` + HSACO VGPR/spill telemetry proves real occupancy bottlenecks on MI300X).
   - Define `#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))` in `clang.PRELUDE` and add `__launch_bounds__` to `_CUDA_WORDS`.
   - In `libclang_tree.py`: identify `CUDALaunchBoundsAttr` on `UNEXPOSED_ATTR` via **`clang_getSpellingLocation(cur.location)`** verifying the spelling file is `prelude.h` and offset matches the `launch_bounds` token in `PRELUDE` (100% immune to user macros `#define MY_LB __launch_bounds__(1)`, comments, and `[[...]]` spoofing). Emit the exact child expression cursors `[self.node(k) for k in kids]` padded to length 3 with `{}` (exact `clang -ast-dump=json` parity for [test_libclang.py](../tests/test_libclang.py)).
   - In `clang._Reader` + `kernels.py`: evaluate the 1 or 2 integer constant expressions on the parsed AST; allow at most 1 `CUDALaunchBoundsAttr` on `__global__` functions only; reject 3rd argument (CUDA cluster vs. HIP EU semantic mismatch); enforce `1 <= M <= 1024`, `1 <= B <= 1024`, and `launch.block <= M` for every launch. Update `_KERNEL_HEAD` (or handle `__restrict__` in AST) so `__global__ __launch_bounds__(256) void k(float* __restrict__ out)` works cleanly.

---

### 6.6 Layer 3: Flat Target-Aware Cache Semantics (`verify.py`, `compiler.py`, `cli.py`)

**Keep `.lemma/<fn>-<spec_hash>/` flat.**
- **Phase 1:** Keep existing `candidate.cu` (multi-vendor isolation already works via `LEMMA_CACHE`).
- **Phase 2 (Multi-Target Coexistence via Flat Sibling Files):**
  ```
  .lemma/<fn>-<spec_hash>/
      spec.lm                     # hardware-agnostic spec
      candidate.cu                # portable / default candidate (unchanged!)
      candidate.gfx942.cu         # MI300X-tuned sibling (base `info.arch`, no colons!)
      candidate.gfx942.session    # provenance for candidate.gfx942.cu
      PROOF.gfx942.bend           # optional arch-specific manual proof (falls back to PROOF.bend)
      PROOF.bend / CLAIM.bend / PROOF.auto.bend / report.txt / candidate.session / pi-sessions/
  ```
- **Exact Plumbing Rules (Closing All 5 Integration Edges):**
  1. **Single resolver `verify.find_candidate(d, arch=None)`:** Checks explicit `candidate_path` → `d / f"candidate.{arch}.cu"` (when `arch` is active) → `d / "candidate.cu"`. Used uniformly across `has_flat_candidate`, `has_saved_text`, `named_sizes`, `compiler.py:416,429`, `verify.attach`, `cli.py`, and `examples/benchmark_torch_compile.py:164`.
  2. **Separate session provenance:** Publishing `candidate.<arch>.cu` writes `candidate.<arch>.session` (never clobbering portable `candidate.session`).
  3. **`named_sizes` preserves filename:** When `named_sizes` proves a cross-shape `candidate.<arch>.cu` at a new shape, it copies to `d / os.path.basename(path)` (`candidate.<arch>.cu`) and copies its matching `.session`—never relabeling an arch-specific kernel as portable `candidate.cu`.
  4. **`prove_text(..., arch=None)` proof replay:** Checks `d / f"PROOF.{arch}.bend"` (when `arch` is set) then `d / "PROOF.bend"`.
  5. **Workspace vs. publish & `LEMMA_RETUNE=1`:** Inside `pi-sessions/<tmp>/`, Pi always edits `candidate.cu` (so `kernel_tools.ts:27` and `check.py:129` stay unchanged); `verify.attach` publishes to `candidate.<arch>.cu` (when an active GPU arch exists and either `LEMMA_RETUNE=1` or portable `candidate.cu` is absent/incompatible) or `candidate.cu` on CPU. Under default `LEMMA_LLM=1`, a valid, compatible portable `candidate.cu` is **ALWAYS reused by default** (printing a concise stderr advisory if `block % warp_size != 0`). With `LEMMA_RETUNE=1` and no `candidate.<arch>.cu`, `verify.attach` skips installing portable `candidate.cu` as final and passes it to `agent_workspace.propose(..., baseline=portable_src)` (NOT `refused=`, so Pi is told to optimize a working baseline rather than told it failed). `lemma verify --save [--target ARCH]` writes `candidate.<arch>.cu` when `--target` is given (and warns if saving `candidate.cu` while a `candidate.<arch>.cu` sibling would shadow it on that host).

---

### 6.7 Layer 4: Hardware-Aware LLM Stochastic Compiler & Unified Telemetry

1. **Optional `device_info` in `llm._instructions(device_info: DeviceInfo | None = None)`:**
   - Zero-arg `lemma rules` (`cli.py:287`) continues working on CPU-only/CI hosts with hardware-agnostic 32/64-lane guidance; optional `lemma rules --target <arch>` prints arch-tailored rules.
   - When `device_info` is present (auto-detected from the active CUDA or HIP backend), tailors guidance to the exact hardware:
     - **Wavefront size `W = 64` (MI300X CDNA3):** Coalesced `float4` stride `c * 256 + lane * 4` (1024 B = 8 × 128 B L2 cache lines); `block` MUST be a multiple of 64 (never `block 32` or `block 112`); prefer `block` ∈ `{64, 128, 256}` (avoid `block 1024` with register arrays to prevent `hipErrorLaunchOutOfResources`).
     - **Arch-accurate LDS hierarchy:** MI300X CDNA3 = 64 KB/CU (2×32-lane half-wavefront bank phases; >32 KB limits to 1 workgroup/CU); RDNA2/3/4 = 128 KB/WGP (64 KB max/block, 2×64 KB blocks still fit per WGP); CDNA4 `gfx950` = 160 KB/CU (>80 KB limits to 1/CU); NVIDIA = 48 KB static shared memory.
     - **MI300X VGPR/SGPR & XCD notes:** Report CU count + XCD count dynamically (304 CUs / 8 XCDs in SPX, 38 CUs / 1 XCD in CPX); warn against excessive thread-private `float acc[N]` spilling to HBM via 32 KB vL1D; note RDNA3 dual-issue VALU when `arch_family == "rdna3"`.
     - **Strict syntax reminder:** Do NOT write `#include <hip/hip_runtime.h>`, `hipLaunchKernelGGL`, or AMD-only intrinsics.

2. **Built-In Timing + Hardware Resource Stats Directly in `check_source()` (Default & Workspace Modes):**
   - In `agent_workspace.py:check_source(spec, first, src, *, workspace=False, measure=True)`:
     - On CPU (`not use_gpu`): skip timing and `KernelStats` completely (preserving `test_compile.py` & `test_prover_overlay.py` behavior).
     - On GPU (`use_gpu` and `measure=True`, used by `check_kernel` in **both** default `LEMMA_PI_WORKSPACE=0` and workspace `LEMMA_PI_WORKSPACE=1` modes):
       1. Set **`run.immutable_inputs = True`** before the tracing cross-check call (so weights are uploaded once and reused across timed runs—preventing 500 MB PCIe re-upload noise and matching [flat-compilation.md](flat-compilation.md)).
       2. After the tracing cross-check passes, time **`run(inputs)`** over 9 warmed runs via `backend.time_callable` (safe for `// lemma: update OUTPUT INPUT` kernels because `GpuProgram.__call__` allocates fresh `own` per call without mutating host `inputs` or triggering `gpu.Consumed`).
       3. Append median latency (ms) and per-launch `KernelStats` (`vgprs`, `sgprs`, `agprs`, `shared_bytes`, `scratch_bytes` with explicit spill warning if `> 0`, `max_active_blocks`/CU) to the `PASS` message.
     - In `check()` (standalone `check.py` for external profilers): call `check_source(..., measure=False)` so `rocprofv3 --stats --kernel-trace -- python check.py`, `rocprof-compute profile -- python check.py`, and `ncu python check.py` profile **exactly 1 launch**.
   - Update `llm.py:259` (`AgentCapabilityWarning`) to detect vendor-appropriate profilers (`rocprofv3`/`rocprof-compute` on AMD, `ncu`/`nsys` on NVIDIA) and note that `check_kernel` already reports latency + register/LDS/spill telemetry even without an external profiler.
   - Replace `agent_workspace.py:58-62` (`import cupy`, `compute_capability`, `SMs`) with `gpu.device_info()`.

---

### 6.8 Layer 5: Verification, Testing, Packaging & Governance

1. **TCB Guardrail Tests ([test_llm_cuda_only.py](../tests/test_llm_cuda_only.py) & [check_tier1_pr.py](../scripts/check_tier1_pr.py)):**
   - Enforce that ONLY `lemma/gpu.py` and `lemma/hip.py` invoke NVRTC/HIPRTC or load GPU driver libraries.
   - Distinguish executable module loading from compile-only diagnostic probes: enforce that `hipModuleLoadData` / `hipModuleLaunchKernel` (and `RawModule`/`RawKernel`) ONLY ever execute binaries compiled from verbatim `src` (with `num_headers=0`, zero source rewriting) and `_AS_INDEX`, and never load binaries from `.lemma/`.
   - Remove `agent_workspace.py` from the `import cupy` allowlist (leaving only `gpu.py` and `__main__.py`).
   - Add `LEMMA_BACKEND`, `LEMMA_HSACO_CACHE`, and `LEMMA_RETUNE` to `PROTECTED_ENV_VARS` in [check_tier1_pr.py](../scripts/check_tier1_pr.py).
2. **Phase 0 CPU-Only Soundness Regression Suite (Runs on macOS/Linux Dev & CI Without AMD Hardware):**
   - [test_libclang.py](../tests/test_libclang.py): C++17 `if (init; cond)` rejection; `auto` rejection; legacy `cuda.py` `__*` & local-`RESERVED` rejection; gated `-x hip --offload-arch=gfx900` parity test when host `clang` includes AMDGPU target.
   - [test_float4.py](../tests/test_float4.py): mandatory static `offset % 4 == 0` proof (moving misaligned `"the chunks overlap"` to `REFUSED`, keeping aligned overlap in `WRONG`); remove `import cupy` from `_Packed` test.
   - Unit tests for HSACO ELF `.note` MessagePack parser (fixture ELF binaries, `"amdhsa.target"` parsing, `explicit_kernarg_size` with hidden args and 0-arg edge case), `LEMMA_DEVICE=hip|cuda|gpu` fail-closed rejection in `verify.py` (both cache miss and cache hit) & `control_compile.py`, zero-arg `gpu.available()`, and `check_source` CPU/GPU formatting.
3. **Phase 1 MI300X (`gfx942`) Hardware Validation Suite (Plus RDNA Coverage):**
   - Run the entire existing GPU test suite (`test_gpu.py`, `test_kernels.py`, `test_float4.py`, `test_kv_cache.py`, `test_carried_loop.py`, `test_shipped_candidate.py`, including `program.direct = None` fallback) on MI300X.
   - Dedicated MI300X / AMD TCB & performance tests:
     - `check_symbols()` live tests on MI300X: verify `modff(float, const float*)` overload hijack and real `hiprtc_runtime.h` macros are caught & rejected, while `transformer_encoder.cu` (`norm`), `image_resnet.cu` (`conv3`), and `test_kernels.py:199` (`fill`) pass.
     - Exhaustive `lemma_as_index` edge-case suite (`NaN`, `-NaN`, `±Inf`, `-0.0`, halves `0.5/1.5/2.5`, `2147483520.0f`, `bound == INT_MAX`, `bound > INT_MAX` rejected).
     - Mixed `(ptr, int, ptr, int)` & 0-arg kernarg `extra` launch test verified against HSACO `.args`.
     - Event-gated caching allocator multi-stream stress test, OOM recovery test, and clean `atexit` subprocess exit test (zero segfaults).
     - Microbenchmark of `-fhip-fp32-correctly-rounded-divide-sqrt` vs. `LEMMA_HIP_FAST_DIV=1` on `logits` and `attend_decode` on MI300X.
     - Automated AMDGPU ISA disassembly assertion (`s_waitcnt` + L0 invalidation + `s_barrier`) for `grid=1` global-write → `__syncthreads()` → global-read when testing on RDNA WGP hardware.
4. **Packaging ([pyproject.toml](../pyproject.toml)) & `lemma doctor` ([`__main__.py`](../lemma/__main__.py)):**
   - `_HipBackend` requires **zero extra PyPI packages** on Linux MI300X machines with ROCm 6.1+/7.x installed.
   - `lemma doctor` reports active GPU backend (`hip (ROCm X.Y, gfx942, AMD Instinct MI300X, 304 CUs / 8 XCDs, Wave64, hiprtc-builtins ok)` or `cuda (cupy ...)`), `libclang`, `bend`, `pi`, and available profilers (`rocprofv3`, `rocprof-compute`, `ncu`, `nsys`).

---

### 6.9 Phased Execution Roadmap (MI300X Bring-Up Plan)

- **Phase 0 — TCB Hardening & Backend Abstraction (Local Dev / macOS & Existing NVIDIA CI):**
  1. Harden `libclang_tree.py` (`IfStmt.hasInit`), ban `auto`, sync macro/typedef blocklist into `clang.py` + `cuda.RESERVED`, harden legacy `cuda.py`, tag `float4` loads in `clang.py:vector()` + enforce mandatory `offset % 4 == 0` in `kernels.py` (+ update `tests/test_float4.py:87`), add `Plan.shared_bytes`, enforce `bound <= INT_MAX` in `tensor.py`/`gpu.py`.
  2. Refactor `gpu.py` behind the CuPy-free `GpuBackend` protocol (`_CudaBackend`), keep zero-arg `gpu.available()`, fix `verify.py:293,445` & `control_compile.py:86` fail-closed GPU checks, update `test_float4.py:165`, and verify 100% pass rate on CPU + NVIDIA CI.
- **Phase 1 — Native `_HipBackend` (`lemma/hip.py`) & MI300X (`gfx942`) Bring-Up:**
  1. Implement `lemma/hip.py`: `dladdr`/`GetModuleFileNameW` same-dir ROCm loader, 1-line `hiprtc` probe with `hipInit`/`hipSetDevice` save-restore, zero-dep HSACO ELF `.note` MessagePack parser (`"amdhsa.target"`, VGPR/SGPR/AGPR/LDS/scratch, `.args`), HSACO-driven `extra` launch blocks + `launch_raw`, mandatory soundness flags + IEEE FP32 div/sqrt default, cached `check_symbols()` macro/overload probe, pure-Python-`__del__` event-gated caching pool, `hipHostMallocNonCoherent` pinned staging, L1 in-memory HSACO cache, and `lemma_as_index`.
  2. Run the full GPU suite + MI300X TCB/allocator/precision tests on MI300X; update `test_llm_cuda_only.py`, `check_tier1_pr.py`, and `lemma doctor`.
- **Phase 2 — Hardware-Aware Stochastic Compiler, Telemetry & Flat Multi-Target Cache:**
  1. Add `check_source(..., measure=True)` GPU median latency (`immutable_inputs=True`) + HSACO VGPR/SGPR/AGPR/LDS/scratch/occupancy reporting (for both default & workspace Pi modes), keeping `check.py` single-launch (`measure=False`) for `rocprofv3`/`rocprof-compute`/`ncu`.
  2. Parameterize `llm._instructions(device_info=None)` for MI300X Wave64 (`c * 256 + lane * 4`, 64 KB LDS/CU, SPX/CPX XCD awareness) and general AMD/NVIDIA targets; add `block % warp_size != 0` advisories.
  3. Add flat sibling `candidate.<arch>.cu` + `candidate.<arch>.session` + `PROOF.<arch>.bend` via unified `verify.find_candidate(d, arch)`, preserving default portable reuse + opt-in `LEMMA_RETUNE=1` (`baseline=`).
  4. Add spelling-location AST-parsed `__launch_bounds__(M[, B])` with `libclang_tree.py` parity and `launch.block <= M` enforcement, guided by real MI300X HSACO VGPR/spill measurements.
- **Phase 3 — Post-MVP MI300X Performance & Expressiveness Extensions:**
  1. `float4` aligned stores (with mandatory static `offset % 4 == 0` proof).
  2. Target-sound wavefront-reduction primitives (fixed sub-wave width or explicit `warp_size`-checked lowering, avoiding LDS + `s_barrier` overhead on MI300X reductions).
  3. Tier 1 bijective block-permutation proof lemmas (enabling 8-XCD L2-cache swizzling on MI300X SPX).
  4. Lower-precision storage/compute (`bf16`/`fp16`) and structured MFMA (`__builtin_amdgcn_mfma_*`) / WMMA / Tensor-Core lifting (unlocking MI300X's 163 TFLOPS FP32 MFMA and 1,307 TFLOPS BF16 MFMA).
  5. *(Optional for APUs like MI300A/Strix Halo)*: Cacheability-benchmarked zero-copy `_Packed` path guarded by `immutable_inputs` and explicit stream sync. *(Static HIP Graph capture remains excluded from `resident()` due to per-call immutable output allocation.)*
