# Ch16 Modern Kernel Update Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a hardware-tiered Ch16 lab that connects CUDA 13.2, CUTLASS 4.6.1/CuTe DSL, FlashAttention-4, and FP8/FP4 inference without weakening the Ch01–Ch15 teaching baseline.

**Architecture:** Ch16 is an optional advanced chapter under `code/ch16_modern/` and `docs/ch16-modern/`. Every example has a scalar or fp32 correctness oracle and an explicit architecture gate; `sm_75/sm_80`, `sm_90a`, and `sm_100a` paths remain separate executables so unsupported instructions never leak into the baseline build. CUTLASS/CuTe examples are opt-in comparison targets, while from-scratch CUDA remains the teaching implementation.

**Tech Stack:** CUDA 13.2, CUDA C++17, Make, CUTLASS 4.6.1, Python CuTe DSL, NVTX/CUPTI Range Profiling, vanilla HTML/Prism/Mermaid.

## Global Constraints

- Run every build, test, formatter, dependency install, code generator, git commit, and git push on `rlocal` from `/Users/zjw/Documents/LLM/ops`.
- Do not require CUTLASS/CuTe for `make -C code all`; advanced dependencies are opt-in Ch16 targets.
- Keep code identifiers and inline comments in English; tutorial prose remains Chinese.
- Every `.cu` file needs the five-field header, exact HTML anchor, `CUDA_CHECK`, launch check, CPU/tolerance oracle, and explicit hardware requirement.
- Never publish a GPU number without command, hardware/software metadata, correctness result, and a report named `benchmarks/reports/ch16/$GPU_SLUG-$REPORT_DATE.md`.
- Unsupported architecture paths must print a precise skip reason and exit successfully only when the skip was expected by the invoked target.
- Before GPU-only steps, export `GPU_REPO`, `HOPPER_HOST`, `BLACKWELL_HOST`, `GPU_HOST`, `CUTLASS_ROOT`, `GPU_SLUG`, and `REPORT_DATE`; fail fast with `${NAME:?export NAME before running this step}` for every variable used by that step.

---

### Task 1: Extend the Quality Contract to Ch16 and Architecture-Tier Labs

**Files:**
- Modify: `scripts/verify_tutorial.py`
- Modify: `scripts/tests/test_verify_tutorial.py`

**Interfaces:**
- Consumes: existing `check_documents`, `check_readmes`, `check_cuda`, and manifest schema.
- Produces: verifier support for a synthetic chapter 16 fixture and header validation for `sm_90a+` / `sm_100a+`.

- [ ] **Step 1: Write failing manifest and hardware-tier tests**

Add tests that build a temporary manifest/tree through Ch16, require chapters `1..16`, accept `硬件要求: CUDA 13.2+, sm_100a+, 1 GPU`, and reject an architecture-specific source whose header only says `sm_80+`. Do not modify the repository manifest in this task.

- [ ] **Step 2: Run the focused tests and confirm red**

Run:

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_verify_tutorial.ManifestTests scripts.tests.test_verify_tutorial.CudaContractTests -v'
```

Expected: the new Ch16/architecture-tier assertions fail while existing tests remain green.

- [ ] **Step 3: Add fixture-driven tier validation**

Teach the verifier to accept a manifest path/root supplied by tests and recognize exact architecture-specific suffixes without treating `sm_100` and `sm_100a` as interchangeable. Keep the checked-in manifest at Ch01–Ch15 until Task 2 can add the manifest entry and all required files atomically.

- [ ] **Step 4: Run focused and full verifier tests**

Run:

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_verify_tutorial -v'
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add scripts/verify_tutorial.py scripts/tests/test_verify_tutorial.py && git diff --cached --check && git commit -m "test: define chapter 16 architecture tiers"'
```

### Task 2: Create the Optional Ch16 Chapter Skeleton

**Files:**
- Modify: `scripts/tutorial_manifest.json`
- Create: `code/ch16_modern/Makefile`
- Create: `code/ch16_modern/README.md`
- Create: `docs/ch16-modern/index.html`
- Modify: `docs/index.html`
- Modify: `README.md`
- Modify: `docs/ch15-profiling/index.html`

**Interfaces:**
- Consumes: `docs/_template/chapter.html`, shared headers under `code/common/`.
- Produces: `make baseline`, `make hopper`, `make blackwell`, `make cutlass`, `make cute`, and `make exercises`.

- [ ] **Step 1: Add a failing repository-manifest test for Ch16**

Require the checked-in manifest to contain chapters `1..16`. Extend the document contract test so Ch16 must expose all ten sections, link back to Ch15, and index every Ch16 source.

- [ ] **Step 2: Run the document checks and confirm red**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_verify_tutorial.ManifestTests -v'
```

Expected: the checked-in-manifest assertion fails because Ch16 has not been added yet.

- [ ] **Step 3: Add the manifest entry, chapter files, and opt-in Make targets**

Append this entry while creating every referenced path in the same change:

```json
{
  "number": 16,
  "code_dir": "code/ch16_modern",
  "doc": "docs/ch16-modern/index.html",
  "performance_required": true
}
```

The default `all` target builds only portable baseline examples. `hopper`, `blackwell`, `cutlass`, and `cute` must check toolchain/dependency availability and print actionable commands when unavailable.

- [ ] **Step 4: Update navigation**

Add Ch16 as “现代 Kernel 更新” after Ch15. Keep Ch14 labeled teaching engine and Ch15 labeled profiling prerequisite.

- [ ] **Step 5: Verify and commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --checks docs,readmes && git add scripts/tutorial_manifest.json code/ch16_modern/Makefile code/ch16_modern/README.md docs/ch16-modern/index.html docs/index.html README.md docs/ch15-profiling/index.html && git diff --cached --check && git commit -m "docs: add chapter 16 modern kernel lab"'
```

### Task 3: Add CUDA 13.2 Tier-Probe Examples

**Files:**
- Create: `code/ch16_modern/architecture_tiers.h`
- Create: `code/ch16_modern/architecture_tiers_test.cpp`
- Create: `code/ch16_modern/architecture_probe.cu`
- Create: `code/ch16_modern/hopper_tma_probe.cu`
- Create: `code/ch16_modern/blackwell_tmem_probe.cu`
- Modify: `code/ch16_modern/Makefile`
- Modify: `code/ch16_modern/README.md`
- Modify: `docs/ch16-modern/index.html`

**Interfaces:**
- Produces: `ArchitectureTier { baseline, hopper, blackwell }` and one executable per instruction tier.

- [ ] **Step 1: Write CPU-testable tier classification**

Put the pure mapping in `architecture_tiers.h`. Make `architecture_tiers_test.cpp` classify representative compute capabilities and reject use of `sm_90a`/`sm_100a` features from generic targets; `architecture_probe.cu` reuses the same mapping for runtime device properties.

- [ ] **Step 2: Run the portable self-test**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 code/ch16_modern/architecture_tiers_test.cpp -o /tmp/ch16_architecture_tiers && /tmp/ch16_architecture_tiers'
```

Expected: all tier classifications pass on the host path.

- [ ] **Step 3: Add minimal Hopper and Blackwell probes**

`hopper_tma_probe.cu` performs a guarded tensor-map copy and checks against a CPU copy. `blackwell_tmem_probe.cu` performs a guarded TCGEN05/TMEM accumulator round trip and checks against a scalar CPU result. Neither executable is part of the portable target.

- [ ] **Step 4: Validate build recipes on the matching hosts**

```bash
: "${GPU_REPO:?export GPU_REPO before running this step}"
: "${HOPPER_HOST:?export HOPPER_HOST before running this step}"
: "${BLACKWELL_HOST:?export BLACKWELL_HOST before running this step}"
ssh "$HOPPER_HOST" "cd '$GPU_REPO' && make -C code/ch16_modern hopper ARCH=sm_90a && code/ch16_modern/hopper_tma_probe"
ssh "$BLACKWELL_HOST" "cd '$GPU_REPO' && make -C code/ch16_modern blackwell ARCH=sm_100a && code/ch16_modern/blackwell_tmem_probe"
```

Expected: CPU/GPU checks pass; unsupported hosts emit the documented skip.

- [ ] **Step 5: Commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/ch16_modern docs/ch16-modern/index.html && git diff --cached --check && git commit -m "feat: add CUDA 13.2 architecture probes"'
```

### Task 4: Add CUTLASS 4.6.1 C++ and Python CuTe DSL Side-by-Side

**Files:**
- Create: `code/ch16_modern/cutlass_gemm.cu`
- Create: `code/ch16_modern/cute_gemm.py`
- Create: `code/ch16_modern/compare_gemm.py`
- Create: `scripts/tests/test_ch16_records.py`
- Modify: `code/ch16_modern/Makefile`
- Modify: `docs/ch16-modern/index.html`

**Interfaces:**
- Consumes: row-major inputs saved by `compare_gemm.py`.
- Produces: identical result records containing implementation, shape, dtype, max error, and elapsed time.

- [ ] **Step 1: Write a failing comparison-schema test**

Add a standard-library unittest that rejects records missing `implementation`, `shape`, `dtype`, `max_abs`, `max_rel`, or `elapsed_ms`.

- [ ] **Step 2: Run the schema test and confirm red**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_ch16_records -v'
```

Expected: the comparison record parser/schema is missing.

- [ ] **Step 3: Implement both GEMM paths and the comparison schema**

Use CUTLASS 4.6.1 C++ APIs and a fixed boundary shape. Check output against the shared CPU reference before writing a timing record.

Use the documented CuTe DSL API for the same layout, dtype, and shape. Do not describe this as a rewrite of the C++ path.

- [ ] **Step 4: Run the schema test and supported-host comparison**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_ch16_records -v'
: "${GPU_REPO:?export GPU_REPO before running this step}"
: "${GPU_HOST:?export GPU_HOST before running this step}"
: "${CUTLASS_ROOT:?export CUTLASS_ROOT before running this step}"
ssh "$GPU_HOST" "cd '$GPU_REPO' && make -C code/ch16_modern cutlass CUTLASS_ROOT='$CUTLASS_ROOT' && make -C code/ch16_modern cute && python3 code/ch16_modern/compare_gemm.py --M=37 --N=53 --K=29"
```

Expected: both implementations pass the same correctness threshold; timing is printed only after correctness.

- [ ] **Step 5: Commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/ch16_modern scripts/tests/test_ch16_records.py docs/ch16-modern/index.html && git diff --cached --check && git commit -m "feat: compare CUTLASS C++ and CuTe DSL"'
```

### Task 5: Add FP8, NVFP4, and MXFP4 Correctness Labs

**Files:**
- Create: `code/ch16_modern/quant_formats.cu`
- Create: `code/ch16_modern/block_scaled_gemm.cu`
- Create: `code/ch16_modern/quant_formats_test.cpp`
- Create: `code/ch16_modern/exercises/01_scale_layout_starter.cu`
- Create: `code/ch16_modern/exercises/01_scale_layout_solution.cu`
- Modify: `code/common/cpu_ref.h`
- Modify: `code/ch16_modern/Makefile`
- Modify: `docs/ch16-modern/index.html`

**Interfaces:**
- Produces: explicit `QuantFormat`, block size, scale dtype/layout, encoded bytes, and dequantized CPU oracle.

- [ ] **Step 1: Write failing CPU reference tests**

Cover saturation, signed zero, NaN policy, partial final scale block, and the fact that NVFP4 and MXFP4 use different scale semantics.

- [ ] **Step 2: Run the CPU test and confirm red**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 code/ch16_modern/quant_formats_test.cpp -o /tmp/ch16_quant_formats && /tmp/ch16_quant_formats'
```

Expected: missing reference symbols or failing format edge cases.

- [ ] **Step 3: Implement host encode/decode references**

Keep reference math architecture-independent and deterministic. Report max error per format rather than claiming equal tolerances.

- [ ] **Step 4: Implement guarded GPU paths and run validation**

Use FP8 on its supported tier and block-scaled FP4 only on Blackwell. Invalid dimensions must fail before allocation or launch.

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 code/ch16_modern/quant_formats_test.cpp -o /tmp/ch16_quant_formats && /tmp/ch16_quant_formats'
: "${GPU_REPO:?export GPU_REPO before running this step}"
: "${HOPPER_HOST:?export HOPPER_HOST before running this step}"
: "${BLACKWELL_HOST:?export BLACKWELL_HOST before running this step}"
ssh "$HOPPER_HOST" "cd '$GPU_REPO' && make -C code/ch16_modern quant_formats ARCH=sm_90a && code/ch16_modern/quant_formats"
ssh "$BLACKWELL_HOST" "cd '$GPU_REPO' && make -C code/ch16_modern block_scaled_gemm ARCH=sm_100a && code/ch16_modern/block_scaled_gemm"
```

Expected: all declared format/tolerance checks pass, including a partial final block.

- [ ] **Step 5: Commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/common/cpu_ref.h code/ch16_modern docs/ch16-modern/index.html && git diff --cached --check && git commit -m "feat: add block-scaled inference format labs"'
```

### Task 6: Build a Small FlashAttention-4 Mechanism Lab

**Files:**
- Create: `code/ch16_modern/fa4_pipeline.cu`
- Create: `code/ch16_modern/fa4_cpu_ref.h`
- Create: `code/ch16_modern/fa4_cpu_ref_test.cpp`
- Create: `code/ch16_modern/exercises/02_conditional_rescale_starter.cu`
- Create: `code/ch16_modern/exercises/02_conditional_rescale_solution.cu`
- Modify: `code/ch16_modern/Makefile`
- Modify: `docs/ch16-modern/index.html`
- Modify: `reference/papers.md`

**Interfaces:**
- Consumes: single-head Q/K/V with causal mask.
- Produces: final output plus online-softmax state checks for fully asynchronous MMA, conditional rescaling, and TMEM-backed accumulation.

- [ ] **Step 1: Write the scalar oracle and failing boundary tests**

Cover `T=33`, `D=64`, a final partial tile, large-magnitude scores, and causal rows with one valid key.

- [ ] **Step 2: Run the scalar-oracle test and confirm red**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 code/ch16_modern/fa4_cpu_ref_test.cpp -o /tmp/ch16_fa4_ref && /tmp/ch16_fa4_ref'
```

Expected: the conditional-rescale reference is missing or fails at least one boundary case.

- [ ] **Step 3: Implement conditional-rescale baseline**

First implement the algorithm without Blackwell-specific instructions and verify every output/state against `fa4_cpu_ref.h`.

- [ ] **Step 4: Add the `sm_100a` pipeline and validate**

Introduce TCGEN05/TMEM and producer/consumer scheduling one mechanism at a time. Keep a runtime flag that runs the baseline and optimized path on identical inputs.

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 code/ch16_modern/fa4_cpu_ref_test.cpp -o /tmp/ch16_fa4_ref && /tmp/ch16_fa4_ref'
: "${GPU_REPO:?export GPU_REPO before running this step}"
: "${BLACKWELL_HOST:?export BLACKWELL_HOST before running this step}"
ssh "$BLACKWELL_HOST" "cd '$GPU_REPO' && make -C code/ch16_modern fa4 ARCH=sm_100a && code/ch16_modern/fa4_pipeline --T=33 --D=64 --seed=1234"
```

Expected: CPU/baseline/optimized outputs pass declared tolerances. Performance remains unreported until a complete Ch16 report is created.

- [ ] **Step 5: Commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/ch16_modern docs/ch16-modern/index.html reference/papers.md && git diff --cached --check && git commit -m "feat: teach FlashAttention-4 pipeline mechanisms"'
```

### Task 7: Add Range Profiling and Hardware-Matrix Reports

**Files:**
- Create: `scripts/validate_ch16.sh`
- Create: `scripts/tests/test_ch16_report.py`
- Create: `benchmarks/reports/ch16/README.md`
- Modify: `scripts/bench.sh`
- Modify: `docs/ch16-modern/index.html`
- Modify: `reference/quality-audit-2026-07.md`

**Interfaces:**
- Produces: one report per GPU/date with command, environment, correctness, NVTX ranges, and measured results.

- [ ] **Step 1: Write a failing report-schema test**

Require `commit`, `gpu`, `driver`, `cuda`, `arch`, `command`, `shape`, `dtype`, `correctness`, `warmup`, `repeats`, and `raw output` headings.

- [ ] **Step 2: Run the report test and confirm red**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_ch16_report -v'
```

Expected: the report validator/template is missing or incomplete.

- [ ] **Step 3: Implement `validate_ch16.sh` and report validation**

The script runs only targets supported by the detected GPU, records explicit skips for other tiers, and exits nonzero on correctness failure.

- [ ] **Step 4: Add NVTX/Range Profiling boundaries and run the matrix**

Mark setup, warmup, baseline, optimized, and validation separately. Only baseline/optimized ranges may contribute timing.

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_ch16_report -v'
: "${GPU_REPO:?export GPU_REPO before running this step}"
: "${GPU_HOST:?export GPU_HOST before running this step}"
: "${GPU_SLUG:?export GPU_SLUG before running this step}"
: "${REPORT_DATE:?export REPORT_DATE before running this step}"
ssh "$GPU_HOST" "cd '$GPU_REPO' && scripts/validate_ch16.sh --report 'benchmarks/reports/ch16/$GPU_SLUG-$REPORT_DATE.md'"
```

Expected: supported tiers pass, unsupported tiers are explicit, and the report contains no inferred numbers.

- [ ] **Step 5: Run repository-wide verification and commit**

```bash
ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && make verify && clang++ -O2 -std=c++17 -DCPU_ONLY code/common/cpu_ref_demo.cpp -o /tmp/cuda_tutorial_ref && /tmp/cuda_tutorial_ref && git add scripts/validate_ch16.sh scripts/tests/test_ch16_report.py scripts/bench.sh benchmarks/reports/ch16/README.md docs/ch16-modern/index.html reference/quality-audit-2026-07.md && git diff --cached --check && git commit -m "test: add chapter 16 hardware validation matrix"'
```
