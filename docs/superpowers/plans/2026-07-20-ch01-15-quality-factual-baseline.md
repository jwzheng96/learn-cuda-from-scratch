# Ch01–15 Quality and Factual Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring Chapters 1–15 to one enforceable quality baseline before adding modern kernels and Chapters 16–22: consistent chapter structure, complete file indexes, explicit CUDA example contracts, current 2026-07 NVIDIA references, and no unsupported performance claims.

**Architecture:** Add a dependency-free repository verifier driven by a chapter manifest, then make the template, existing HTML, CUDA sources, READMEs, and factual snapshots satisfy that contract. The verifier is intentionally static and runs without a GPU; real CUDA compilation, Compute Sanitizer, Nsight, and numeric performance validation remain separate hardware-tier gates.

**Tech Stack:** Python 3 standard library (`argparse`, `html.parser`, `json`, `pathlib`, `re`, `unittest`), vanilla HTML, CUDA C++17, GNU Make.

## Global Constraints

- Every project command in this plan runs on `rlocal`:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && <command>'
  ```

- Do not run Python tests, Make, Clang, NVCC, formatters, linters, code generators, or Git mutations on the sshfs client.
- Use local `apply_patch` only for file edits. Run every test and Git mutation through `ssh rlocal`.
- Preserve the dirty worktree. Before each task, inspect the exact target paths with `git diff -- <paths>`. Stage only the named files, review `git diff --cached`, and never use `git add -A`.
- Do not fabricate GPU results. A hardware-dependent result is either traceable to a committed result artifact or displayed as `TODO(on GPU)` under an `⚠️ 需 GPU 验证` banner.
- Keep tutorial prose in Chinese. Keep code identifiers and inline code comments in English.
- Do not turn Ch14 into the modern engine in this phase. Ch14 remains the transparent fp32, batch-1 GPT-2 learning milestone; Ch16 will replace it as the modern engine baseline.
- Use NVIDIA primary documentation for CUDA, architecture, CUTLASS, NCCL, and hardware facts. Use project documentation or papers for vLLM and FlashAttention facts.
- Use the factual snapshot date `2026-07-20` throughout this phase.

## Contract Introduced by This Phase

### Chapter manifest

Create `scripts/tutorial_manifest.json` with this stable top-level shape:

```json
{
  "snapshot_date": "2026-07-20",
  "chapters": [
    {
      "number": 1,
      "code_dir": "code/ch01_intro",
      "doc": "docs/ch01-intro/index.html",
      "performance_required": false
    }
  ]
}
```

Populate all 15 current chapters. Set `performance_required` to `true` for Ch05, Ch06, Ch09, Ch12, Ch14, and Ch15.

### Standard HTML sections

Each chapter identifies its standard sections on `<h2>` with `data-section`:

```html
<h2 id="goals" data-section="goals">学习目标</h2>
<h2 id="prerequisites" data-section="prerequisites">前置知识</h2>
<h2 id="concepts" data-section="concepts">核心概念</h2>
<h2 id="code" data-section="code">关键代码</h2>
<h2 id="output" data-section="output">运行结果</h2>
<h2 id="performance" data-section="performance">性能数据</h2>
<h2 id="checklist" data-section="checklist">自检清单</h2>
<h2 id="exercises" data-section="exercises">练习题</h2>
<h2 id="pitfalls" data-section="pitfalls">常见坑</h2>
<h2 id="next" data-section="next">下一章导览</h2>
```

The required order is:

```text
goals -> prerequisites -> concepts -> code -> output
      -> [performance for core chapters]
      -> checklist -> exercises -> pitfalls -> next
```

Other numbered `<h2>` and all `<h3>` subsections may remain, but they must be nested conceptually below the nearest standard section. Do not duplicate the same `data-section`.

### CUDA source header

Every `.cu` file, including starter and solution files, starts with:

```cpp
/*
 * 学习目标: 理解 grid-stride loop 并验证边界处理
 * 参数: --N=1003 --block=256
 * 预期输出: CPU/GPU allclose PASS，进程退出码为 0
 * 对应 HTML 锚点: docs/chNN-name/index.html#anchor
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
```

Use a stricter hardware value when required:

- `gemm_wmma.cu`: `CUDA 12.4+, sm_70+, 1 GPU`
- Hopper-only snippets or binaries: `CUDA 12.4+, sm_90a+, 1 GPU`
- Blackwell-only snippets or binaries: `CUDA 13.0+, sm_100a+, 1 GPU`
- Ch15 P2P examples: `CUDA 12.4+, sm_75+, 2 GPUs; P2P access required`

### Factual and performance evidence

Time-sensitive blocks use:

```html
<aside class="fact-snapshot"
       data-verified="2026-07-20"
       data-source="https://docs.nvidia.com/cuda/cuda-programming-guide/">
  技术快照：本段版本与能力已于 2026-07-20 核验。
</aside>
```

Numeric performance claims with words such as `提速`, `加速`, `吞吐`, `延迟`, `性能`, `峰值`, or `peak` and a value containing `%`, `×`, or `倍` must be inside an element with one of:

```html
data-evidence="official"
data-evidence="measured"
data-evidence="exercise"
```

`official` must include a direct source link. `measured` must name the result artifact and command. `exercise` must clearly tell the reader to measure on their own hardware and must not present the number as a promise.

---

## Task 1: Add the Manifest and Failing Verifier Tests

**Files:**

- Create: `scripts/tutorial_manifest.json`
- Create: `scripts/tests/__init__.py`
- Create: `scripts/tests/test_verify_tutorial.py`
- Implementation target: `scripts/verify_tutorial.py`

- [ ] Inspect pre-existing changes without modifying them.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git status --short && git diff -- scripts Makefile'
  ```

  Expected: the known dirty worktree is shown; no file is staged by this command.

- [ ] Add all 15 chapter mappings to `scripts/tutorial_manifest.json`.

  Exact code/doc pairs:

  ```text
  01 code/ch01_intro       docs/ch01-intro/index.html
  02 code/ch02_hello       docs/ch02-hello/index.html
  03 code/ch03_threads     docs/ch03-threads/index.html
  04 code/ch04_arch        docs/ch04-arch/index.html
  05 code/ch05_memory      docs/ch05-memory/index.html
  06 code/ch06_tile        docs/ch06-tile/index.html
  07 code/ch07_reduce      docs/ch07-reduce/index.html
  08 code/ch08_async       docs/ch08-async/index.html
  09 code/ch09_gemm        docs/ch09-gemm/index.html
  10 code/ch10_softmax     docs/ch10-softmax/index.html
  11 code/ch11_attention   docs/ch11-attention/index.html
  12 code/ch12_flashattn   docs/ch12-flashattn/index.html
  13 code/ch13_llm_parts   docs/ch13-llm-parts/index.html
  14 code/ch14_mini_llm    docs/ch14-mini-llm/index.html
  15 code/ch15_profiling   docs/ch15-profiling/index.html
  ```

- [ ] Write tests for manifest loading and ordered section validation.

  Required test names:

  ```text
  ManifestTests.test_manifest_has_unique_contiguous_chapters
  ManifestTests.test_manifest_paths_exist
  DocumentContractTests.test_accepts_sections_in_contract_order
  DocumentContractTests.test_rejects_missing_required_section
  DocumentContractTests.test_rejects_duplicate_section
  DocumentContractTests.test_requires_performance_only_for_core_chapter
  DocumentContractTests.test_rejects_broken_local_link_and_fragment
  ```

  Use `tempfile.TemporaryDirectory()` fixtures created by the tests; do not add a fixture dependency.

- [ ] Write tests for README, CUDA, and fact checks.

  Required test names:

  ```text
  ReadmeContractTests.test_reports_every_unindexed_cuda_file
  CudaContractTests.test_rejects_missing_header_field
  CudaContractTests.test_rejects_raw_cuda_runtime_call
  CudaContractTests.test_rejects_launch_without_kernel_check
  CudaContractTests.test_accepts_cuda_check_and_kernel_check
  FactContractTests.test_rejects_banned_stale_version_phrase
  FactContractTests.test_rejects_unsupported_numeric_performance_claim
  FactContractTests.test_accepts_sourced_or_measured_claim
  ```

- [ ] Run the new suite and confirm it fails because the implementation module is absent.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_verify_tutorial -v'
  ```

  Expected: `ImportError` or `ModuleNotFoundError` for `scripts.verify_tutorial`; this is the red TDD state.

## Task 2: Implement the Dependency-Free Tutorial Verifier

**Files:**

- Create: `scripts/verify_tutorial.py`
- Modify: `scripts/tests/test_verify_tutorial.py`

- [ ] Implement a deterministic diagnostics interface.

  The module exposes an immutable `Diagnostic(path, line, code, message)` dataclass and these typed call points:

  ```text
  load_manifest(root: Path, manifest_path: Path | None = None) -> dict
  check_documents(root: Path, manifest: dict) -> list[Diagnostic]
  check_readmes(root: Path, manifest: dict) -> list[Diagnostic]
  check_cuda(root: Path, manifest: dict) -> list[Diagnostic]
  check_facts(root: Path, manifest: dict) -> list[Diagnostic]
  run_checks(root: Path, selected: set[str]) -> list[Diagnostic]
  main(argv: Sequence[str] | None = None) -> int
  ```

  Print diagnostics sorted by `(path, line, code)`:

  ```text
  ERROR docs/ch03-threads/index.html:123 DOC_SECTION_ORDER expected code after concepts
  ERROR docs/ch14-mini-llm/index.html:499 DOC_LINK_TARGET missing local target
  FAIL 17 error(s)
  ```

  On success print:

  ```text
  PASS tutorial contract (15 chapters)
  ```

- [ ] Implement `HTMLParser`-based document checking.

  It must:

  - collect `data-section` from `<h2>`;
  - require the exact Chinese heading text defined in “Standard HTML sections”;
  - enforce uniqueness and the manifest-specific order;
  - collect element IDs;
  - resolve relative `href` paths from the current document;
  - validate local files and local fragments;
  - ignore `http:`, `https:`, `mailto:`, and `javascript:` targets;
  - reject navigation placeholders containing `CH_`.

- [ ] Implement README index checking.

  Recursively enumerate `*.cu` under each chapter, including `exercises/` and `bench/`. Require every basename to appear as backticked text in the chapter README. Report all missing files in one invocation.

- [ ] Implement conservative CUDA checks.

  Required header fields in the first block comment:

  ```python
  HEADER_FIELDS = ("学习目标:", "参数:", "预期输出:", "对应 HTML 锚点:", "硬件要求:")
  ```

  Detect runtime calls with:

  ```python
  CUDA_CALL = re.compile(r"\bcuda[A-Z]\w*\s*\(")
  ```

  Strip block comments, line comments, string literals, and character literals before applying lexical checks. A line containing a runtime call passes only when the call is inside `CUDA_CHECK(call)`. Detect `<<<` launches and require `KERNEL_CHECK()` before the next non-comment statement. Normalize multiline runtime calls in source files when fixing violations.

  Parse `对应 HTML 锚点` as a repository-relative file plus fragment and verify that both exist. Parse `硬件要求` and require a CUDA version, an `sm_` minimum, and a GPU count.

- [ ] Implement stale-fact and evidence checks.

  Initially ban these phrases in `README.md` and the 15 manifest-listed chapter HTML files. Do not scan design plans or the append-only historical reference notes.

  ```python
  BANNED_FACT_PATTERNS = {
      "FACT_CUDA_13_1": r"Programming Guide v13\.1",
      "FACT_LEGACY_CUDA_GUIDE": r"cuda-c-programming-guide",
      "FACT_CUTLASS_3_5": r"CUTLASS 3\.5",
      "FACT_VLLM_V0": r"vLLM\s+v?0\.\d+",
      "FACT_FA4_PREVIEW": r"(FA|FlashAttention)\s*v?4.{0,24}(预告|预期)",
  }
  ```

  Parse numeric performance claims from HTML text nodes. Only flag a claim when both a performance keyword and `%`, `×`, or `倍` occur in the same text node and no ancestor carries an allowed `data-evidence`.

- [ ] Add CLI tests for exit codes and stable output.

  Required CLI:

  ```text
  python3 scripts/verify_tutorial.py --root .
  python3 scripts/verify_tutorial.py --root . --checks docs,readmes
  python3 scripts/verify_tutorial.py --root . --checks cuda
  python3 scripts/verify_tutorial.py --root . --checks facts
  ```

- [ ] Run the unit tests.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_verify_tutorial -v'
  ```

  Expected: all verifier unit tests pass.

- [ ] Run the verifier against the real repository to establish the remediation list.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . > /tmp/tutorial-baseline.txt; status=$?; cat /tmp/tutorial-baseline.txt; exit $status'
  ```

  Expected: nonzero exit with deterministic failures for existing chapters; no Python traceback.

- [ ] Commit the manifest, tests, and verifier implementation only after the suite is green.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add scripts/tutorial_manifest.json scripts/tests/__init__.py scripts/tests/test_verify_tutorial.py scripts/verify_tutorial.py && git diff --cached --check && git diff --cached --stat && git commit -m "feat: add tutorial quality verifier"'
  ```

## Task 3: Make the Contract the Default Authoring Path

**Files:**

- Modify: `docs/_template/chapter.html`
- Modify: `Makefile`
- Modify: `code/Makefile`
- Modify: `README.md`
- Test: `scripts/tests/test_verify_tutorial.py`

- [ ] Add a template regression test.

  The test reads `docs/_template/chapter.html` and asserts every required `data-section` marker appears exactly once and in order. It also asserts that the template has a GPU verification banner placeholder:

  ```html
  <!-- CH_GPU_BANNER -->
  ```

- [ ] Replace the single `<!-- CH_BODY -->` template placeholder with the ten-section skeleton.

  Keep the existing title and prev/next placeholders. The `performance` section remains in the template with a comment saying non-core chapters may remove it.

- [ ] Add the root verifier target.

  Exact Makefile behavior:

```make
.PHONY: verify verify-static

verify verify-static:
	python3 scripts/verify_tutorial.py --root .
	python3 -m unittest scripts.tests.test_verify_tutorial -v
```

  Do not add the Python target to `make all`, because `all` is the CUDA build target. Add a forwarding `verify` target in `code/Makefile`:

```make
verify:
	$(MAKE) -C .. verify
```

- [ ] Correct README promises before adding exercises.

  Change “每章 2–5 个示例 + 3–5 道练习题” to a truthful statement:

  ```text
  每章包含已索引的 CUDA 示例；完成章节至少提供 1 组
  `_starter.cu` / `_solution.cu` 实作练习，后续专家章节逐步扩展到 3–5 题。
  ```

  Reclassify Ch15 from “附录” to the required profiling bridge, while keeping the total at 15 in this phase.

- [ ] Run the focused unit tests.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 -m unittest scripts.tests.test_verify_tutorial -v'
  ```

  Expected: unit tests pass; full repository verification still fails on unnormalized chapters.

- [ ] Commit template and build integration.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/_template/chapter.html Makefile code/Makefile README.md scripts/tests/test_verify_tutorial.py && git diff --cached --check && git diff --cached --stat && git commit -m "docs: make quality contract the authoring default"'
  ```

## Task 4: Normalize Ch01–04 Documents

**Files:**

- Modify: `docs/ch01-intro/index.html`
- Modify: `docs/ch02-hello/index.html`
- Modify: `docs/ch03-threads/index.html`
- Modify: `docs/ch04-arch/index.html`

- [ ] Run the document checker and save only Ch01–04 diagnostics.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks docs 2>&1 | sed -n "/docs\\/ch0[1-4]-/p"'
  ```

- [ ] Add the standard section markers without discarding existing teaching content.

  Placement rules:

  - `goals` and `prerequisites`: immediately after the chapter title and warning banners.
  - `concepts`: before the first conceptual numbered subsection.
  - `code`: before the first source-linked implementation walkthrough.
  - `output`: before the first expected-output or measurement walkthrough.
  - `checklist`: reuse and rename the existing self-check heading.
  - `exercises`: reuse and rename the existing exercise heading.
  - `pitfalls`: reuse the existing common-pitfalls heading.
  - `next`: immediately before `.chapter-nav`.

  Ch01–04 are not core performance chapters, so do not add `performance`.

- [ ] Repair all Ch01–04 local links and fragments reported by the checker.

- [ ] Verify Ch01–04 document diagnostics are empty.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks docs 2>&1 | sed -n "/docs\\/ch0[1-4]-/p"'
  ```

  Expected: no output.

- [ ] Commit the first document group.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/ch01-intro/index.html docs/ch02-hello/index.html docs/ch03-threads/index.html docs/ch04-arch/index.html && git diff --cached --check && git diff --cached --stat && git commit -m "docs: normalize chapters 1 through 4"'
  ```

## Task 5: Normalize Ch05–08 Documents

**Files:**

- Modify: `docs/ch05-memory/index.html`
- Modify: `docs/ch06-tile/index.html`
- Modify: `docs/ch07-reduce/index.html`
- Modify: `docs/ch08-async/index.html`

- [ ] Add ordered standard section markers using the placement rules from Task 4.

- [ ] Add `performance` to Ch05 and Ch06.

  Put it before the checklist. Separate measured data from general optimization discussion. Until a traceable artifact exists, retain measurements as `TODO(on GPU)` rather than a representative number.

- [ ] Keep Ch07 and Ch08 without `performance`; their profiling material belongs under `output` in this baseline.

- [ ] Repair all Ch05–08 local links and fragments.

- [ ] Verify no Ch05–08 document diagnostics remain.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks docs 2>&1 | sed -n "/docs\\/ch0[5-8]-/p"'
  ```

  Expected: no output.

- [ ] Commit the second document group.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/ch05-memory/index.html docs/ch06-tile/index.html docs/ch07-reduce/index.html docs/ch08-async/index.html && git diff --cached --check && git diff --cached --stat && git commit -m "docs: normalize chapters 5 through 8"'
  ```

## Task 6: Normalize Ch09–12 Documents

**Files:**

- Modify: `docs/ch09-gemm/index.html`
- Modify: `docs/ch10-softmax/index.html`
- Modify: `docs/ch11-attention/index.html`
- Modify: `docs/ch12-flashattn/index.html`

- [ ] Add ordered standard section markers using the placement rules from Task 4.

- [ ] Add `performance` to Ch09 and Ch12 only.

  Ch09 compares handwritten GEMM with cuBLAS/CUTLASS baselines. Ch12 compares memory traffic and attention kernels. Ch10 and Ch11 keep unmeasured output under `output`.

- [ ] Keep hardware-specific discussions visibly tiered.

  Use banners with exact minimum paths:

  ```text
  WMMA: sm_70+
  TMA/WGMMA: sm_90a+
  TMEM/TCGEN05/cluster launch control: sm_100a+
  ```

- [ ] Repair all Ch09–12 local links and fragments.

- [ ] Verify no Ch09–12 document diagnostics remain.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks docs 2>&1 | sed -n "/docs\\/ch\\(09\\|10\\|11\\|12\\)-/p"'
  ```

  Expected: no output.

- [ ] Commit the third document group.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/ch09-gemm/index.html docs/ch10-softmax/index.html docs/ch11-attention/index.html docs/ch12-flashattn/index.html && git diff --cached --check && git diff --cached --stat && git commit -m "docs: normalize chapters 9 through 12"'
  ```

## Task 7: Normalize Ch13–15 and Promote Profiling into the Mainline

**Files:**

- Modify: `docs/ch13-llm-parts/index.html`
- Modify: `docs/ch14-mini-llm/index.html`
- Modify: `docs/ch15-profiling/index.html`
- Modify: `docs/index.html`
- Modify: `docs/_template/chapter.html`
- Modify: `README.md`

- [ ] Add `goals` and `prerequisites` to Ch13 and Ch14, which currently begin directly with content.

- [ ] Add all ordered standard section markers to Ch13–15.

  Ch14 and Ch15 require `performance`. Ch14 must state that the implementation is intentionally fp32, batch=1, without KV cache, and is not the final production engine.

- [ ] Change navigation taxonomy.

  Replace “附录” / “实战附录” for Ch15 with:

  ```text
  D · 推理引擎基础
  Ch14 教学 GPT-2
  Ch15 GPU Profiling 实战
  ```

  Apply the same taxonomy in the template sidebar, landing page, and root README. Do not add Ch16 links until the Ch16 phase creates real files.

- [ ] Set Ch15 `next` to a non-fictional transition.

  Exact text:

  ```html
  <h2 id="next" data-section="next">下一章导览</h2>
  <p>下一阶段将新增 Ch16 现代 Llama 类推理引擎；在该章节文件落地前，
     本章是当前课程的终点。</p>
  ```

  The chapter navigation must link back to Ch14 and to the course index, not to a missing Ch16 path.

- [ ] Verify every document passes.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks docs'
  ```

  Expected: `PASS tutorial contract (15 chapters)`.

- [ ] Commit document normalization and navigation.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/ch13-llm-parts/index.html docs/ch14-mini-llm/index.html docs/ch15-profiling/index.html docs/index.html docs/_template/chapter.html README.md && git diff --cached --check && git diff --cached --stat && git commit -m "docs: make profiling a required curriculum stage"'
  ```

## Task 8: Normalize CUDA Contracts in Ch01–06

**Files:**

- Modify: `code/common/cuda_utils.h`
- Modify: every `*.cu` under `code/ch01_intro` through `code/ch06_tile`
- Modify: `code/common/cpu_ref.h`
- Modify: `code/common/check.h`

- [ ] Add CUDA checker tests for multiline calls and destructor-safe cleanup.

  The verifier must accept a same-line `CUDA_CHECK(cudaEventCreate(&start_));` and reject an unwrapped `cudaEventDestroy(start_);`.

- [ ] Make shared utility calls explicit.

  Use `CUDA_CHECK` in `GpuTimer` construction and normal operations. For destructors, add a no-throw helper that reports cleanup failure and terminates deterministically:

  ```cpp
  inline void cuda_check_noexcept(cudaError_t status,
                                  const char* call,
                                  const char* file,
                                  int line) noexcept {
      if (status != cudaSuccess) {
          std::fprintf(stderr, "CUDA cleanup error at %s:%d: %s: %s\n",
                       file, line, call, cudaGetErrorString(status));
          std::terminate();
      }
  }

  #define CUDA_CHECK_NOEXCEPT(call) \
      cuda_check_noexcept((call), #call, __FILE__, __LINE__)
  ```

  Use `CUDA_CHECK_NOEXCEPT` only in destructors and move-assignment cleanup. Normal code continues to use `CUDA_CHECK`.

- [ ] Add the five-field header to every Ch01–06 `.cu` file.

  Use the most specific existing HTML anchor. Do not point all files to the chapter root.

- [ ] Normalize runtime API calls to one lexical line inside `CUDA_CHECK(call)`.

  For `error_handling.cu`, add the exact CLI mode `--trigger=invalid-launch`. The normal mode runs a valid launch and exits 0; the invalid mode launches an illegal configuration and exits through the immediately following `KERNEL_CHECK()`. Do not leave a raw runtime call as an exception.

- [ ] Put `KERNEL_CHECK()` immediately after every kernel launch.

- [ ] Confirm non-trivial kernels call `report(allclose(gpu, cpu, count))` or an equivalent existing check.

  Add missing CPU reference helpers only when the algorithm is not already in `cpu_ref.h`. Test at least one boundary shape not divisible by the block or tile size.

- [ ] Run focused static verification.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks cuda 2>&1 | sed -n "/code\\/ch0[1-6]_/p;/code\\/common/p"'
  ```

  Expected: no output.

- [ ] Run the CPU-only shared-reference sanity check.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 -DCPU_ONLY code/common/cpu_ref_demo.cpp -o /tmp/cuda_tutorial_ref && /tmp/cuda_tutorial_ref'
  ```

  Expected: process exits 0 and all printed checks pass.

- [ ] Commit Ch01–06 CUDA normalization.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/common/cuda_utils.h code/common/cpu_ref.h code/common/check.h code/ch01_intro code/ch02_hello code/ch03_threads code/ch04_arch code/ch05_memory code/ch06_tile && git diff --cached --check && git diff --cached --stat && git commit -m "fix: enforce CUDA contracts in chapters 1 through 6"'
  ```

## Task 9: Normalize CUDA Contracts in Ch07–14

**Files:**

- Modify: every `*.cu` under `code/ch07_reduce` through `code/ch14_mini_llm`
- Modify: `code/common/cpu_ref.h`
- Modify: `code/common/check.h`

- [ ] Add the five-field header and exact HTML anchor to every Ch07–14 `.cu`.

- [ ] Wrap every normal CUDA runtime call and put `KERNEL_CHECK()` after each launch.

- [ ] Add or repair correctness checks.

  Required boundary cases:

  ```text
  Ch07 reduction/scan: N=1003
  Ch08 async copies: N not divisible by block size
  Ch09 GEMM: M=37, N=53, K=29 where supported
  Ch10 softmax/norm: rows=7, cols=1003
  Ch11 attention: T=17, D=31 for scalar path
  Ch12 teaching FA: T=33, D=32
  Ch13 RoPE/KV/SwiGLU: odd token count and partial final block
  Ch14 GPT-2: add `--self-test --seed=1234`; construct toy weights in memory and compare GPU final logits with the CPU reference
  ```

  WMMA-specific shapes may keep hardware-required multiples, but the program must reject invalid shapes with a clear message rather than read out of bounds.

- [ ] Verify Ch07–14 CUDA diagnostics are empty.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks cuda 2>&1 | sed -n "/code\\/ch\\(0[7-9]\\|1[0-4]\\)_/p"'
  ```

  Expected: no output.

- [ ] Run the CPU reference sanity check again.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 -DCPU_ONLY code/common/cpu_ref_demo.cpp -o /tmp/cuda_tutorial_ref && /tmp/cuda_tutorial_ref'
  ```

  Expected: process exits 0.

- [ ] Commit Ch07–14 CUDA normalization.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/common/cpu_ref.h code/common/check.h code/ch07_reduce code/ch08_async code/ch09_gemm code/ch10_softmax code/ch11_attention code/ch12_flashattn code/ch13_llm_parts code/ch14_mini_llm && git diff --cached --check && git diff --cached --stat && git commit -m "fix: enforce CUDA contracts in chapters 7 through 14"'
  ```

## Task 10: Normalize the Ch15 Profiling Examples

**Files:**

- Modify: every `*.cu` under `code/ch15_profiling`

- [ ] Add the five-field header and exact Ch15 HTML anchor to all 22 profiling files.

- [ ] Classify hardware requirements per example.

  `multi_gpu_p2p_profile.cu` and `tp_allreduce_profile.cu` require two GPUs and P2P access. All other current Ch15 examples require one `sm_75+` GPU unless their source uses a stricter instruction.

- [ ] Add `KERNEL_CHECK()` after every launch, including these currently flagged files:

  ```text
  allocator_profile.cu
  chunked_prefill_profile.cu
  cuda_graph_decode.cu
  host_transfer_profile.cu
  kv_quant_profile.cu
  logits_processor_profile.cu
  paged_kv_decode_profile.cu
  prefix_cache_profile.cu
  rope_layout_profile.cu
  spec_decode_profile.cu
  sync_profile.cu
  tp_allreduce_profile.cu
  ```

  For graph-captured launches, call `KERNEL_CHECK()` immediately after the launch just as for eager launches. If the current macro proves capture-unsafe on a supported GPU, fix the shared checking helper and add a regression test; do not waive the launch check.

- [ ] Ensure every optimization comparison first verifies identical or tolerance-equivalent output.

  Quantized examples must state and enforce their tolerance. Speculative decoding must report accepted-token equivalence, not only throughput.

- [ ] Run focused verification.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks cuda 2>&1 | sed -n "/code\\/ch15_profiling/p"'
  ```

  Expected: no output.

- [ ] Commit Ch15 normalization.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/ch15_profiling && git diff --cached --check && git diff --cached --stat && git commit -m "fix: enforce CUDA contracts in profiling labs"'
  ```

## Task 11: Give Every Chapter a Runnable Starter/Solution Exercise

**Files:**

- Modify: `code/ch01_intro/README.md` through `code/ch15_profiling/README.md`
- Create: `code/ch04_arch/exercises/01_warp_branch_layout_starter.cu`
- Create: `code/ch04_arch/exercises/01_warp_branch_layout_solution.cu`
- Create: `code/ch07_reduce/exercises/01_block_reduce_starter.cu`
- Create: `code/ch07_reduce/exercises/01_block_reduce_solution.cu`
- Create: `code/ch08_async/exercises/01_stream_overlap_starter.cu`
- Create: `code/ch08_async/exercises/01_stream_overlap_solution.cu`
- Create: `code/ch09_gemm/exercises/01_wmma_shape_guard_starter.cu`
- Create: `code/ch09_gemm/exercises/01_wmma_shape_guard_solution.cu`
- Create: `code/ch10_softmax/exercises/01_masked_softmax_starter.cu`
- Create: `code/ch10_softmax/exercises/01_masked_softmax_solution.cu`
- Create: `code/ch11_attention/exercises/01_causal_mask_starter.cu`
- Create: `code/ch11_attention/exercises/01_causal_mask_solution.cu`
- Create: `code/ch12_flashattn/exercises/01_partial_tile_starter.cu`
- Create: `code/ch12_flashattn/exercises/01_partial_tile_solution.cu`
- Create: `code/ch13_llm_parts/exercises/01_topk_starter.cu`
- Create: `code/ch13_llm_parts/exercises/01_topk_solution.cu`
- Create: `code/ch14_mini_llm/exercises/01_kv_cache_index_starter.cu`
- Create: `code/ch14_mini_llm/exercises/01_kv_cache_index_solution.cu`
- Create: `code/ch15_profiling/exercises/01_nvtx_range_starter.cu`
- Create: `code/ch15_profiling/exercises/01_nvtx_range_solution.cu`
- Modify: `code/ch04_arch/Makefile`, `code/ch07_reduce/Makefile`, `code/ch08_async/Makefile`, `code/ch09_gemm/Makefile`, `code/ch10_softmax/Makefile`, `code/ch11_attention/Makefile`, `code/ch12_flashattn/Makefile`, `code/ch13_llm_parts/Makefile`, `code/ch14_mini_llm/Makefile`, `code/ch15_profiling/Makefile`

- [ ] Add a failing README/exercise coverage test.

  Require every manifest chapter to contain at least one matched basename pair:

  ```text
  exercises/<name>_starter.cu
  exercises/<name>_solution.cu
  ```

  Require both files to be listed in the chapter README.

- [ ] Add the ten missing exercise pairs with these exact learning checks:

  | Chapter | Exercise acceptance |
  |---|---|
  | Ch04 | regroup branch predicates by warp; output matches CPU; time both layouts |
  | Ch07 | finish shared-memory block reduction; pass `N=1003` |
  | Ch08 | overlap H2D/kernel/D2H with two streams; output equals serial path |
  | Ch09 | reject invalid WMMA dimensions; pass one valid padded case |
  | Ch10 | implement causal masked softmax; row sums are 1 within tolerance |
  | Ch11 | add causal masking to attention score; compare with CPU attention |
  | Ch12 | guard the final partial Q/K tile; pass `T=33` |
  | Ch13 | implement deterministic top-k selection with stable tie breaking |
  | Ch14 | compute per-layer/head/token KV offsets and prove non-overlap |
  | Ch15 | add NVTX ranges around warmup and measured iterations only |

  Starter files must compile but fail their correctness assertion until the marked implementation block is completed. Solution files must contain no hidden framework dependency.

- [ ] Add exercise targets to each affected chapter Makefile.

  Keep default `all` focused on main examples. Compile the pair directly from the chapter Makefile:

```make
EXERCISE_BINS = \
	exercises/01_name_starter \
	exercises/01_name_solution

exercises:
	$(MAKE) $(EXERCISE_BINS)

exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)
```

  Replace `01_name` with the exact basename listed for that chapter. Add the exercise binaries to `clean`. Ch15 reuses its existing `LDLIBS` so the NVTX exercise links consistently.

- [ ] Index every existing and new `.cu` file in each chapter README.

  This fixes the known omissions in Ch02, Ch03, Ch05, Ch06, and Ch14 as well as the new files.

- [ ] Run README and CUDA static checks.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks readmes,cuda'
  ```

  Expected: both contracts pass.

- [ ] Commit exercises and indexes.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add code/ch01_intro/README.md code/ch02_hello/README.md code/ch03_threads/README.md code/ch04_arch code/ch05_memory/README.md code/ch06_tile/README.md code/ch07_reduce code/ch08_async code/ch09_gemm code/ch10_softmax code/ch11_attention code/ch12_flashattn code/ch13_llm_parts code/ch14_mini_llm code/ch15_profiling scripts/tests/test_verify_tutorial.py && git diff --cached --check && git diff --cached --stat && git commit -m "feat: add baseline exercises to every chapter"'
  ```

## Task 12: Update the 2026-07 NVIDIA and Inference Facts

**Files:**

- Modify: `docs/ch01-intro/index.html` through `docs/ch15-profiling/index.html`
- Modify: `docs/glossary.html`
- Modify: `reference/links.md`
- Modify: `reference/papers.md`
- Create: `reference/fact-snapshot-2026-07.md`

- [ ] Create a fact ledger before editing prose.

  `reference/fact-snapshot-2026-07.md` must have columns:

  ```text
  Topic | Previous wording | 2026-07 wording | Primary source | Affected files
  ```

  Include at least CUDA guide, CUTLASS/CuTe, FlashAttention-4, vLLM V1, Blackwell/Blackwell Ultra, NCCL, NVSHMEM, CUPTI, and Ch14 limitations.

- [ ] Update CUDA guide references.

  Replace visible “Programming Guide v13.1” with “CUDA Programming Guide 13.2（核验：2026-07-20）”. Replace the legacy `/cuda-c-programming-guide/` URL with:

  ```text
  https://docs.nvidia.com/cuda/cuda-programming-guide/
  ```

  Do not mechanically preserve obsolete section numbers. Verify each cited topic against the 13.2 contents and use named sections when numbering changed.

- [ ] Update CUTLASS and CuTe wording.

  Replace “CUTLASS 3.5+” as a current baseline with “CUTLASS 4.6.1 / CuTe DSL（2026-07 快照）”. Preserve historical references only when explicitly labeled historical. Add:

  ```text
  https://docs.nvidia.com/cutlass/latest/overview.html
  https://docs.nvidia.com/cutlass/latest/CHANGELOG.html
  ```

  Distinguish the C++ template API from the Python CuTe DSL; do not claim that every path was “rewritten in CuTe DSL”.

- [ ] Turn the FA4 preview into a published-current section.

  In Ch12:

  - rename the preview heading to `FlashAttention-4：Blackwell 异步流水与软件调度`;
  - cite `https://arxiv.org/abs/2603.05451`;
  - remove “预期 2025 末”, RFC tracking language, and claims not supported by the paper;
  - state that repo performance remains `TODO(on GPU)` until Blackwell validation.

- [ ] Update vLLM references to the V1 engine.

  Replace Ch12–14 statements that treat vLLM v0.x as current. Cite:

  ```text
  https://docs.vllm.ai/en/latest/usage/v1_guide/
  ```

  Explain the unified token-budget scheduler and mark V0 references as historical only where chronology matters.

- [ ] Correct hardware tables and scope.

  In Ch01, Ch04, Ch05, Ch09, Ch14, and Ch15:

  - separate B200 from B300/GB300 rather than writing `B100/B200` as one specification;
  - use `180 GB` for B200, `186 GB` for GB200, and `288 GB` for B300, each with an NVIDIA documentation link and the `2026-07-20` verification date;
  - use official NVIDIA product/HGX pages for memory, bandwidth, interconnect, and compute values;
  - state dense versus sparse and dtype wherever a peak number remains;
  - remove cloud hourly prices unless a dated provider SKU/source is linked;
  - remove unsupported competitor equivalence and market-share percentages.

- [ ] Add current production-tool snapshot links without teaching them deeply yet.

  Append authoritative links for CUDA 13.2, CUTLASS 4.6.1, NCCL 2.30, NVSHMEM 3.7, NIXL, CUPTI, DCGM, TensorRT-LLM, Dynamo, and vLLM V1 to `reference/links.md`. Preserve its append-only history by adding a dated section.

- [ ] Update glossary first occurrences for new or corrected terms.

  At minimum include: CuTe DSL, TMEM, TCGEN05, NVFP4, MXFP4, goodput, continuous batching, paged KV cache, prefill/decode disaggregation, and Range Profiling.

- [ ] Run the stale-fact checker.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks facts'
  ```

  Expected: no banned stale version phrase remains.

- [ ] Commit factual updates.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/ch01-intro/index.html docs/ch02-hello/index.html docs/ch03-threads/index.html docs/ch04-arch/index.html docs/ch05-memory/index.html docs/ch06-tile/index.html docs/ch07-reduce/index.html docs/ch08-async/index.html docs/ch09-gemm/index.html docs/ch10-softmax/index.html docs/ch11-attention/index.html docs/ch12-flashattn/index.html docs/ch13-llm-parts/index.html docs/ch14-mini-llm/index.html docs/ch15-profiling/index.html docs/glossary.html reference/links.md reference/papers.md reference/fact-snapshot-2026-07.md && git diff --cached --check && git diff --cached --stat && git commit -m "docs: refresh CUDA and inference facts for 2026-07"'
  ```

## Task 13: Remove Unsupported Performance Promises

**Files:**

- Modify: `docs/ch01-intro/index.html` through `docs/ch15-profiling/index.html`
- Modify: `code/ch01_intro/README.md` through `code/ch15_profiling/README.md`
- Modify: `reference/fact-snapshot-2026-07.md`

- [ ] Generate the numeric-claim inventory.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks facts'
  ```

  Review every diagnostic, including known claims such as “5–15%”, “20–40%”, “30–50%”, “85% peak”, “90%+ market share”, and “2–3 倍”.

- [ ] Classify each claim into one of exactly four actions.

  ```text
  official  -> retain exact context and direct primary-source URL
  measured  -> retain command, hardware, versions, workload, and result artifact
  exercise  -> rewrite as a question the learner measures
  remove    -> replace with a qualitative mechanism explanation
  ```

  Do not convert an unsupported number into a vague “typical” number.

- [ ] Rewrite exercise READMEs so expected learning does not promise a speedup.

  Example:

  ```text
  Before: 典型值在 1.5×–4× 之间。
  After: 记录 pageable 与 pinned 的 H2D 带宽、GPU、CUDA 版本和传输大小；
         解释差异是否超过计时噪声。
  ```

- [ ] For retained repository measurements, add a stable result path.

  Use:

  ```text
  benchmarks/reports/chNN/<gpu>-<yyyy-mm-dd>.md
  ```

  This phase should not create a report containing invented data. If no real artifact exists, use `TODO(on GPU)` and the GPU verification banner.

- [ ] Run facts verification until clean.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && python3 scripts/verify_tutorial.py --root . --checks facts'
  ```

  Expected: `PASS tutorial contract (15 chapters)`.

- [ ] Commit evidence cleanup.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add docs/ch01-intro/index.html docs/ch02-hello/index.html docs/ch03-threads/index.html docs/ch04-arch/index.html docs/ch05-memory/index.html docs/ch06-tile/index.html docs/ch07-reduce/index.html docs/ch08-async/index.html docs/ch09-gemm/index.html docs/ch10-softmax/index.html docs/ch11-attention/index.html docs/ch12-flashattn/index.html docs/ch13-llm-parts/index.html docs/ch14-mini-llm/index.html docs/ch15-profiling/index.html code/ch01_intro/README.md code/ch02_hello/README.md code/ch03_threads/README.md code/ch04_arch/README.md code/ch05_memory/README.md code/ch06_tile/README.md code/ch07_reduce/README.md code/ch08_async/README.md code/ch09_gemm/README.md code/ch10_softmax/README.md code/ch11_attention/README.md code/ch12_flashattn/README.md code/ch13_llm_parts/README.md code/ch14_mini_llm/README.md code/ch15_profiling/README.md reference/fact-snapshot-2026-07.md && git diff --cached --check && git diff --cached --stat && git commit -m "docs: require evidence for performance claims"'
  ```

## Task 14: Run the Full Baseline Audit

**Files:**

- Create: `reference/quality-audit-2026-07.md`
- Modify only if a check fails: files reported by the failing check

- [ ] Run all dependency-free verification on `rlocal`.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && make verify'
  ```

  Expected:

  `PASS tutorial contract (15 chapters)` appears first, and the unittest summary ends with `OK`.

- [ ] Run the CPU-only reference check.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && clang++ -O2 -std=c++17 -DCPU_ONLY code/common/cpu_ref_demo.cpp -o /tmp/cuda_tutorial_ref && /tmp/cuda_tutorial_ref'
  ```

  Expected: exit code 0.

- [ ] Record CUDA toolchain availability without pretending a missing GPU is a pass.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && if command -v nvcc >/dev/null 2>&1; then nvcc --version; else echo "SKIP: nvcc unavailable on rlocal; CUDA build requires Linux NVIDIA validation host"; fi'
  ```

  Expected on the documented macOS host: the explicit `SKIP` message.

- [ ] Create `reference/quality-audit-2026-07.md`.

  Record:

  - commit SHA;
  - `make verify` result;
  - CPU-only check result;
  - CUDA build status as `not run: nvcc unavailable on rlocal`;
  - required future GPU matrix: sm_75/sm_80, sm_90a, sm_100a, and 2-GPU P2P;
  - exact remaining banners and `TODO(on GPU)` locations;
  - confirmation that Ch14 remains the teaching engine and Ch16 is the next implementation phase.

- [ ] Scan for placeholders and accidental claims.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && rg -n "CH_[A-Z_]+|TBD|FIXME|Programming Guide v13\\.1|CUTLASS 3\\.5|vLLM v?0\\.|FA v4 预告|预期 2025" README.md docs/ch*/index.html docs/glossary.html code/ch*/README.md || true'
  ```

  Expected: no stale placeholder/version match. `TODO(on GPU)` is allowed only where listed in the audit.

- [ ] Review the final diff and worktree boundary.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git diff --check && git status --short && git log --oneline -14'
  ```

  Expected: no whitespace errors; unrelated pre-existing user changes remain preserved and identifiable.

- [ ] Commit the audit record.

  Run:

  ```bash
  ssh rlocal 'cd /Users/zjw/Documents/LLM/ops && git add reference/quality-audit-2026-07.md && git diff --cached --check && git diff --cached && git commit -m "docs: record chapter 1 through 15 baseline audit"'
  ```

## Phase Exit Criteria

This phase is complete only when all of the following are true:

- `make verify` passes on `rlocal`.
- All 15 documents expose the ordered standard-section contract.
- All chapter-local paths, fragments, prev/next links, and code links pass the static checker.
- Every chapter README indexes every main example, exercise starter, exercise solution, and benchmark.
- Every chapter has at least one runnable starter/solution pair.
- Every `.cu` has the five-field header and explicit hardware requirement.
- Every normal CUDA runtime call is wrapped and every launch has a legal `KERNEL_CHECK`.
- Non-trivial kernels retain CPU/tolerance correctness checks, including boundary shapes.
- Current references use the 2026-07 snapshot: CUDA 13.2, CUTLASS 4.6.1/CuTe DSL, published FlashAttention-4, and vLLM V1.
- Unsupported market-share, cloud-price, hardware-equivalence, and speedup promises are removed.
- No GPU-dependent number is invented; unverified fields remain visibly `TODO(on GPU)`.
- The audit explicitly records that CUDA compilation and runtime validation still require the appropriate Linux NVIDIA hardware tiers.

After these criteria pass, write a separate implementation plan for Phase 2, “modern kernel update,” covering CUDA 13.2 features, CUTLASS 4.6/CuTe DSL, FA4, FP8/FP4, and Hopper/Blackwell architecture-tier examples.
