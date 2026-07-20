from __future__ import annotations

import json
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from scripts.verify_tutorial import (
    check_cuda,
    check_documents,
    check_facts,
    check_readmes,
    load_manifest,
    main,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION_TITLES = {
    "goals": "学习目标",
    "prerequisites": "前置知识",
    "concepts": "核心概念",
    "code": "关键代码",
    "output": "运行结果",
    "performance": "性能数据",
    "checklist": "自检清单",
    "exercises": "练习题",
    "pitfalls": "常见坑",
    "next": "下一章导览",
}
BASE_SECTIONS = [
    "goals",
    "prerequisites",
    "concepts",
    "code",
    "output",
    "checklist",
    "exercises",
    "pitfalls",
    "next",
]


def render_html(
    sections: list[str] | None = None,
    *,
    body: str = "",
    extra_head: str = "",
) -> str:
    selected = BASE_SECTIONS if sections is None else sections
    headings = "\n".join(
        f'<h2 id="{name}" data-section="{name}">{SECTION_TITLES[name]}</h2>'
        for name in selected
    )
    return (
        "<!doctype html><html><head>"
        f"{extra_head}</head><body>{headings}{body}</body></html>"
    )


def valid_cuda_source(body: str) -> str:
    return f"""/*
 * 学习目标: 验证测试 kernel
 * 参数: --N=1003
 * 预期输出: CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch01-test/index.html#code
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../common/cuda_utils.h"
{body}
"""


class RepoFixture:
    def __init__(self, root: Path, *, performance_required: bool = False) -> None:
        self.root = root
        self.code_dir = root / "code/ch01_test"
        self.doc = root / "docs/ch01-test/index.html"
        self.code_dir.mkdir(parents=True)
        self.doc.parent.mkdir(parents=True)
        self.doc.write_text(render_html(), encoding="utf-8")
        (self.code_dir / "README.md").write_text("# Chapter 01\n", encoding="utf-8")
        snapshot = root / "reference/fact-snapshot-2026-07.md"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_text(
            "# 事实快照：2026-07\n\n核验日期：2026-07-20。\n"
            "| Topic | Primary source |\n|---|---|\n"
            "| CUDA | https://docs.nvidia.com/cuda/ |\n",
            encoding="utf-8",
        )
        self.manifest = {
            "snapshot_date": "2026-07-20",
            "chapters": [
                {
                    "number": 1,
                    "code_dir": "code/ch01_test",
                    "doc": "docs/ch01-test/index.html",
                    "performance_required": performance_required,
                }
            ],
        }

    def write_manifest(self) -> Path:
        path = self.root / "scripts/tutorial_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.manifest, ensure_ascii=False),
            encoding="utf-8",
        )
        return path


class ManifestTests(unittest.TestCase):
    def test_manifest_has_unique_contiguous_chapters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.manifest["chapters"].append(
                {
                    "number": 1,
                    "code_dir": "code/ch01_duplicate",
                    "doc": "docs/ch01-duplicate/index.html",
                    "performance_required": False,
                }
            )
            path = fixture.write_manifest()

            with self.assertRaisesRegex(ValueError, "contiguous"):
                load_manifest(fixture.root, path)

    def test_manifest_paths_exist(self) -> None:
        manifest = load_manifest(REPO_ROOT)

        self.assertEqual(list(range(1, 16)), [c["number"] for c in manifest["chapters"]])
        for chapter in manifest["chapters"]:
            self.assertTrue((REPO_ROOT / chapter["code_dir"]).is_dir())
            self.assertTrue((REPO_ROOT / chapter["doc"]).is_file())


class DocumentContractTests(unittest.TestCase):
    def test_template_contains_ordered_standard_sections(self) -> None:
        template = (REPO_ROOT / "docs/_template/chapter.html").read_text(
            encoding="utf-8"
        )
        positions = [
            template.find(f'data-section="{section}"')
            for section in [
                "goals",
                "prerequisites",
                "concepts",
                "code",
                "output",
                "performance",
                "checklist",
                "exercises",
                "pitfalls",
                "next",
            ]
        ]

        self.assertNotIn(-1, positions)
        self.assertEqual(sorted(positions), positions)
        self.assertIn("<!-- CH_GPU_BANNER -->", template)

    def test_accepts_sections_in_contract_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))

            diagnostics = check_documents(fixture.root, fixture.manifest)

            self.assertEqual([], diagnostics)

    def test_rejects_missing_required_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            sections = [name for name in BASE_SECTIONS if name != "pitfalls"]
            fixture.doc.write_text(render_html(sections), encoding="utf-8")

            diagnostics = check_documents(fixture.root, fixture.manifest)

            self.assertIn("DOC_SECTION_MISSING", {item.code for item in diagnostics})

    def test_rejects_duplicate_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(BASE_SECTIONS + ["next"]),
                encoding="utf-8",
            )

            diagnostics = check_documents(fixture.root, fixture.manifest)

            self.assertIn("DOC_SECTION_DUPLICATE", {item.code for item in diagnostics})

    def test_requires_performance_only_for_core_chapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp), performance_required=True)

            missing = check_documents(fixture.root, fixture.manifest)
            self.assertIn("DOC_SECTION_MISSING", {item.code for item in missing})

            sections = BASE_SECTIONS.copy()
            sections.insert(sections.index("checklist"), "performance")
            fixture.doc.write_text(render_html(sections), encoding="utf-8")
            present = check_documents(fixture.root, fixture.manifest)
            self.assertEqual([], present)

    def test_rejects_broken_local_link_and_fragment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(
                    body=(
                        '<a href="missing.html#target">missing</a>'
                        '<a href="#not-present">fragment</a>'
                    )
                ),
                encoding="utf-8",
            )

            diagnostics = check_documents(fixture.root, fixture.manifest)
            codes = {item.code for item in diagnostics}

            self.assertIn("DOC_LINK_TARGET", codes)
            self.assertIn("DOC_LINK_FRAGMENT", codes)


class ReadmeContractTests(unittest.TestCase):
    def test_reports_chapter_without_matched_exercise_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))

            diagnostics = check_readmes(fixture.root, fixture.manifest)

            self.assertIn("README_EXERCISE_PAIR", {item.code for item in diagnostics})

    def test_reports_every_unindexed_cuda_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            exercises = fixture.code_dir / "exercises"
            exercises.mkdir()
            (fixture.code_dir / "main.cu").write_text("// main\n", encoding="utf-8")
            (exercises / "00_pair_starter.cu").write_text(
                "// starter\n",
                encoding="utf-8",
            )
            (exercises / "00_pair_solution.cu").write_text(
                "// solution\n",
                encoding="utf-8",
            )
            missing = exercises / "01_task_starter.cu"
            missing.write_text("// exercise\n", encoding="utf-8")
            (fixture.code_dir / "README.md").write_text(
                (
                    "# Chapter\n\n"
                    "`main.cu`\n"
                    "`00_pair_starter.cu`\n"
                    "`00_pair_solution.cu`\n"
                ),
                encoding="utf-8",
            )

            diagnostics = check_readmes(fixture.root, fixture.manifest)

            self.assertEqual(["README_CUDA_INDEX"], [item.code for item in diagnostics])
            self.assertIn(missing.name, diagnostics[0].message)


class CudaContractTests(unittest.TestCase):
    def test_rejects_missing_header_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "missing.cu"
            source.write_text(
                valid_cuda_source("int main() { return 0; }").replace(
                    " * 参数: --N=1003\n",
                    "",
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_HEADER_FIELD", {item.code for item in diagnostics})

    def test_rejects_raw_cuda_runtime_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "raw.cu"
            source.write_text(
                valid_cuda_source(
                    "int main() {\n"
                    "  void* ptr = nullptr;\n"
                    "  cudaMalloc(&ptr, 4);\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_API_UNCHECKED", {item.code for item in diagnostics})

    def test_rejects_launch_without_kernel_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "launch.cu"
            source.write_text(
                valid_cuda_source(
                    "__global__ void kernel() {}\n"
                    "int main() {\n"
                    "  kernel<<<1, 1>>>();\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_KERNEL_CHECK", {item.code for item in diagnostics})

    def test_accepts_cuda_check_and_kernel_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "valid.cu"
            source.write_text(
                valid_cuda_source(
                    "__global__ void kernel() {}\n"
                    "int main() {\n"
                    "  void* ptr = nullptr;\n"
                    "  CUDA_CHECK(cudaMalloc(&ptr, 4));\n"
                    "  kernel<<<1, 1>>>();\n"
                    "  KERNEL_CHECK();\n"
                    "  allclose(nullptr, nullptr, 0);\n"
                    "  CUDA_CHECK(cudaFree(ptr));\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertEqual([], diagnostics)

    def test_accepts_same_line_event_create_and_noexcept_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "timer.cu"
            source.write_text(
                valid_cuda_source(
                    "struct Timer {\n"
                    "  cudaEvent_t event;\n"
                    "  Timer() { CUDA_CHECK(cudaEventCreate(&event)); }\n"
                    "  ~Timer() { CUDA_CHECK_NOEXCEPT(cudaEventDestroy(event)); }\n"
                    "};\n"
                    "int main() { Timer timer; return 0; }"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertEqual([], diagnostics)

    def test_rejects_raw_event_destroy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "raw_cleanup.cu"
            source.write_text(
                valid_cuda_source(
                    "int main() {\n"
                    "  cudaEvent_t event;\n"
                    "  CUDA_CHECK(cudaEventCreate(&event));\n"
                    "  cudaEventDestroy(event);\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_API_UNCHECKED", {item.code for item in diagnostics})

    def test_rejects_unrelated_wrapper_before_raw_runtime_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "two_calls.cu"
            source.write_text(
                valid_cuda_source(
                    "int main() {\n"
                    "  void* p = nullptr;\n"
                    "  CUDA_CHECK(cudaFree(nullptr)); cudaMalloc(&p, 4);\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_API_UNCHECKED", {item.code for item in diagnostics})

    def test_rejects_multiline_cuda_check_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "multiline.cu"
            source.write_text(
                valid_cuda_source(
                    "int main() {\n"
                    "  cudaEvent_t event;\n"
                    "  CUDA_CHECK(\n"
                    "      cudaEventCreate(&event));\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_API_UNCHECKED", {item.code for item in diagnostics})

    def test_accepts_async_launch_check_for_capture_safe_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "async_launch.cu"
            source.write_text(
                valid_cuda_source(
                    "__global__ void kernel() {}\n"
                    "int main() {\n"
                    "  kernel<<<1, 1>>>();\n"
                    "  KERNEL_CHECK_ASYNC();\n"
                    "  allclose(nullptr, nullptr, 0);\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertEqual([], diagnostics)

    def test_accepts_multiline_kernel_launch_followed_by_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "multiline_launch.cu"
            source.write_text(
                valid_cuda_source(
                    "__global__ void kernel(int, int) {}\n"
                    "int main() {\n"
                    "  kernel<<<1, 1>>>(\n"
                    "      1,\n"
                    "      2);\n"
                    "  KERNEL_CHECK();\n"
                    "  allclose(nullptr, nullptr, 0);\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertEqual([], diagnostics)

    def test_rejects_kernel_without_correctness_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            source = fixture.code_dir / "unchecked_output.cu"
            source.write_text(
                valid_cuda_source(
                    "__global__ void kernel() {}\n"
                    "int main() {\n"
                    "  kernel<<<1, 1>>>();\n"
                    "  KERNEL_CHECK();\n"
                    "  return 0;\n"
                    "}"
                ),
                encoding="utf-8",
            )

            diagnostics = check_cuda(fixture.root, fixture.manifest)

            self.assertIn("CUDA_CORRECTNESS_ORACLE", {item.code for item in diagnostics})


class FactContractTests(unittest.TestCase):
    def test_rejects_fact_snapshot_with_wrong_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            snapshot = fixture.root / "reference/fact-snapshot-2026-07.md"
            snapshot.write_text(
                "# 事实快照：2026-07\n\n核验日期：2026-06-01。\n",
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertIn("FACT_SNAPSHOT_METADATA", {item.code for item in diagnostics})

    def test_rejects_banned_stale_version_phrase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(body="<p>Programming Guide v13.1</p>"),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertIn("FACT_CUDA_13_1", {item.code for item in diagnostics})

    def test_rejects_unsupported_numeric_performance_claim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(body="<p>该优化可让性能提升 30%。</p>"),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertIn("FACT_PERF_EVIDENCE", {item.code for item in diagnostics})

    def test_rejects_unsubstantiated_timing_and_bandwidth_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(
                    body=(
                        "<p>实测对比：naive 6.5 ms，330 GFLOPS；"
                        "tiled 1.2 ms，1800 GFLOPS。</p>"
                    )
                ),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertIn("FACT_PERF_EVIDENCE", {item.code for item in diagnostics})

    def test_rejects_performance_claim_split_across_table_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(
                    body="<table><tr><td>性能</td><td>CUDA 的 80–100%</td></tr></table>"
                ),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertIn("FACT_PERF_EVIDENCE", {item.code for item in diagnostics})

    def test_rejects_performance_claim_in_code_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(body="<pre><code>// 比 baseline 快 100×</code></pre>"),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertIn("FACT_PERF_EVIDENCE", {item.code for item in diagnostics})

    def test_rejects_chinese_multiplier_and_product_latency_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(
                    body=(
                        "<ul><li>FP8 推理吞吐再翻倍</li></ul>"
                        "<p>vLLM 实现约 50 us/token。</p>"
                    )
                ),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertGreaterEqual(
                sum(item.code == "FACT_PERF_EVIDENCE" for item in diagnostics),
                2,
            )

    def test_accepts_sourced_or_measured_claim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.doc.write_text(
                render_html(
                    body=(
                        '<p data-evidence="official">官方峰值提升 30%。'
                        '<a href="https://docs.nvidia.com/example">来源</a></p>'
                        '<p data-evidence="measured">实测性能提升 12%，'
                        "结果见 benchmarks/reports/ch01/a100-2026-07-20.md，"
                        "命令为 make bench。</p>"
                    )
                ),
                encoding="utf-8",
            )

            diagnostics = check_facts(fixture.root, fixture.manifest)

            self.assertEqual([], diagnostics)


class CliTests(unittest.TestCase):
    def test_returns_zero_and_prints_stable_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.write_manifest()
            exercises = fixture.code_dir / "exercises"
            exercises.mkdir()
            (exercises / "01_task_starter.cu").write_text("// starter\n", encoding="utf-8")
            (exercises / "01_task_solution.cu").write_text("// solution\n", encoding="utf-8")
            (fixture.code_dir / "README.md").write_text(
                (
                    "# Chapter 01\n\n"
                    "`01_task_starter.cu`\n"
                    "`01_task_solution.cu`\n"
                ),
                encoding="utf-8",
            )
            output = io.StringIO()

            with redirect_stdout(output):
                status = main(
                    [
                        "--root",
                        str(fixture.root),
                        "--checks",
                        "docs,readmes",
                    ]
                )

            self.assertEqual(0, status)
            self.assertEqual(
                "PASS tutorial contract (1 chapters)\n",
                output.getvalue(),
            )

    def test_returns_one_and_sorts_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RepoFixture(Path(tmp))
            fixture.write_manifest()
            fixture.doc.write_text(
                render_html(body='<a href="#absent">broken</a>'),
                encoding="utf-8",
            )
            output = io.StringIO()

            with redirect_stdout(output):
                status = main(
                    [
                        "--root",
                        str(fixture.root),
                        "--checks",
                        "docs",
                    ]
                )

            self.assertEqual(1, status)
            lines = output.getvalue().splitlines()
            self.assertTrue(lines[0].startswith("ERROR docs/ch01-test/index.html:"))
            self.assertEqual("FAIL 1 error(s)", lines[-1])


if __name__ == "__main__":
    unittest.main()
