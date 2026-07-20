#!/usr/bin/env python3
"""Static quality gates for the CUDA × LLM tutorial.

The checker intentionally uses only the Python standard library so it can run
on the macOS authoring host without CUDA or third-party packages.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote, urlsplit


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
BASE_SECTION_ORDER = [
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
HEADER_FIELDS = ("学习目标:", "参数:", "预期输出:", "对应 HTML 锚点:", "硬件要求:")
CUDA_CALL = re.compile(r"\bcuda[A-Z]\w*\s*\(")
HEADER_ANCHOR = re.compile(r"对应 HTML 锚点:\s*([^\s#]+)#([^\s*]+)")
CUDA_VERSION = re.compile(r"\bCUDA\s+\d+\.\d+\+")
SM_MINIMUM = re.compile(r"\bsm_\d+[a-z]?\+")
GPU_COUNT = re.compile(r"\b\d+\s*GPU")
PERF_KEYWORD = re.compile(
    r"(提速|加速|吞吐|延迟|性能|峰值|peak|实测|典型输出|对比)",
    re.IGNORECASE,
)
PERF_VALUE = re.compile(
    r"("
    r"\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?\s*(?:%|×|x|倍)"
    r"|~?\s*\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?\s*(?:tokens/s|GFLOPS|TFLOPS|GB/s|TB/s|ns|us|μs|ms)(?![A-Za-z])"
    r")",
    re.IGNORECASE,
)
ALLOWED_EVIDENCE = {"official", "measured", "exercise"}
BANNED_FACT_PATTERNS = {
    "FACT_CUDA_13_1": re.compile(r"Programming Guide v13\.1"),
    "FACT_LEGACY_CUDA_GUIDE": re.compile(r"cuda-c-programming-guide"),
    "FACT_CUTLASS_3_5": re.compile(r"CUTLASS 3\.5"),
    "FACT_VLLM_V0": re.compile(r"vLLM\s+v?0\.\d+"),
    "FACT_FA4_PREVIEW": re.compile(
        r"(FA|FlashAttention)\s*v?4.{0,24}(预告|预期)",
        re.IGNORECASE,
    ),
}
CHECK_NAMES = {"docs", "readmes", "cuda", "facts"}


def _has_perf_claim(text: str) -> bool:
    if PERF_KEYWORD.search(text) and PERF_VALUE.search(text):
        return True
    if re.search(
        r"(?:性能|吞吐|延迟|快|慢).{0,32}(?:翻倍|数量级)"
        r"|(?:翻倍|数量级).{0,32}(?:性能|吞吐|延迟|快|慢)",
        text,
    ):
        return True
    return bool(
        re.search(r"(?:快|慢).{0,24}(?:\d+(?:\.\d+)?\s*(?:%|×|x|倍))", text)
        or re.search(r"(?:\d+(?:\.\d+)?\s*(?:%|×|x|倍)).{0,24}(?:快|慢)", text)
        or (
            re.search(r"(?:vLLM|SGLang|TensorRT)", text, re.IGNORECASE)
            and PERF_VALUE.search(text)
        )
    )


@dataclass(frozen=True)
class Diagnostic:
    path: str
    line: int
    code: str
    message: str


@dataclass
class Heading:
    section: str
    title: str
    line: int


@dataclass
class Link:
    href: str
    line: int


@dataclass
class EvidenceScope:
    kind: str
    line: int
    text: List[str]
    links: List[str]


@dataclass
class ClaimScope:
    line: int
    text: List[str]
    evidenced: bool


class DocumentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: Set[str] = set()
        self.links: List[Link] = []
        self.headings: List[Heading] = []
        self._heading: Optional[Heading] = None

    def handle_starttag(
        self,
        tag: str,
        attrs: List[Tuple[str, Optional[str]]],
    ) -> None:
        values = {name: value or "" for name, value in attrs}
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "a" and values.get("href"):
            self.links.append(Link(values["href"], self.getpos()[0]))
        if tag == "h2" and values.get("data-section"):
            self._heading = Heading(
                values["data-section"],
                "",
                self.getpos()[0],
            )

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2" and self._heading is not None:
            self._heading.title = " ".join(self._heading.title.split())
            self.headings.append(self._heading)
            self._heading = None

    def handle_data(self, data: str) -> None:
        if self._heading is not None:
            self._heading.title += data


class FactParser(HTMLParser):
    def __init__(self, relative_path: str) -> None:
        super().__init__(convert_charrefs=True)
        self.relative_path = relative_path
        self.diagnostics: List[Diagnostic] = []
        self._stack: List[Optional[EvidenceScope]] = []
        self._active_scopes: List[EvidenceScope] = []
        self._claim_stack: List[Optional[ClaimScope]] = []
        self._active_claim: Optional[ClaimScope] = None
        self._ignored_depth = 0

    def handle_starttag(
        self,
        tag: str,
        attrs: List[Tuple[str, Optional[str]]],
    ) -> None:
        values = {name: value or "" for name, value in attrs}
        if tag in {"script", "style"}:
            self._ignored_depth += 1
        scope: Optional[EvidenceScope] = None
        if "data-evidence" in values:
            scope = EvidenceScope(
                values["data-evidence"],
                self.getpos()[0],
                [],
                [],
            )
            self._active_scopes.append(scope)
        if tag == "a" and values.get("href"):
            for active in self._active_scopes:
                active.links.append(values["href"])
        self._stack.append(scope)
        claim: Optional[ClaimScope] = None
        if tag in {"details", "li", "p", "pre", "table", "tr"} and self._active_claim is None:
            claim = ClaimScope(self.getpos()[0], [], bool(self._active_scopes))
            self._active_claim = claim
        self._claim_stack.append(claim)

    def handle_startendtag(
        self,
        tag: str,
        attrs: List[Tuple[str, Optional[str]]],
    ) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._ignored_depth:
            self._ignored_depth -= 1
        if self._claim_stack:
            claim = self._claim_stack.pop()
            if claim is not None:
                text = " ".join(claim.text)
                if _has_perf_claim(text) and not claim.evidenced and "TODO(on GPU)" not in text:
                    self.diagnostics.append(
                        Diagnostic(
                            self.relative_path,
                            claim.line,
                            "FACT_PERF_EVIDENCE",
                            "numeric performance claim needs data-evidence",
                        )
                    )
                self._active_claim = None
        if not self._stack:
            return
        scope = self._stack.pop()
        if scope is not None:
            self._validate_scope(scope)
            self._active_scopes.remove(scope)

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        text = " ".join(data.split())
        if not text:
            return
        for scope in self._active_scopes:
            scope.text.append(text)
        if self._active_claim is not None:
            self._active_claim.text.append(text)

    def close(self) -> None:
        super().close()
        while self._stack:
            self.handle_endtag("")

    def _validate_scope(self, scope: EvidenceScope) -> None:
        text = " ".join(scope.text)
        if not _has_perf_claim(text):
            return
        if scope.kind not in ALLOWED_EVIDENCE:
            self.diagnostics.append(
                Diagnostic(
                    self.relative_path,
                    scope.line,
                    "FACT_EVIDENCE_KIND",
                    f"unsupported data-evidence value: {scope.kind}",
                )
            )
            return
        if scope.kind == "official" and not any(
            urlsplit(link).scheme in {"http", "https"} for link in scope.links
        ):
            self.diagnostics.append(
                Diagnostic(
                    self.relative_path,
                    scope.line,
                    "FACT_OFFICIAL_SOURCE",
                    "official evidence needs a direct source link",
                )
            )
        if scope.kind == "measured":
            has_artifact = "benchmarks/reports/" in text
            has_command = bool(re.search(r"(命令|command|make\s|python\d?\s|\./)", text))
            if not (has_artifact and has_command):
                self.diagnostics.append(
                    Diagnostic(
                        self.relative_path,
                        scope.line,
                        "FACT_MEASURED_SOURCE",
                        "measured evidence needs a result artifact and command",
                    )
                )
        if scope.kind == "exercise" and not re.search(r"(测量|记录|实测)", text):
            self.diagnostics.append(
                Diagnostic(
                    self.relative_path,
                    scope.line,
                    "FACT_EXERCISE_ACTION",
                    "exercise evidence must ask the learner to measure or record",
                )
            )


def _relative(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _line_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _parse_html(path: Path) -> DocumentParser:
    parser = DocumentParser()
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    return parser


def load_manifest(
    root: Path,
    manifest_path: Optional[Path] = None,
) -> Dict[str, object]:
    path = manifest_path or root / "scripts/tutorial_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    chapters = data.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        raise ValueError("manifest chapters must be a non-empty list")
    numbers = [chapter.get("number") for chapter in chapters]
    if numbers != list(range(1, len(chapters) + 1)):
        raise ValueError("manifest chapter numbers must be unique and contiguous")
    for chapter in chapters:
        for field in ("code_dir", "doc", "performance_required"):
            if field not in chapter:
                raise ValueError(f"manifest chapter {chapter['number']} missing {field}")
    return data


def _expected_sections(chapter: Dict[str, object]) -> List[str]:
    expected = list(BASE_SECTION_ORDER)
    if chapter["performance_required"]:
        expected.insert(expected.index("checklist"), "performance")
    return expected


def _target_for_link(doc_path: Path, href: str) -> Tuple[Path, str]:
    parsed = urlsplit(href)
    link_path = unquote(parsed.path)
    target = doc_path if not link_path else (doc_path.parent / link_path).resolve()
    if target.is_dir():
        target = target / "index.html"
    return target, unquote(parsed.fragment)


def check_documents(
    root: Path,
    manifest: Dict[str, object],
) -> List[Diagnostic]:
    diagnostics: List[Diagnostic] = []
    parser_cache: Dict[Path, DocumentParser] = {}
    for chapter in manifest["chapters"]:
        doc_path = root / chapter["doc"]
        relative = _relative(root, doc_path)
        if not doc_path.is_file():
            diagnostics.append(
                Diagnostic(relative, 1, "DOC_MISSING", "chapter document does not exist")
            )
            continue
        parser = _parse_html(doc_path)
        parser_cache[doc_path.resolve()] = parser
        expected = _expected_sections(chapter)
        present = [heading.section for heading in parser.headings]

        for section in expected:
            count = present.count(section)
            if count == 0:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        1,
                        "DOC_SECTION_MISSING",
                        f"missing standard section: {section}",
                    )
                )
            elif count > 1:
                duplicate = next(
                    item
                    for item in parser.headings
                    if item.section == section
                )
                diagnostics.append(
                    Diagnostic(
                        relative,
                        duplicate.line,
                        "DOC_SECTION_DUPLICATE",
                        f"duplicate standard section: {section}",
                    )
                )

        known = [section for section in present if section in expected]
        if known != [section for section in expected if section in present]:
            diagnostics.append(
                Diagnostic(
                    relative,
                    1,
                    "DOC_SECTION_ORDER",
                    "standard sections are not in contract order",
                )
            )

        for heading in parser.headings:
            expected_title = SECTION_TITLES.get(heading.section)
            if expected_title is None:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        heading.line,
                        "DOC_SECTION_UNKNOWN",
                        f"unknown data-section: {heading.section}",
                    )
                )
            elif heading.title != expected_title:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        heading.line,
                        "DOC_SECTION_TITLE",
                        f"{heading.section} heading must be {expected_title}",
                    )
                )

        for link in parser.links:
            if "CH_" in link.href:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        link.line,
                        "DOC_LINK_PLACEHOLDER",
                        f"unresolved navigation placeholder: {link.href}",
                    )
                )
                continue
            parsed = urlsplit(link.href)
            if parsed.scheme in {"http", "https", "mailto", "javascript"}:
                continue
            if link.href.startswith("//"):
                continue
            target, fragment = _target_for_link(doc_path, link.href)
            if not target.exists():
                diagnostics.append(
                    Diagnostic(
                        relative,
                        link.line,
                        "DOC_LINK_TARGET",
                        f"missing local target: {link.href}",
                    )
                )
                continue
            if fragment and target.suffix.lower() in {".html", ".htm"}:
                target_parser = parser_cache.get(target.resolve())
                if target_parser is None:
                    target_parser = _parse_html(target)
                    parser_cache[target.resolve()] = target_parser
                if fragment not in target_parser.ids:
                    diagnostics.append(
                        Diagnostic(
                            relative,
                            link.line,
                            "DOC_LINK_FRAGMENT",
                            f"missing fragment #{fragment} in {_relative(root, target)}",
                        )
                    )
    return diagnostics


def check_readmes(
    root: Path,
    manifest: Dict[str, object],
) -> List[Diagnostic]:
    diagnostics: List[Diagnostic] = []
    for chapter in manifest["chapters"]:
        code_dir = root / chapter["code_dir"]
        readme = code_dir / "README.md"
        relative = _relative(root, readme)
        if not readme.is_file():
            diagnostics.append(
                Diagnostic(relative, 1, "README_MISSING", "chapter README does not exist")
            )
            continue
        text = readme.read_text(encoding="utf-8")
        exercises = code_dir / "exercises"
        starters = (
            sorted(exercises.glob("*_starter.cu"))
            if exercises.is_dir()
            else []
        )
        matched_pairs = [
            starter
            for starter in starters
            if starter.with_name(
                starter.name.replace("_starter.cu", "_solution.cu")
            ).is_file()
        ]
        if not matched_pairs:
            diagnostics.append(
                Diagnostic(
                    relative,
                    1,
                    "README_EXERCISE_PAIR",
                    "chapter needs at least one matched _starter.cu/_solution.cu pair",
                )
            )
        for source in sorted(code_dir.rglob("*.cu")):
            if f"`{source.name}`" not in text:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        1,
                        "README_CUDA_INDEX",
                        f"README does not index {source.name}",
                    )
                )
    return diagnostics


def _sanitize_cpp(text: str) -> str:
    output = list(text)
    index = 0
    state = "code"
    quote = ""
    while index < len(text):
        current = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if state == "code":
            if current == "/" and following == "/":
                output[index] = output[index + 1] = " "
                index += 2
                state = "line_comment"
                continue
            if current == "/" and following == "*":
                output[index] = output[index + 1] = " "
                index += 2
                state = "block_comment"
                continue
            if current in {'"', "'"}:
                quote = current
                output[index] = " "
                index += 1
                state = "string"
                continue
        elif state == "line_comment":
            if current == "\n":
                state = "code"
            else:
                output[index] = " "
        elif state == "block_comment":
            if current == "*" and following == "/":
                output[index] = output[index + 1] = " "
                index += 2
                state = "code"
                continue
            if current != "\n":
                output[index] = " "
        elif state == "string":
            if current == "\\" and following:
                output[index] = output[index + 1] = " "
                index += 2
                continue
            output[index] = " "
            if current == quote:
                state = "code"
        index += 1
    return "".join(output)


def _header_block(text: str) -> str:
    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped.startswith("/*"):
        return ""
    end = stripped.find("*/")
    return "" if end < 0 else stripped[: end + 2]


def _anchor_ids(path: Path) -> Set[str]:
    return _parse_html(path).ids if path.is_file() else set()


def check_cuda(
    root: Path,
    manifest: Dict[str, object],
) -> List[Diagnostic]:
    diagnostics: List[Diagnostic] = []
    for chapter in manifest["chapters"]:
        code_dir = root / chapter["code_dir"]
        for source in sorted(code_dir.rglob("*.cu")):
            relative = _relative(root, source)
            text = source.read_text(encoding="utf-8")
            header = _header_block(text)
            for field in HEADER_FIELDS:
                if field not in header:
                    diagnostics.append(
                        Diagnostic(
                            relative,
                            1,
                            "CUDA_HEADER_FIELD",
                            f"top block comment missing {field}",
                        )
                    )

            anchor = HEADER_ANCHOR.search(header)
            if anchor:
                target = root / anchor.group(1)
                if not target.is_file():
                    diagnostics.append(
                        Diagnostic(
                            relative,
                            1,
                            "CUDA_HEADER_ANCHOR",
                            f"missing HTML target: {anchor.group(1)}",
                        )
                    )
                elif anchor.group(2) not in _anchor_ids(target):
                    diagnostics.append(
                        Diagnostic(
                            relative,
                            1,
                            "CUDA_HEADER_ANCHOR",
                            f"missing HTML fragment: #{anchor.group(2)}",
                        )
                    )
            elif "对应 HTML 锚点:" in header:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        1,
                        "CUDA_HEADER_ANCHOR",
                        "HTML anchor must contain a path and fragment",
                    )
                )

            hardware = next(
                (
                    line.split("硬件要求:", 1)[1]
                    for line in header.splitlines()
                    if "硬件要求:" in line
                ),
                "",
            )
            if hardware and not (
                CUDA_VERSION.search(hardware)
                and SM_MINIMUM.search(hardware)
                and GPU_COUNT.search(hardware)
            ):
                diagnostics.append(
                    Diagnostic(
                        relative,
                        1,
                        "CUDA_HEADER_HARDWARE",
                        "hardware requirement needs CUDA version, sm minimum, and GPU count",
                    )
                )

            clean = _sanitize_cpp(text)
            lines = clean.splitlines()
            for line_number, line in enumerate(lines, start=1):
                for match in CUDA_CALL.finditer(line):
                    prefix = line[: match.start()]
                    wrapped = bool(
                        re.search(
                            r"(?:CUDA_CHECK|CUDA_CHECK_NOEXCEPT)\s*\(\s*$",
                            prefix,
                        )
                    )
                    if not wrapped:
                        diagnostics.append(
                            Diagnostic(
                                relative,
                                line_number,
                                "CUDA_API_UNCHECKED",
                                f"runtime API is not wrapped: {match.group(0).rstrip('(').strip()}",
                            )
                        )
                if "<<<" not in line:
                    continue
                launch_end = line_number - 1
                launch_text = line
                while (
                    launch_end + 1 < len(lines)
                    and (
                        ">>>" not in launch_text
                        or ";" not in launch_text.split(">>>", 1)[-1]
                    )
                ):
                    launch_end += 1
                    launch_text += "\n" + lines[launch_end]
                launch_tail = (
                    launch_text.split(">>>", 1)[-1]
                    if ">>>" in launch_text
                    else ""
                )
                same_line_followup = (
                    launch_tail.split(";", 1)[1].strip()
                    if ";" in launch_tail
                    else ""
                )
                if re.match(
                    r"^KERNEL_CHECK(?:_ASYNC)?\s*\(\s*\)\s*;",
                    same_line_followup,
                ):
                    continue
                next_statement = ""
                next_line = launch_end + 1
                for candidate_number in range(launch_end + 1, len(lines)):
                    candidate = lines[candidate_number].strip()
                    if candidate:
                        next_statement = candidate
                        next_line = candidate_number + 1
                        break
                if (
                    not re.match(
                        r"^KERNEL_CHECK(?:_ASYNC)?\s*\(\s*\)\s*;",
                        next_statement,
                    )
                ):
                    diagnostics.append(
                        Diagnostic(
                            relative,
                            next_line,
                            "CUDA_KERNEL_CHECK",
                            "kernel launch must be followed by KERNEL_CHECK()",
                        )
                    )
            has_oracle = bool(
                re.search(r"\ballclose\w*\s*\(|\bcheck_(?:result|close|exact)\s*\(", clean)
                or re.search(
                    r"(?:\b(?:href|reference)\b.{0,400}==|==.{0,400}\b(?:href|reference)\b)",
                    clean,
                    re.DOTALL,
                )
                or ("cpu_ref::" in clean and "==" in clean)
            )
            needs_oracle = bool(
                re.search(r"(CPU/GPU|allclose|correctness|reference|一致|等价)", header)
            )
            if "<<<" in clean and needs_oracle and not has_oracle:
                diagnostics.append(
                    Diagnostic(
                        relative,
                        1,
                        "CUDA_CORRECTNESS_ORACLE",
                        "kernel source needs an explicit CPU/tolerance correctness oracle",
                    )
                )
    return diagnostics


def _stale_fact_diagnostics(relative: str, text: str) -> List[Diagnostic]:
    diagnostics: List[Diagnostic] = []
    for code, pattern in BANNED_FACT_PATTERNS.items():
        for match in pattern.finditer(text):
            diagnostics.append(
                Diagnostic(
                    relative,
                    _line_for_offset(text, match.start()),
                    code,
                    f"stale factual phrase: {match.group(0)}",
                )
            )
    return diagnostics


def check_facts(
    root: Path,
    manifest: Dict[str, object],
) -> List[Diagnostic]:
    diagnostics: List[Diagnostic] = []
    snapshot_date = str(manifest.get("snapshot_date", ""))
    snapshot_month = snapshot_date[:7]
    snapshot_path = root / f"reference/fact-snapshot-{snapshot_month}.md"
    snapshot_relative = _relative(root, snapshot_path)
    if not snapshot_path.is_file():
        diagnostics.append(
            Diagnostic(
                snapshot_relative,
                1,
                "FACT_SNAPSHOT_MISSING",
                "dated fact snapshot is required by tutorial_manifest.json",
            )
        )
    else:
        snapshot_text = snapshot_path.read_text(encoding="utf-8")
        has_date = f"核验日期：{snapshot_date}" in snapshot_text
        has_source_table = "Primary source" in snapshot_text and "https://" in snapshot_text
        if not (has_date and has_source_table):
            diagnostics.append(
                Diagnostic(
                    snapshot_relative,
                    1,
                    "FACT_SNAPSHOT_METADATA",
                    "fact snapshot needs matching verification date and primary sources",
                )
            )
    paths = [root / "README.md"]
    paths.extend(root / chapter["doc"] for chapter in manifest["chapters"])
    for path in paths:
        if not path.is_file():
            continue
        relative = _relative(root, path)
        text = path.read_text(encoding="utf-8")
        diagnostics.extend(_stale_fact_diagnostics(relative, text))
        if path.suffix.lower() in {".html", ".htm"}:
            parser = FactParser(relative)
            parser.feed(text)
            parser.close()
            diagnostics.extend(parser.diagnostics)
    return diagnostics


def run_checks(root: Path, selected: Set[str]) -> List[Diagnostic]:
    manifest = load_manifest(root)
    diagnostics: List[Diagnostic] = []
    if "docs" in selected:
        diagnostics.extend(check_documents(root, manifest))
    if "readmes" in selected:
        diagnostics.extend(check_readmes(root, manifest))
    if "cuda" in selected:
        diagnostics.extend(check_cuda(root, manifest))
    if "facts" in selected:
        diagnostics.extend(check_facts(root, manifest))
    return sorted(
        diagnostics,
        key=lambda item: (item.path, item.line, item.code, item.message),
    )


def _parse_checks(value: str) -> Set[str]:
    selected = {item.strip() for item in value.split(",") if item.strip()}
    if "all" in selected:
        return set(CHECK_NAMES)
    unknown = selected - CHECK_NAMES
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown checks: {', '.join(sorted(unknown))}"
        )
    if not selected:
        raise argparse.ArgumentTypeError("at least one check is required")
    return selected


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checks", type=_parse_checks, default=set(CHECK_NAMES))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        diagnostics = run_checks(root, args.checks)
        chapter_count = len(load_manifest(root)["chapters"])
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR tutorial manifest: {error}")
        return 2
    if diagnostics:
        for item in diagnostics:
            print(
                f"ERROR {item.path}:{item.line} "
                f"{item.code} {item.message}"
            )
        print(f"FAIL {len(diagnostics)} error(s)")
        return 1
    print(f"PASS tutorial contract ({chapter_count} chapters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
