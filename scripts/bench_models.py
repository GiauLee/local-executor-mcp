#!/usr/bin/env python3
"""Benchmark local models on small, auto-generated coding tasks (stdlib only).

For every model x task x repetition the script builds a fresh throw-away git repo,
runs the agent loop in a git worktree and then grades OBJECTIVELY by running the
repo's unittest suite itself. The model's own claim of success is ignored.

Outputs (in --out-dir): runs.jsonl, results.csv, summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_loop import run_react_turn  # noqa: E402
from llm_client import LLMClient  # noqa: E402
from roles import get_role  # noqa: E402
from worktree import create_worktree  # noqa: E402

TEST_CMD = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."]

# --------------------------------------------------------------------------- sample repo

FILES: dict[str, str] = {
    "dna.py": '''"""Tiny DNA helpers."""

_COMP = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}


def complement(seq: str) -> str:
    return "".join(_COMP[b] for b in seq.upper())


def reverse_complement(seq: str) -> str:
    return complement(seq)[::-1]


def count_bases(seq: str) -> dict:
    counts: dict = {}
    for b in seq.upper():
        counts[b] = counts.get(b, 0) + 1
    return counts
''',
    "fastq.py": '''"""Minimal FASTQ parser."""


def parse_fastq(text: str) -> list:
    """Return a list of (read_id, sequence, quality) tuples."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    reads = []
    for i in range(0, len(lines) - 3, 4):
        read_id = lines[i][1:]
        reads.append((read_id, lines[i + 1], lines[i + 3]))
    return reads
''',
    "quality.py": '''"""Phred quality helpers (Sanger / Phred+33 encoding)."""


def phred_scores(qual: str) -> list:
    return [ord(c) - 33 for c in qual]


def mean_quality(qual: str) -> float:
    scores = phred_scores(qual)
    return sum(scores) / len(scores) if scores else 0.0
''',
    "pipeline.py": '''"""Glue code: summarise a FASTQ text."""

from fastq import parse_fastq
from quality import mean_quality


def summarize_fastq(text: str) -> dict:
    reads = parse_fastq(text)
    quals = [mean_quality(q) for _, _, q in reads]
    return {
        "reads": len(reads),
        "ids": [r[0] for r in reads],
        "mean_quality": sum(quals) / len(quals) if quals else 0.0,
    }
''',
    "tests/__init__.py": "",
    "tests/test_dna.py": '''import unittest

from dna import complement, count_bases, reverse_complement


class TestDna(unittest.TestCase):
    def test_complement(self):
        self.assertEqual(complement("ACGT"), "TGCA")

    def test_reverse_complement(self):
        self.assertEqual(reverse_complement("AACG"), "CGTT")

    def test_count_bases(self):
        self.assertEqual(count_bases("AACG"), {"A": 2, "C": 1, "G": 1})


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_pipeline.py": '''import unittest

from pipeline import summarize_fastq

FASTQ = "@r1\\nACGT\\n+\\nIIII\\n@r2\\nTTGA\\n+\\n5555\\n"


class TestPipeline(unittest.TestCase):
    def test_summary(self):
        out = summarize_fastq(FASTQ)
        self.assertEqual(out["reads"], 2)
        self.assertEqual(out["ids"], ["r1", "r2"])
        self.assertAlmostEqual(out["mean_quality"], 30.0)

    def test_no_trailing_newline(self):
        out = summarize_fastq(FASTQ.rstrip("\\n"))
        self.assertEqual(out["reads"], 2)


if __name__ == "__main__":
    unittest.main()
''',
}

HIDDEN_GC_TEST = '''import unittest

from dna import gc_content


class TestGcHidden(unittest.TestCase):
    def test_basic(self):
        self.assertAlmostEqual(gc_content("GGCC"), 1.0)
        self.assertAlmostEqual(gc_content("ATAT"), 0.0)
        self.assertAlmostEqual(gc_content("ACGT"), 0.5)

    def test_lowercase(self):
        self.assertAlmostEqual(gc_content("acgt"), 0.5)

    def test_empty(self):
        self.assertEqual(gc_content(""), 0.0)


if __name__ == "__main__":
    unittest.main()
'''

# Each task: mutate the (correct) base repo, give a prompt, optional hidden test.
TASKS: dict[str, dict[str, Any]] = {
    "T1_bugfix": {
        "mutations": {"dna.py": ("return complement(seq)[::-1]", "return complement(seq)")},
        "restore_tests": True,
        "hidden": {},
        "prompt": (
            "The unit test tests/test_dna.py::TestDna::test_reverse_complement fails. "
            "The bug is in dna.py (function reverse_complement). Fix it without editing the tests, "
            "then run `python3 -m unittest discover -s tests -t .` to verify."
        ),
    },
    "T2_add_function": {
        "mutations": {},
        "restore_tests": False,
        "hidden": {"tests/test_gc_hidden.py": HIDDEN_GC_TEST},
        "prompt": (
            "In dna.py add a function `gc_content(seq: str) -> float` returning the fraction (0.0-1.0) "
            "of G and C bases in seq, case-insensitive, and 0.0 for an empty string. "
            "Also add a unit test for it in tests/test_dna.py. Run "
            "`python3 -m unittest discover -s tests -t .` to verify."
        ),
    },
    "T3_two_file_bug": {
        "mutations": {
            "fastq.py": ("read_id = lines[i][1:]", "read_id = lines[i]"),
            "quality.py": ("ord(c) - 33", "ord(c) - 64"),
        },
        "restore_tests": True,
        "hidden": {},
        "prompt": (
            "Running `python3 -m unittest discover -s tests -t .` shows failures in tests/test_pipeline.py. "
            "Find the root causes in the source files (do not edit tests) and fix them. "
            "Re-run the test suite to verify."
        ),
    },
}


def git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, timeout=60)
    return p.stdout


def build_repo(base: Path, task: dict[str, Any]) -> Path:
    repo = base / "repo"
    for rel, content in FILES.items():
        for old, new in [task["mutations"].get(rel, (None, None))]:
            if old is not None:
                assert old in content, (rel, old)
                content = content.replace(old, new)
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "bench@example.invalid")
    git(repo, "config", "user.name", "bench")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "bench base")
    return repo


def run_tests(workdir: Path) -> tuple[bool, str]:
    p = subprocess.run(TEST_CMD, cwd=str(workdir), capture_output=True, text=True, timeout=120)
    return p.returncode == 0, (p.stdout + p.stderr)[-800:]


# --------------------------------------------------------------------------- measuring client


class MeasuringClient:
    """Wraps LLMClient and records Ollama's own timing counters."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.eval_count = 0
        self.eval_ns = 0
        self.prompt_count = 0
        self.errors: list[str] = []

    def resource_status(self) -> dict[str, Any]:
        return self.inner.resource_status()

    def chat(self, model, messages, tools=None, options=None):
        resp = self.inner.chat(model=model, messages=messages, tools=tools, options=options)
        self.eval_count += int(resp.get("eval_count", 0) or 0)
        self.eval_ns += int(resp.get("eval_duration", 0) or 0)
        self.prompt_count += int(resp.get("prompt_eval_count", 0) or 0)
        return resp


def unload_model(base_url: str, model: str) -> None:
    try:
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:  # noqa: BLE001
        pass


def run_one(model: str, task_name: str, rep: int, tmp_root: Path, max_steps: int, wall_cap: int) -> dict[str, Any]:
    task = TASKS[task_name]
    base = Path(tempfile.mkdtemp(prefix="bench_", dir=str(tmp_root)))
    row: dict[str, Any] = {"model": model, "task": task_name, "rep": rep}
    try:
        repo = build_repo(base, task)
        ok0, _ = run_tests(repo)
        row["tests_fail_before"] = int(not ok0) if task_name != "T2_add_function" else 1
        wt = create_worktree(repo, f"bench-{rep}")
        wd = wt.effective_workdir
        role = get_role("developer")
        client = MeasuringClient(LLMClient())
        messages = [
            {"role": "system", "content": role.system_prompt},
            {"role": "user", "content": f"Workspace: {wd}\nRole: developer\n\nTask from Tech Lead:\n{task['prompt']}"},
        ]
        t0 = time.time()
        err = ""
        try:
            res = run_react_turn(
                client=client,
                session_id=f"bench-{task_name}-{rep}",
                role="developer",
                model=model,
                workdir=wd,
                allow_write=True,
                allow_shell=True,
                messages=messages,
                max_steps=max_steps,
                cancel_check=lambda: time.time() - t0 > wall_cap,
            )
        except Exception as exc:  # noqa: BLE001
            res = {"status": "exception", "metrics": {}}
            err = f"{type(exc).__name__}: {exc}"[:300]
        elapsed = time.time() - t0

        # Objective grading
        if task["restore_tests"]:
            subprocess.run(["git", "checkout", "HEAD", "--", "tests"], cwd=str(wd), capture_output=True)
        for rel, content in task["hidden"].items():
            (wd / rel).write_text(content, encoding="utf-8")
        passed, tail = run_tests(wd)

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        tool_errors = sum(1 for m in tool_msgs if str(m.get("content", "")).startswith("ERROR"))
        think_leak = sum(1 for m in messages if m.get("role") == "assistant" and "<think>" in str(m.get("content", "")))
        m = res.get("metrics", {})
        row.update(
            {
                "passed": int(passed),
                "status": res.get("status"),
                "steps": m.get("steps_used", 0),
                "elapsed_sec": round(elapsed, 1),
                "prompt_tokens": client.prompt_count,
                "eval_tokens": client.eval_count,
                "eval_tok_s": round(client.eval_count / (client.eval_ns / 1e9), 1) if client.eval_ns else 0.0,
                "tool_calls": len(tool_msgs),
                "tool_errors": tool_errors,
                "think_leak": think_leak,
                "error": err,
                "test_tail": "" if passed else tail,
                "summary": str(res.get("summary", ""))[:300],
            }
        )
    except Exception as exc:  # noqa: BLE001
        row.update({"passed": 0, "status": "bench_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
    finally:
        shutil.rmtree(base, ignore_errors=True)
    return row


def avg(xs: list[float]) -> float:
    return round(statistics.mean(xs), 1) if xs else 0.0


def write_summary(rows: list[dict[str, Any]], out: Path, label: str) -> None:
    lines = [
        f"# Bench summary ({label})",
        "",
        "| model | task | pass | avg steps | avg elapsed (s) | eval tok/s | tool errors | think leaks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    keys = sorted({(r["model"], r["task"]) for r in rows})
    for model, task in keys:
        rs = [r for r in rows if r["model"] == model and r["task"] == task]
        p = sum(int(r.get("passed", 0)) for r in rs)
        lines.append(
            f"| {model} | {task} | {p}/{len(rs)} | {avg([r.get('steps', 0) for r in rs])} | "
            f"{avg([r.get('elapsed_sec', 0) for r in rs])} | {avg([r.get('eval_tok_s', 0) for r in rs])} | "
            f"{sum(int(r.get('tool_errors', 0)) for r in rs)} | {sum(int(r.get('think_leak', 0)) for r in rs)} |"
        )
    lines += ["", "| model | pass rate | avg steps | avg elapsed (s) | eval tok/s |", "|---|---|---|---|---|"]
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model]
        p = sum(int(r.get("passed", 0)) for r in rs)
        lines.append(
            f"| {model} | {p}/{len(rs)} | {avg([r.get('steps', 0) for r in rs])} | "
            f"{avg([r.get('elapsed_sec', 0) for r in rs])} | {avg([r.get('eval_tok_s', 0) for r in rs])} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


CSV_FIELDS = [
    "model", "task", "rep", "passed", "status", "steps", "elapsed_sec", "prompt_tokens", "eval_tokens",
    "eval_tok_s", "tool_calls", "tool_errors", "think_leak", "error", "summary",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="qwen3-coder:30b,qwen2.5-coder:14b,deepseek-r1:14b")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--wall-cap", type=int, default=600, help="seconds per run")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-dir", default=os.environ.get("BENCH_OUT_DIR", ""))
    ap.add_argument("--tmp-dir", default=os.environ.get("BENCH_TMP_DIR", ""))
    args = ap.parse_args()

    os.umask(0o077)
    out = Path(args.out_dir or (Path.home() / "bench_results" / time.strftime("%Y%m%d-%H%M%S")))
    out.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(args.tmp_dir) if args.tmp_dir else Path(tempfile.gettempdir())
    tmp_root.mkdir(parents=True, exist_ok=True)
    client = LLMClient()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    rows: list[dict[str, Any]] = []
    prev = None
    for model in models:
        if prev:
            unload_model(client.base_url, prev)
        prev = model
        for task in tasks:
            for rep in range(1, args.reps + 1):
                row = run_one(model, task, rep, tmp_root, args.max_steps, args.wall_cap)
                rows.append(row)
                print(
                    f"[{args.label}] {model} {task} #{rep}: pass={row.get('passed')} status={row.get('status')} "
                    f"steps={row.get('steps')} {row.get('elapsed_sec')}s tok/s={row.get('eval_tok_s')} {row.get('error','')}",
                    flush=True,
                )
                with (out / "runs.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(rows)
                write_summary(rows, out, args.label)
    print(f"Results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
