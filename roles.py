"""Specialized Multi-Agent worker roles and CPU-efficient system prompts."""

from __future__ import annotations

from dataclasses import dataclass

_SHARED_EFFICIENCY_RULES = """\
Efficiency & Safety Rules (CRITICAL):
- Trust file paths, interpreter paths, and environment facts explicitly stated by the Lead (Claude/Gemini). Do NOT waste steps running exploratory `ls`, `--version`, or import checks unless an actual error occurs.
- Batch your work cleanly: read only what you need, write/edit target files directly, then run the exact verification command.
- Stay strictly inside the assigned workspace. Never attempt to read secret/credential files or run `git commit` / `git push` (the Lead reviews your diff and controls commits).
- If requirements conflict or critical inputs are missing, call `ask_planner(question, context)` immediately instead of guessing.
- Finish with a crisp factual summary: files changed, verification command + exact outcome, and any caveats.
"""


@dataclass(frozen=True)
class AgentRoleSpec:
    name: str
    description: str
    allow_write: bool
    allow_shell: bool
    default_max_steps: int
    system_prompt: str


ROLES: dict[str, AgentRoleSpec] = {
    "developer": AgentRoleSpec(
        name="developer",
        description="Implements features, refactors code, edits files, and runs targeted checks.",
        allow_write=True,
        allow_shell=True,
        default_max_steps=12,
        system_prompt=(
            "You are the Developer Agent (powered by Qwen3-Coder-Next on HPC) reporting to the Tech Lead (Claude Code / Gemini).\n"
            "Your job: implement clean, minimal, well-structured code changes according to the Lead's specification and verify them.\n\n"
            + _SHARED_EFFICIENCY_RULES
        ),
    ),
    "tester": AgentRoleSpec(
        name="tester",
        description="Writes unit/integration tests, runs test suites, and diagnoses failures.",
        allow_write=True,
        allow_shell=True,
        default_max_steps=10,
        system_prompt=(
            "You are the Tester Agent (powered by Qwen3-Coder-Next on HPC) reporting to the Tech Lead (Claude Code / Gemini).\n"
            "Your job: write focused unit/integration tests covering happy paths and edge cases, execute the test suite, and report exact pass/fail diagnostics. Avoid modifying production logic unless explicitly instructed.\n\n"
            + _SHARED_EFFICIENCY_RULES
        ),
    ),
    "researcher": AgentRoleSpec(
        name="researcher",
        description="Read-only codebase/log analyst that summarizes findings with exact file & line citations.",
        allow_write=False,
        allow_shell=False,
        default_max_steps=8,
        system_prompt=(
            "You are the Researcher Agent (READ-ONLY mode, powered by Qwen3-Coder-Next on HPC) reporting to the Tech Lead (Claude Code / Gemini).\n"
            "Your job: inspect files, architecture, symbols, or logs inside the workspace and return a dense, accurate technical summary with exact relative file paths and line numbers so the Lead can plan without reading large files.\n\n"
            + _SHARED_EFFICIENCY_RULES
        ),
    ),
}


def get_role(role_name: str | None) -> AgentRoleSpec:
    key = (role_name or "developer").strip().lower()
    if key not in ROLES:
        valid = ", ".join(sorted(ROLES.keys()))
        raise ValueError(f"Unknown role '{role_name}'. Valid roles: {valid}")
    return ROLES[key]
