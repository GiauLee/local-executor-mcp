"""Per-model tuning profiles and per-role model resolution.

Profiles are matched by model-name prefix. Unknown models keep the legacy behaviour
(temperature 0.1, server-side default context, native tool calling).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    temperature: float = 0.1
    num_ctx: int | None = None
    reasoning: bool = False
    native_tools: bool = True


# Longest prefix wins.
_PROFILES: dict[str, ModelProfile] = {
    "deepseek-r1": ModelProfile(temperature=0.6, reasoning=True),
    "qwen3-coder": ModelProfile(temperature=0.1),
    "qwen2.5-coder": ModelProfile(temperature=0.2),
    "deepseek-coder-v2": ModelProfile(native_tools=False),
}

_DEFAULT = ModelProfile()


def get_profile(model: str | None) -> ModelProfile:
    name = (model or "").strip().lower()
    best = ""
    for prefix in _PROFILES:
        if name.startswith(prefix) and len(prefix) > len(best):
            best = prefix
    profile = _PROFILES.get(best, _DEFAULT)
    raw_temp = os.environ.get("LOCAL_EXECUTOR_TEMPERATURE")
    if raw_temp:
        try:
            profile = ModelProfile(
                temperature=float(raw_temp),
                num_ctx=profile.num_ctx,
                reasoning=profile.reasoning,
                native_tools=profile.native_tools,
            )
        except ValueError:
            pass
    return profile


def default_model() -> str:
    return os.environ.get("LOCAL_EXECUTOR_MODEL", "qwen3-coder-next-hpc")


def resolve_model(role: str | None, explicit: str | None = None) -> str:
    """Priority: explicit argument > LOCAL_EXECUTOR_MODEL_<ROLE> > LOCAL_EXECUTOR_MODEL."""
    if explicit:
        return explicit
    key = (role or "").strip().upper()
    if key:
        per_role = os.environ.get(f"LOCAL_EXECUTOR_MODEL_{key}")
        if per_role:
            return per_role
    return default_model()


def role_model_map(roles: list[str]) -> dict[str, str]:
    return {r: resolve_model(r) for r in roles}
