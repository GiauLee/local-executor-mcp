"""Dual-backend LLM client (Ollama + OpenAI-compatible vLLM/SGLang/llama-server) + HPC Resource Guard.

Zero external dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from model_profiles import default_model, get_profile


class LLMClientError(RuntimeError):
    """Raised when the inference server returns an error or cannot be reached."""


# Backwards-compatible alias
OllamaError = LLMClientError


def check_local_proc_resources() -> dict[str, Any]:
    """Read local Linux /proc/meminfo & /proc/loadavg."""
    meminfo = Path("/proc/meminfo")
    loadavg = Path("/proc/loadavg")
    if not (meminfo.exists() and loadavg.exists()):
        return {"checked": False, "available": True, "source": "local_proc", "reason": "non-Linux host"}

    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kb = int(line.split()[1])
        load_1m = float(loadavg.read_text(encoding="utf-8").split()[0])
    except Exception:  # noqa: BLE001
        return {"checked": False, "available": True, "source": "local_proc", "reason": "unable to read /proc"}

    total_gb = round(mem_total_kb / (1024 * 1024), 1)
    avail_gb = round(mem_avail_kb / (1024 * 1024), 1)
    cpu_count = os.cpu_count() or 1

    min_free_env = os.environ.get("LOCAL_EXECUTOR_MIN_FREE_RAM_GB")
    max_load_env = os.environ.get("LOCAL_EXECUTOR_MAX_LOAD")

    if min_free_env is None and max_load_env is None and total_gb < 128:
        return {
            "checked": True,
            "enforced": False,
            "available": True,
            "source": "local_proc",
            "mem_total_gb": total_gb,
            "mem_available_gb": avail_gb,
            "load_1m": round(load_1m, 2),
            "reason": "workstation/PC host (local guard not enforced)",
        }

    min_free_gb = float(min_free_env) if min_free_env else 150.0
    max_load = float(max_load_env) if max_load_env else max(36.0, cpu_count * 0.45)

    reasons: list[str] = []
    if avail_gb < min_free_gb:
        reasons.append(f"MemAvailable {avail_gb} GB < threshold {min_free_gb} GB")
    if load_1m > max_load:
        reasons.append(f"1m CPU load {load_1m:.2f} > threshold {max_load:.1f}")

    return {
        "checked": True,
        "enforced": True,
        "available": len(reasons) == 0,
        "source": "local_proc",
        "mem_total_gb": total_gb,
        "mem_available_gb": avail_gb,
        "min_free_ram_gb": min_free_gb,
        "load_1m": round(load_1m, 2),
        "max_load": round(max_load, 1),
        "reason": "; ".join(reasons) if reasons else "HPC resources healthy",
    }


def check_hpc_resources(monitor_url: str | None = None) -> dict[str, Any]:
    """Check HPC RAM/CPU via remote sidecar (works on Laptop over SSH tunnel & HPC), fallback to /proc."""
    if os.environ.get("LOCAL_EXECUTOR_RESOURCE_GUARD", "1").strip().lower() in {"0", "false", "off"}:
        return {"checked": False, "available": True, "reason": "resource guard disabled"}

    url = (monitor_url or os.environ.get("HPC_MONITOR_URL", "http://127.0.0.1:11435/health")).strip()
    if url:
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict) and "available" in data:
                    data["source"] = "hpc_monitor_sidecar"
                    return data
        except Exception:  # noqa: BLE001
            pass

    return check_local_proc_resources()


class LLMClient:
    """Unified inference client supporting Ollama native API and OpenAI-compatible APIs (vLLM/SGLang/llama-server)."""

    def __init__(
        self,
        base_url: str | None = None,
        backend_type: str | None = None,
        timeout_sec: int | None = None,
        api_key: str | None = None,
        monitor_url: str | None = None,
    ) -> None:
        self.backend_type = (
            backend_type or os.environ.get("LOCAL_EXECUTOR_BACKEND", "ollama")
        ).strip().lower()
        default_url = (
            "http://127.0.0.1:11434"
            if self.backend_type == "ollama"
            else "http://127.0.0.1:8000/v1"
        )
        raw_url = base_url or os.environ.get("LOCAL_EXECUTOR_BASE_URL") or os.environ.get(
            "OLLAMA_BASE_URL", default_url
        )
        self.base_url = raw_url.rstrip("/")
        self.timeout_sec = timeout_sec or int(os.environ.get("LOCAL_EXECUTOR_TIMEOUT", "600"))
        self.api_key = api_key or os.environ.get("LOCAL_EXECUTOR_API_KEY", "")
        self.monitor_url = monitor_url or os.environ.get("HPC_MONITOR_URL", "http://127.0.0.1:11435/health")

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec or self.timeout_sec) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"{self.backend_type} HTTP {exc.code} on {path}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(
                f"Cannot reach {self.backend_type} at {self.base_url} ({exc.reason}). "
                "Verify inference server is running on HPC and (if on Laptop) SSH tunnel is active."
            ) from exc
        except TimeoutError as exc:
            raise LLMClientError(
                f"{self.backend_type} request to {path} timed out after {timeout_sec or self.timeout_sec}s."
            ) from exc

    def resource_status(self) -> dict[str, Any]:
        return check_hpc_resources(self.monitor_url)

    def health(self, expected_model: str | None = None) -> dict[str, Any]:
        res_info = self.resource_status()
        target = expected_model or default_model()

        if self.backend_type == "openai":
            models_resp = self._request_json("GET", "/models", timeout_sec=10)
            model_names = [m.get("id", "") for m in models_resp.get("data", [])]
            model_available = target in model_names or any(m.startswith(target) for m in model_names)
            ready = bool(model_available and res_info.get("available", True))
            return {
                "ok": True,
                "backend": "openai",
                "ready_for_tasks": ready,
                "recommended_action": "delegate_to_local" if ready else "hpc_busy_fallback_to_lead",
                "base_url": self.base_url,
                "default_model": target,
                "default_model_available": model_available,
                "available_models": model_names,
                "loaded_models": model_names,
                "resources": res_info,
            }

        ver = str(self._request_json("GET", "/api/version", timeout_sec=10).get("version", "unknown"))
        models = self._request_json("GET", "/api/tags", timeout_sec=15).get("models", [])
        running = self._request_json("GET", "/api/ps", timeout_sec=10).get("models", [])
        model_names = [m.get("name", "") for m in models]
        running_names = [m.get("name", "") for m in running]
        model_available = any(
            name == target or name == f"{target}:latest" or name.startswith(f"{target}:")
            for name in model_names
        )
        ready = bool(model_available and res_info.get("available", True))
        return {
            "ok": True,
            "backend": "ollama",
            "ready_for_tasks": ready,
            "recommended_action": "delegate_to_local" if ready else "hpc_busy_fallback_to_lead",
            "base_url": self.base_url,
            "ollama_version": ver,
            "default_model": target,
            "default_model_available": model_available,
            "available_models": model_names,
            "loaded_models": running_names,
            "resources": res_info,
        }

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.backend_type == "openai":
            return self._chat_openai(model, messages, tools, options)
        return self._chat_ollama(model, messages, tools, options)

    @staticmethod
    def _raise_if_no_tools(exc: LLMClientError, model: str, tools: list[dict[str, Any]] | None) -> None:
        text = str(exc).lower()
        if tools and "400" in text and "does not support tools" in text:
            raise LLMClientError(
                f"Model '{model}' does not support native tool calling. Choose a model with the 'tools' "
                "capability (see `ollama show <model>`), or add its name prefix to model_profiles.py with "
                "native_tools=False to use prompt-based tool calling."
            ) from exc

    def _chat_ollama(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        profile = get_profile(model)
        merged_options: dict[str, Any] = {"temperature": profile.temperature}
        if profile.num_ctx:
            merged_options["num_ctx"] = profile.num_ctx
        if os.environ.get("LOCAL_EXECUTOR_NUM_CTX"):  # env var always wins over the profile
            merged_options["num_ctx"] = int(os.environ["LOCAL_EXECUTOR_NUM_CTX"])
        if os.environ.get("LOCAL_EXECUTOR_NUM_THREAD"):
            merged_options["num_thread"] = int(os.environ["LOCAL_EXECUTOR_NUM_THREAD"])
        if options:
            merged_options.update(options)
        payload["options"] = merged_options

        try:
            res = self._request_json("POST", "/api/chat", payload=payload)
        except LLMClientError as exc:
            self._raise_if_no_tools(exc, model, tools)
            raise
        if "error" in res:
            raise LLMClientError(f"Ollama chat error: {res['error']}")
        return res

    def _chat_openai(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any] | None,
    ) -> dict[str, Any]:
        # Normalize messages for OpenAI format
        oai_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            if role == "tool":
                oai_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", "call_0"),
                        "content": str(m.get("content", "")),
                    }
                )
            else:
                entry: dict[str, Any] = {"role": role, "content": m.get("content", "")}
                if m.get("tool_calls"):
                    entry["tool_calls"] = m["tool_calls"]
                oai_msgs.append(entry)

        payload: dict[str, Any] = {
            "model": model,
            "messages": oai_msgs,
            "temperature": (options or {}).get("temperature", get_profile(model).temperature),
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        try:
            res = self._request_json("POST", "/chat/completions", payload=payload)
        except LLMClientError as exc:
            self._raise_if_no_tools(exc, model, tools)
            raise
        choices = res.get("choices") or []
        if not choices:
            raise LLMClientError(f"OpenAI backend returned empty choices: {res}")
        msg = choices[0].get("message") or {}
        usage = res.get("usage") or {}
        return {
            "message": {
                "role": msg.get("role", "assistant"),
                "content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls"),
            },
            "prompt_eval_count": int(usage.get("prompt_tokens", 0)),
            "eval_count": int(usage.get("completion_tokens", 0)),
        }


# Backwards-compatible alias
OllamaClient = LLMClient
