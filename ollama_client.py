"""Backwards-compatible shim exporting LLMClient as OllamaClient."""

from llm_client import (  # noqa: F401
    LLMClient,
    LLMClientError,
    OllamaClient,
    OllamaError,
    check_hpc_resources,
    check_local_proc_resources as check_host_resources,
)
