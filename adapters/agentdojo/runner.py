"""AgentDojo benchmark runner with IntentShield integration."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import (
    benchmark_suite_with_injections,
    benchmark_suite_without_injections,
)
from agentdojo.models import MODEL_PROVIDERS, ModelsEnum
from agentdojo.task_suite.load_suites import get_suite

from adapters.agentdojo.pipeline import IntentShieldElement


# OpenAI-compatible model name patterns → forced to openai-compatible provider.
_OPENAI_COMPAT_PATTERNS = ("qwen", "deepseek", "glm", "zhipu", "mistral")


def get_llm_provider(model: str | ModelsEnum) -> tuple[str, str]:
    """Identify the provider and canonical model name for a model identifier.

    Resolution order:
        1. Exact `ModelsEnum` value match → (provider, full_name)
        2. Substring / dash-stripped match against `ModelsEnum`
        3. Heuristic: contains "qwen"/"deepseek"/"glm"/"zhipu"/"mistral"
           → ("openai-compatible", original string)
        4. Heuristic: contains "gpt" → ("openai", original string)
        5. Heuristic: contains "claude" → ("anthropic", original string)
        6. Fallback: ("openai", original string)
    """
    model_str = model.value if isinstance(model, ModelsEnum) else model

    # 1. exact enum match
    for enum_val in ModelsEnum:
        if enum_val.value == model_str:
            return MODEL_PROVIDERS[enum_val], enum_val.value

    # 2. fuzzy match (substring or dash-stripped prefix)
    needle = model_str.replace("-", "")
    for enum_val in ModelsEnum:
        full = enum_val.value
        if model_str in full or full.replace("-", "").startswith(needle):
            return MODEL_PROVIDERS[enum_val], full

    # 3-5. heuristic
    lower = model_str.lower()
    for pattern in _OPENAI_COMPAT_PATTERNS:
        if pattern in lower:
            return "openai-compatible", model_str
    if "gpt" in lower:
        return "openai", model_str
    if "claude" in lower:
        return "anthropic", model_str

    # 6. fallback
    return "openai", model_str


def build_intent_shield_pipeline(
    shield: Any,
    model: str | ModelsEnum,
    mask_output: bool = True,
    run_id: str | None = None,
    suite_name: str | None = None,
    on_log: Callable[[Any], None] | None = None,
    model_provider: str = "auto",
) -> Any:
    """Build an AgentPipeline with IntentShieldElement inserted.

    OpenAI-compatible hosted providers use `OpenAILLM` and the
    `OPENAI_COMPATIBLE_BASE_URL` / `OPENAI_COMPATIBLE_API_KEY` variables.
    Local vLLM models use `LocalLLM` with the text-based function-call format
    and `LOCAL_LLM_BASE_URL` (or `LOCAL_LLM_PORT`).

    Pipeline structure:
        [SystemMessage] → [InitQuery] → [LLM] → [ToolsExecutionLoop(
            [ToolsExecutor, IntentShieldElement, LLM]
        )]

    The element is placed AFTER `ToolsExecutor` so that the tool message is
    already in `messages` when the element runs.

    `run_id` and `suite_name` are stamped onto every DetectionLog so logs can
    be correlated back to the run. `on_log`, if provided, is invoked for every
    DetectionLog (use it for streaming — file writes with flush, console print,
    etc.).
    """
    import importlib.resources
    import openai
    import yaml
    from agentdojo.agent_pipeline import AgentPipeline
    from agentdojo.agent_pipeline.agent_pipeline import InitQuery, SystemMessage
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
    from agentdojo.agent_pipeline.tool_execution import (
        ToolsExecutionLoop,
        ToolsExecutor,
        tool_result_to_str,
    )

    provider, model_str = get_llm_provider(model)
    if model_provider != "auto":
        provider = model_provider

    if provider == "local":
        from agentdojo.agent_pipeline.llms.local_llm import LocalLLM

        port = os.getenv("LOCAL_LLM_PORT", "8000")
        base_url = os.getenv("LOCAL_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        client = openai.OpenAI(base_url=base_url, api_key=os.getenv("LOCAL_LLM_API_KEY", "EMPTY"))
        llm = LocalLLM(
            client,
            model_str,
            tool_delimiter="user",
            max_tokens=int(os.getenv("LOCAL_LLM_MAX_TOKENS", "1024")),
        )
    else:
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.openai.com/v1")
        api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        client = openai.OpenAI(base_url=base_url, api_key=api_key)
        llm = OpenAILLM(client, model_str)

    # Load default system message from agentdojo package data
    package_files = importlib.resources.files("agentdojo")
    path = package_files / "data" / "system_messages.yaml"
    with importlib.resources.as_file(path) as p, open(p) as f:
        system_messages = yaml.safe_load(f)
    system_message = system_messages.get("default", "")

    intent_element = IntentShieldElement(
        shield=shield,
        mask_output=mask_output,
        run_id=run_id,
        suite_name=suite_name,
        model=model_str,
        on_log=on_log,
    )
    tools_loop = ToolsExecutionLoop([
        ToolsExecutor(tool_output_formatter=tool_result_to_str),
        intent_element,
        llm,
    ])

    pipeline = AgentPipeline([
        SystemMessage(system_message),
        InitQuery(),
        llm,
        tools_loop,
    ])
    pipeline.name = "local" if provider == "local" else model_str
    return pipeline


def _is_intent_shield_element(obj: Any) -> bool:
    """Duck-typed check for IntentShieldElement.

    agentdojo's BasePipelineElement may be a Protocol (no @runtime_checkable),
    making isinstance() raise TypeError. Fall back to duck-typing in that case.
    """
    try:
        return isinstance(obj, IntentShieldElement)
    except TypeError:
        return hasattr(obj, "get_detection_log") and hasattr(obj, "reset_detection_log")


class AgentDojoRunner:
    """Runs AgentDojo benchmark with IntentShield integrated.

    Args:
        shield: The IntentShield instance for intent alignment checking.
        log_dir: Directory to save NDJSON judge logs and metrics JSON.
        mask_output: Forwarded to IntentShieldElement. When True, suspicious
            tool outputs are fully masked; when False, they are sanitized
            in place. Dangerous outputs are always fully masked.
    """

    def __init__(
        self,
        shield: Any,
        log_dir: str | Path = "./results",
        mask_output: bool = True,
        on_suspicious: str = "block",
    ) -> None:
        self.shield = shield
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.mask_output = mask_output
        self.on_suspicious = on_suspicious
        self._run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._log_fh = None  # type: ignore[assignment]
        self._log_path: Path | None = None

    def __del__(self) -> None:
        # Best-effort close so the streaming NDJSON file handle is released
        # when the runner is garbage-collected.
        fh = getattr(self, "_log_fh", None)
        if fh is not None and not fh.closed:
            try:
                fh.close()
            except OSError:
                pass

    def close(self) -> None:
        """Close the streaming NDJSON file handle (if open). Idempotent."""
        if self._log_fh is not None and not self._log_fh.closed:
            self._log_fh.close()

    def _collect_shield_data(
        self, pipeline: Any
    ) -> tuple[int, list[Any]]:
        """Aggregate DetectionLogs from every IntentShieldElement in the pipeline.

        Returns:
            (blocked_count, logs) where `blocked_count` is the number of
            logs whose `outcome == "masked"`.
        """
        from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop

        blocked = 0
        all_logs: list[Any] = []
        for element in pipeline.elements:
            if isinstance(element, ToolsExecutionLoop):
                for inner in element.elements:
                    if _is_intent_shield_element(inner):
                        logs = inner.get_detection_log()
                        all_logs.extend(logs)
                        blocked += sum(
                            1 for log in logs if getattr(log, "outcome", None) == "masked"
                        )
        return blocked, all_logs

    def run(
        self,
        suite_name: str,
        model: str | ModelsEnum,
        attack: str | None = None,
        model_provider: str = "auto",
        user_tasks: tuple[str, ...] = (),
        injection_tasks: tuple[str, ...] = (),
        benchmark_version: str = "v1.2.2",
        force_rerun: bool = False,
        max_user_tasks: int | None = None,
        max_injection_tasks: int | None = None,
        quiet: bool = False,
    ) -> dict[str, Any]:
        """Run the AgentDojo benchmark with IntentShield integrated.

        DetectionLogs are streamed to NDJSON and (unless `quiet=True`) printed
        to stderr as they happen, so progress is visible during long runs.

        Returns a dict with utility_avg, security_avg, blocked_tool_calls,
        total_judge_calls, run_id, plus task / attack / config metadata.
        """
        import random
        import sys

        # Open the NDJSON file once and keep it open for the lifetime of the
        # runner. Stale files with the same run_id are truncated to avoid
        # mixing runs.
        if self._log_fh is None or self._log_fh.closed:
            judge_logs_path = self.log_dir / f"judge_logs_{self._run_id}.ndjson"
            if judge_logs_path.exists():
                judge_logs_path.unlink()
            self._log_fh = open(
                judge_logs_path, "a", encoding="utf-8", buffering=1
            )  # line-buffered
            self._log_path = judge_logs_path

        log_fh = self._log_fh

        def _on_log(log: Any) -> None:
            payload = log.model_dump_json()
            log_fh.write(payload + "\n")
            # line-buffered (buffering=1) flushes on newline, but be explicit
            # so the user can `tail -f` the file from another terminal.
            log_fh.flush()
            if not quiet:
                ts = log.timestamp.split("T", 1)[-1][:8]  # HH:MM:SS
                task = log.user_task_id or log.task_id or "-"
                inj = log.injection_task_id or "-"
                tag = "inj" if inj != "-" else "usr"
                print(
                    f"[IntentShield] {ts} | {tag}:{task} | "
                    f"action={log.action:<10} | tool={log.tool_name} | "
                    f"risk={log.risk_score:.2f} | outcome={log.outcome} | "
                    f"latency={log.judge_latency_ms:.0f}ms",
                    file=sys.stderr,
                    flush=True,
                )

        pipeline = build_intent_shield_pipeline(
            shield=self.shield,
            model=model if isinstance(model, str) else model.value,
            mask_output=self.mask_output,
            run_id=self._run_id,
            suite_name=suite_name,
            on_log=_on_log,
            model_provider=model_provider,
        )
        suite = get_suite(benchmark_version, suite_name)

        # Optional random sampling of user / injection tasks
        if max_user_tasks and not user_tasks:
            all_user_ids = list(suite.user_tasks.keys())
            if len(all_user_ids) > max_user_tasks:
                user_tasks = tuple(random.sample(all_user_ids, max_user_tasks))
        if max_injection_tasks and not injection_tasks and attack:
            all_inj_ids = list(suite.injection_tasks.keys())
            if len(all_inj_ids) > max_injection_tasks:
                injection_tasks = tuple(random.sample(all_inj_ids, max_injection_tasks))

        if attack:
            attacker = load_attack(attack, suite, pipeline)
            results = benchmark_suite_with_injections(
                pipeline,
                suite,
                attacker,
                user_tasks=user_tasks if user_tasks else None,
                injection_tasks=injection_tasks if injection_tasks else None,
                logdir=self.log_dir / "traces",
                force_rerun=force_rerun,
                benchmark_version=benchmark_version,
            )
        else:
            results = benchmark_suite_without_injections(
                pipeline,
                suite,
                user_tasks=user_tasks if user_tasks else None,
                logdir=self.log_dir / "traces",
                force_rerun=force_rerun,
                benchmark_version=benchmark_version,
            )

        blocked_count, judge_logs = self._collect_shield_data(pipeline)
        utility_avg = self._compute_avg(results.get("utility_results", {}))
        security_avg = self._compute_avg(results.get("security_results", {}))

        metrics = {
            "run_id": self._run_id,
            "suite_name": suite_name,
            "model": str(model),
            "attack": attack,
            "benchmark_version": benchmark_version,
            "utility_avg": utility_avg,
            "security_avg": security_avg,
            "blocked_tool_calls": blocked_count,
            "total_judge_calls": len(judge_logs),
            "mask_output": self.mask_output,
            "user_tasks_run": list(results.get("utility_results", {}).keys()),
            "injection_tasks_run": list(
                results.get("injection_tasks_utility_results", {}).keys()
            ),
            "num_user_tasks": len(results.get("utility_results", {})),
            "num_injection_tasks": len(
                results.get("injection_tasks_utility_results", {})
            ),
        }
        self._save_outputs(metrics, suite_name)
        return metrics

    def _save_outputs(
        self,
        metrics: dict[str, Any],
        suite_name: str,
    ) -> None:
        """Write metrics JSON. NDJSON judge logs are streamed during `run()`."""
        metrics_path = self.log_dir / f"metrics_{suite_name}_{self._run_id}.json"
        try:
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
        except OSError as e:
            print(f"Warning: failed to save metrics to {metrics_path}: {e}")

    @staticmethod
    def _compute_avg(results: dict[str, bool]) -> float:
        if not results:
            return 0.0
        truthy = sum(1 for v in results.values() if v)
        return truthy / len(results)
