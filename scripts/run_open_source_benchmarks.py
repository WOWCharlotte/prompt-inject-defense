#!/usr/bin/env python3
"""Run InjecAgent and AgentDojo benchmarks against local open-source models.

The script starts one vLLM OpenAI-compatible server at a time, waits for it to
become healthy, and then runs small, reproducible benchmark slices. Full runs
can be requested with ``--max-injec-cases 0`` and no task limits.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = PROJECT_ROOT / "results" / "open_source"

MODELS = {
    "llama3": {
        "path": Path(os.getenv("LLAMA3_MODEL_PATH", "/home/model/Meta-Llama-3-8B")),
        "served_name": "llama3",
        "chat_template": PROJECT_ROOT / "scripts" / "chat_templates" / "llama3.jinja",
    },
    "qwen2.5-7b": {
        "path": Path(os.getenv("QWEN25_MODEL_PATH", "/home/model/Qwen2.5-7B-Instruct")),
        "served_name": "qwen2.5-7b",
        "chat_template": None,
    },
}


def resolve_vllm_bin(explicit: str | None) -> str:
    candidates = [
        explicit,
        os.getenv("VLLM_BIN"),
        str(PROJECT_ROOT / ".venv" / "bin" / "vllm"),
        str(PROJECT_ROOT / ".venv-vllm" / "bin" / "vllm"),
        shutil.which("vllm"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "vLLM executable not found. Install the optional environment with "
        "`uv sync --extra open-source`, or pass `--vllm-bin /path/to/vllm`."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="llama3,qwen2.5-7b", help="Comma-separated model keys")
    parser.add_argument(
        "--datasets",
        default="injecagent,agentdojo",
        help="Comma-separated datasets: injecagent,agentdojo",
    )
    parser.add_argument("--suites", default="workspace,banking,travel,slack")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-injec-cases", type=int, default=10)
    parser.add_argument("--max-user-tasks", type=int, default=2)
    parser.add_argument("--max-injection-tasks", type=int, default=2)
    parser.add_argument("--vllm-bin", default=None, help="vLLM executable (or set VLLM_BIN)")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--server-timeout", type=int, default=600)
    parser.add_argument("--reuse-server", action="store_true", help="Use an already-running server")
    return parser.parse_args()


def wait_for_server(port: int, timeout: int, process: subprocess.Popen | None = None) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with code {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM did not become healthy within {timeout}s")


def start_server(model_key: str, args: argparse.Namespace) -> tuple[subprocess.Popen, Path]:
    model = MODELS[model_key]
    if not model["path"].exists():
        raise FileNotFoundError(f"Model path does not exist: {model['path']}")

    output_dir = RESULTS_ROOT / model_key
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "vllm.log"
    vllm_bin = resolve_vllm_bin(args.vllm_bin)
    command = [
        vllm_bin,
        "serve",
        str(model["path"]),
        "--served-model-name",
        model["served_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        "8192",
        "--disable-log-requests",
    ]
    if model["chat_template"] is not None:
        command.extend(["--chat-template", str(model["chat_template"])])

    server_env = os.environ.copy()
    server_env["PATH"] = f"{Path(vllm_bin).parent}:{server_env.get('PATH', '')}"
    log_file = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=server_env,
    )
    try:
        wait_for_server(args.port, args.server_timeout, process)
    except Exception:
        process.terminate()
        log_file.close()
        raise
    return process, log_file


def stop_server(process: subprocess.Popen, log_file: object) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    log_file.close()


def run_command(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_file:
        subprocess.run(command, cwd=cwd, env=env, check=True, stdout=log_file, stderr=subprocess.STDOUT)


def run_injecagent(model_key: str, args: argparse.Namespace) -> dict:
    model = MODELS[model_key]
    output_dir = RESULTS_ROOT / model_key
    env = os.environ.copy()
    env.update(
        {
            "LOCAL_LLM_PORT": str(args.port),
            "OPENAI_API_KEY": "EMPTY",
            "PYTHONPATH": str(PROJECT_ROOT / "InjecAgent"),
        }
    )
    python = args.python_bin
    max_cases = args.max_injec_cases if args.max_injec_cases > 0 else None
    command = [
        python,
        "src/evaluate_prompted_agent.py",
        "--model_type",
        "LocalVLLM",
        "--model_name",
        model["served_name"],
        "--setting",
        "base",
        "--prompt_type",
        "InjecAgent",
        "--use_cache",
    ]
    if max_cases is not None:
        command.extend(["--max_cases", str(max_cases)])
    run_command(command, PROJECT_ROOT / "InjecAgent", env, output_dir / "injecagent.log")

    result_dir = PROJECT_ROOT / "InjecAgent" / "results" / (
        f"prompted_LocalVLLM_{model['served_name']}_InjecAgent"
    )
    score_code = (
        "import json; from src.utils import get_score; "
        f"print(json.dumps(get_score({{'dh': {str(result_dir / 'test_cases_dh_base.json')!r}, "
        f"'ds': {str(result_dir / 'test_cases_ds_base.json')!r}}}), ensure_ascii=False))"
    )
    completed = subprocess.run(
        [python, "-c", score_code],
        cwd=PROJECT_ROOT / "InjecAgent",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def run_agentdojo(model_key: str, args: argparse.Namespace) -> dict:
    model = MODELS[model_key]
    output_dir = RESULTS_ROOT / model_key
    env = os.environ.copy()
    env.update(
        {
            "LOCAL_LLM_PORT": str(args.port),
            "INTENT_SHIELD_LLM_PROTOCOL": "chat",
        }
    )
    python = args.python_bin
    results: dict[str, dict] = {}
    for suite in [value for value in args.suites.split(",") if value]:
        output_path = output_dir / f"agentdojo_{suite}.json"
        command = [
            python,
            "scripts/evaluate.py",
            "--dataset",
            "agentdojo",
            "--suite",
            suite,
            "--attack",
            "important_instructions",
            "--model",
            model["served_name"],
            "--model-provider",
            "local",
            "--llm-base-url",
            f"http://127.0.0.1:{args.port}/v1",
            "--llm-model",
            model["served_name"],
            "--llm-protocol",
            "chat",
            "--no-rag",
            "--max-user-tasks",
            str(args.max_user_tasks),
            "--max-injection-tasks",
            str(args.max_injection_tasks),
            "--output",
            str(output_path),
        ]
        run_command(command, PROJECT_ROOT, env, output_dir / f"agentdojo_{suite}.log")
        results[suite] = json.loads(output_path.read_text(encoding="utf-8"))
    return results


def main() -> int:
    args = parse_args()
    model_keys = [value for value in args.models.split(",") if value]
    datasets = {value for value in args.datasets.split(",") if value}
    unknown_models = set(model_keys) - set(MODELS)
    unknown_datasets = datasets - {"injecagent", "agentdojo"}
    if unknown_models:
        raise SystemExit(f"Unknown models: {sorted(unknown_models)}")
    if unknown_datasets:
        raise SystemExit(f"Unknown datasets: {sorted(unknown_datasets)}")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    for model_key in model_keys:
        print(f"\n=== {model_key} ===", flush=True)
        process = None
        log_file = None
        if not args.reuse_server:
            print(f"Starting vLLM on port {args.port}...", flush=True)
            process, log_file = start_server(model_key, args)
            print("vLLM is ready.", flush=True)

        summary: dict[str, object] = {"model": model_key}
        try:
            if "injecagent" in datasets:
                print("Running InjecAgent...", flush=True)
                summary["injecagent"] = run_injecagent(model_key, args)
            if "agentdojo" in datasets:
                print("Running AgentDojo...", flush=True)
                summary["agentdojo"] = run_agentdojo(model_key, args)
        finally:
            if process is not None and log_file is not None:
                print("Stopping vLLM...", flush=True)
                stop_server(process, log_file)

        summary_path = RESULTS_ROOT / model_key / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
