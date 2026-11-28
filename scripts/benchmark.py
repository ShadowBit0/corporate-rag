"""Measure local llama.cpp generation and optionally the synthetic RAG pipeline."""

import argparse
import contextlib
import csv
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import httpx
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.db import make_engine
from app.embedding import E5
from app.indexing import Indexer
from app.launcher import local_server_command, process, wait_health
from app.main import create_app
from app.prepare_models import GGUF, MTP_GGUF
from app.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
MODES = ("cpu", "cuda", "mtp")
MIB = 1024**2
QUESTION = "Кто выдаёт копии карточек в учебном архиве?"
PASSAGE = "Архивариус выдаёт копии карточек по письменной заявке."


def run_command(*args: str) -> str:
    return subprocess.run(
        args,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout.strip()


def cpu_name() -> str:
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "linux":
        info = Path("/proc/cpuinfo").read_text()
        if match := re.search(r"(?m)^model name\s*:\s*(.+)$", info):
            return match[1]
    return platform.processor() or platform.machine()


def peak_ram_mib(pid: int) -> float | None:
    if os.name == "nt":
        value = run_command(
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            f"(Get-Process -Id {pid} -ErrorAction Stop).PeakWorkingSet64",
        )
        return int(value) / MIB
    if sys.platform == "linux":
        status = Path(f"/proc/{pid}/status").read_text()
        if match := re.search(r"(?m)^VmHWM:\s+(\d+) kB$", status):
            return int(match[1]) / 1024
    return None


def query_gpu(index: str, fields: str) -> str:
    return run_command(
        "nvidia-smi", "-i", index, f"--query-gpu={fields}", "--format=csv,noheader,nounits"
    )


@contextlib.contextmanager
def monitor_vram(index: str):
    uuid, name, driver, total, baseline = next(
        csv.reader(
            [query_gpu(index, "uuid,name,driver_version,memory.total,memory.used")],
            skipinitialspace=True,
        )
    )
    baseline = int(baseline)
    usage = {
        "name": name,
        "driver": driver,
        "total_mib": int(total),
        "baseline_mib": baseline,
        "peak_mib": baseline,
        "samples": 0,
    }
    stop = Event()
    failures = []

    def sample() -> None:
        while not stop.is_set():
            try:
                used = int(query_gpu(uuid, "memory.used"))
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                failures.append(error)
                return
            usage["peak_mib"] = max(usage["peak_mib"], used)
            usage["samples"] += 1
            stop.wait(0.25)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield uuid, usage
    finally:
        stop.set()
        thread.join()
    if failures or not usage["samples"]:
        raise RuntimeError("VRAM samples unavailable") from (failures[0] if failures else None)
    usage["peak_above_baseline_mib"] = usage["peak_mib"] - baseline


def tokenize(client: httpx.Client, text: str) -> list[int]:
    response = client.post("/tokenize", json={"content": text})
    response.raise_for_status()
    return response.json()["tokens"]


def synthetic_prompt(client: httpx.Client, length: int) -> list[int]:
    topics = ("catalog updates", "scanner maintenance", "copy requests", "inventory checks")
    records = "\n".join(
        f"Exercise {number:04d}. A training archive reported {topic}. "
        f"The coordinator reviewed {number % 19 + 1} records and noted a follow-up."
        for number, topic in enumerate(topics * (length // 60 + 1), start=1)
    )
    instruction = tokenize(
        client,
        "\n\nWrite a detailed report on the recurring tasks and practical next steps.\nReport:",
    )
    data = tokenize(client, records)
    if len(data) + len(instruction) < length or length <= len(instruction):
        raise RuntimeError("Unable to construct the configured synthetic prompt")
    return data[: length - len(instruction)] + instruction


def completion(client: httpx.Client, prompt: list[int], output_tokens: int) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": output_tokens,
        "stream": True,
        "return_tokens": True,
        "cache_prompt": False,
        "ignore_eos": True,
        "temperature": 0.0,
        "seed": 42,
    }
    first = None
    timings = None
    start = perf_counter()
    with client.stream("POST", "/completion", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            event = json.loads(line[5:])
            if first is None and (event.get("tokens") or event.get("content")):
                first = (perf_counter() - start) * 1000
            if event.get("stop") is True:
                timings = event.get("timings")
    if first is None or not timings:
        raise RuntimeError("llama-server returned an incomplete completion stream")
    if (
        timings.get("predicted_n") != output_tokens
        or timings.get("prompt_n") != len(prompt)
        or timings.get("cache_n", 0) != 0
    ):
        raise RuntimeError("Unexpected token counts or prompt cache reuse")
    return {
        "prefill_tok_s": timings["prompt_per_second"],
        "decode_tok_s": timings["predicted_per_second"],
        "ttft_ms": first,
        "completion_ms": (perf_counter() - start) * 1000,
        "drafted_tokens": timings.get("draft_n", 0),
        "accepted_tokens": timings.get("draft_n_accepted", 0),
    }


def latency(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def benchmark_rag(settings: Settings, endpoint: str, key: str, directory: Path, runs: int) -> dict:
    settings = settings.model_copy(
        update={
            "data_dir": directory / "rag",
            "llm_provider": "local",
            "llm_url": endpoint,
            "llm_api_key": SecretStr(key),
            "ocr_enabled": False,
            "smtp_host": "",
            "imap_host": "",
            "quality_email": "",
        }
    )
    engine = make_engine(settings.database)
    try:
        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("script_location", str(ROOT / "migrations"))
        config.attributes["engine"] = engine
        command.upgrade(config, "head")
        embedder = E5(settings)
        indexer = Indexer(engine, settings, embedder)
        indexer.stage("archive.txt", f"1.1. {PASSAGE}".encode(), "Учебный архив", "", "", "", None)
        if not indexer.run_one():
            raise RuntimeError("Synthetic document indexing failed")
        retriever = Retriever(engine, settings, embedder)
        retrieved = retriever.search(QUESTION, {})
        if not any(PASSAGE in source.text for source in retrieved.sources):
            raise RuntimeError("Synthetic citation was not found during retrieval warm-up")
        embed_ms, retrieval_ms, answer_ms = [], [], []
        grounded = 0
        headers = {"X-RAG-Request": "1", "X-RAG-Client": token_hex(32)}
        with TestClient(create_app(settings, engine=engine, embedder=embedder)) as client:
            for _ in range(runs):
                start = perf_counter()
                embedder.encode([QUESTION], query=True)
                embed_ms.append((perf_counter() - start) * 1000)
                start = perf_counter()
                retriever.search(QUESTION, {})
                retrieval_ms.append((perf_counter() - start) * 1000)
                session = client.post("/api/chat/sessions", headers=headers)
                session.raise_for_status()
                start = perf_counter()
                response = client.post(
                    f"/api/chat/sessions/{session.json()['id']}/messages",
                    headers=headers,
                    json={"text": QUESTION},
                )
                answer_ms.append((perf_counter() - start) * 1000)
                response.raise_for_status()
                answer = response.json()
                if answer["action"] == "ANSWER" and any(
                    PASSAGE in source["text"] for source in answer["sources"]
                ):
                    grounded += 1
        return {
            "embedding_ms": latency(embed_ms),
            "hybrid_retrieval_ms": latency(retrieval_ms),
            "validated_answer_ms": latency(answer_ms),
            "grounded_answers": grounded,
            "runs": runs,
            "python_peak_ram_mib": peak_ram_mib(os.getpid()),
        }
    finally:
        engine.dispose()


def executable_for(mode: str, model_dir: Path, override: Path | None) -> Path:
    if override:
        return override
    if os.name == "nt":
        directory = "llama-b12758-cpu" if mode == "cpu" else "llama-b12758-cuda129"
        return model_dir / directory / "llama-server.exe"
    executable = shutil.which("llama-server")
    if not executable:
        raise FileNotFoundError("Set --server to the prepared llama-server executable")
    return Path(executable)


def benchmark_mode(mode: str, settings: Settings, args: argparse.Namespace) -> dict:
    print(f"Benchmarking {mode}…", file=sys.stderr, flush=True)
    executable = executable_for(mode, settings.model_dir, args.server).resolve(strict=True)
    runtime = run_command(str(executable), "--version")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    key = token_hex(32)
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = key
    cuda = mode != "cpu"
    mtp = mode == "mtp"
    launch = local_server_command(settings, executable, port, cuda=cuda, mtp=mtp)
    vram_monitor = monitor_vram(str(args.gpu_index)) if cuda else contextlib.nullcontext(("", None))
    with (
        TemporaryDirectory(prefix="rag-benchmark-") as directory,
        vram_monitor as (gpu_uuid, gpu),
    ):
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        path = Path(directory) / "server.log"
        with path.open("wb") as log, process(launch, env=env, log=log) as server:
            ready = wait_health(endpoint, server, timeout=120)
            log_text = path.read_text(encoding="utf-8", errors="replace")
            if not ready:
                raise RuntimeError(f"{mode}: llama-server failed to start: {log_text[-2000:]}")
            offloaded = re.findall(r"offloaded (\d+/\d+) layers to GPU", log_text)
            if cuda and (not offloaded or offloaded[0].startswith("0/")):
                raise RuntimeError(f"{mode}: llama-server did not confirm CUDA layer offload")
            with httpx.Client(
                base_url=endpoint,
                headers={"Authorization": f"Bearer {key}"},
                trust_env=False,
                timeout=settings.llm_timeout,
            ) as client:
                prompt = synthetic_prompt(client, args.prompt_tokens)
                completion(client, prompt, args.output_tokens)
                samples = [completion(client, prompt, args.output_tokens) for _ in range(args.runs)]
            if mtp and not any(sample["drafted_tokens"] for sample in samples):
                raise RuntimeError("mtp: llama-server did not report speculative draft tokens")
            rag = (
                benchmark_rag(settings, endpoint, key, Path(directory), args.runs)
                if args.rag
                else None
            )
            ram = peak_ram_mib(server.pid)
    return {
        "runtime": runtime,
        "offloaded_layers": offloaded,
        "llama_peak_ram_mib": ram,
        "gpu": gpu,
        "prefill_tok_s_p50": statistics.median(sample["prefill_tok_s"] for sample in samples),
        "decode_tok_s_p50": statistics.median(sample["decode_tok_s"] for sample in samples),
        "ttft_ms": latency([sample["ttft_ms"] for sample in samples]),
        "completion_ms": latency([sample["completion_ms"] for sample in samples]),
        "samples": samples,
        "rag": rag,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=(*MODES, "all"), default="cpu")
    parser.add_argument("--server", type=Path, help="Override the local llama-server executable")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--ctx-size", type=int)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument(
        "--rag", action="store_true", help="Also measure synthetic RAG with local E5"
    )
    parser.add_argument("--output", type=Path, help="Save JSON results to this file")
    args = parser.parse_args()
    settings = get_settings()
    context = settings.llm_context if args.ctx_size is None else args.ctx_size
    threads = settings.llm_threads if args.threads is None else args.threads
    if (
        min(args.runs, threads) < 1
        or args.gpu_index < 0
        or args.prompt_tokens < 128
        or args.output_tokens < 16
        or context < max(2048, args.prompt_tokens + args.output_tokens + 32)
        or (args.rag and context <= settings.llm_max_output + 16)
    ):
        parser.error("Invalid runs, threads, GPU index or token budget")
    settings = settings.model_copy(update={"llm_context": context, "llm_threads": threads})
    modes = MODES if args.mode == "all" else (args.mode,)
    weights = (GGUF, MTP_GGUF) if "mtp" in modes else (GGUF,)
    for filename in weights:
        if not (settings.model_dir / filename).is_file():
            parser.error(f"Prepare {filename} in RAG_MODEL_DIR first")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "host": {"os": platform.system(), "cpu": cpu_name(), "logical_cpus": os.cpu_count()},
        "model": GGUF,
        "draft_model": MTP_GGUF if "mtp" in modes else None,
        "context_tokens": context,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "llama_threads": threads,
        "e5_threads": settings.embedding_threads if args.rag else None,
        "runs_per_mode": args.runs,
        "modes": {mode: benchmark_mode(mode, settings, args) for mode in modes},
    }
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
