import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from secrets import token_urlsafe
from threading import Event, Thread
from time import monotonic, sleep
from zipfile import ZipFile

import httpx
from alembic import command
from alembic.config import Config

from app.config import Settings, get_settings
from app.prepare_models import GGUF, MTP_GGUF, download, prepare

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12758/"
NVIDIA = "https://developer.download.nvidia.com/compute/cuda/redist/"
CPU = (
    "llama-b12758-bin-win-cpu-x64.zip",
    "cc705feb715dd11e2710007710d878e19e16a5a6f6a8d003bf9dda6ded4fe6c8",
)
GPU = (
    "llama-b12758-bin-win-cuda-12.4-x64.zip",
    "4103006f7e311c20dfdbb44e849a1b6d3dc4ae02374265d3e1c8883ce137b8e6",
)
CUDA_LIBS = (
    (
        "cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.9.79-archive.zip",
        "179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8",
        {"cudart64_12.dll"},
    ),
    (
        "libcublas/windows-x86_64/libcublas-windows-x86_64-12.9.1.4-archive.zip",
        "d534d98b0b453a98914dbf3adf47d7e84b55037abf02f87466439e1dcef581ed",
        {"cublas64_12.dll", "cublasLt64_12.dll"},
    ),
)


def has_nvidia() -> bool:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            timeout=8,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.returncode == 0 and bool(re.search(rb"(?m)^GPU \d+:", result.stdout))
    except (OSError, subprocess.TimeoutExpired):
        return False


def prepare_windows_runtime(directory: Path, cuda: bool) -> Path:
    archive_name, checksum = GPU if cuda else CPU
    target = directory / ("llama-b12758-cuda129" if cuda else "llama-b12758-cpu")
    marker = target / ".complete"
    executable = target / "llama-server.exe"
    if marker.is_file() and executable.is_file():
        return executable
    target.mkdir(parents=True, exist_ok=True)
    old_cpu_zip = directory / "llama-b12758-win-x64.zip"
    archive = old_cpu_zip if not cuda and old_cpu_zip.is_file() else directory / archive_name
    download(RELEASE + archive_name, archive, checksum)
    with ZipFile(archive) as release:
        release.extractall(target)
    if cuda:
        for location, expected, dll_names in CUDA_LIBS:
            archive = directory / Path(location).name
            download(NVIDIA + location, archive, expected)
            with ZipFile(archive) as toolkit:
                for member in toolkit.namelist():
                    name = Path(member).name
                    if name in dll_names:
                        with toolkit.open(member) as source, (target / name).open("wb") as output:
                            shutil.copyfileobj(source, output)
                    if name.upper().startswith("LICENSE"):
                        with toolkit.open(member) as source:
                            (target / (location.split("/")[0] + "-LICENSE.txt")).write_bytes(
                                source.read()
                            )
                if not all((target / name).is_file() for name in dll_names):
                    raise RuntimeError("CUDA runtime archive is missing a library")
    if not executable.is_file():
        raise RuntimeError("llama-server is missing from the validated archive")
    marker.touch()
    return executable


def cuda_device(executable: Path) -> bool:
    result = subprocess.run(
        [str(executable.resolve()), "--list-devices"],
        capture_output=True,
        timeout=20,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result.returncode == 0 and bool(re.search(rb"CUDA\d+:", result.stdout + result.stderr))


@contextmanager
def process(args: list[str], *, env: dict | None = None, log=None):
    child = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT if log else None)
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def wait_health(url: str, child=None, timeout: float = 120) -> bool:
    with httpx.Client(base_url=url, timeout=2, trust_env=False) as client:
        deadline = monotonic() + timeout
        while monotonic() < deadline and (child is None or child.poll() is None):
            try:
                if client.get("/health").status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            sleep(0.5)
    return False


def probe(settings: Settings, url: str, key: str) -> None:
    with httpx.Client(
        base_url=url,
        headers={"Authorization": f"Bearer {key}"} if key else None,
        timeout=45,
        trust_env=False,
    ) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": settings.llm_model,
                "max_tokens": 2,
                "messages": [{"role": "user", "content": "Reply OK."}],
            },
        )
        response.raise_for_status()
        if not response.json().get("choices"):
            raise RuntimeError("llama-server did not generate a response")


@contextmanager
def startup_log(args: list[str], env: dict, path: Path):
    finished = Event()
    offloaded = Event()
    with path.open("wb") as output:
        with process(args, env=env, log=subprocess.PIPE) as child:

            def drain() -> None:
                for line in child.stdout:
                    if not finished.is_set():
                        output.write(line)
                        output.flush()
                        if re.search(rb"offloaded [1-9]\d*/\d+ layers to GPU", line):
                            offloaded.set()

            reader = Thread(target=drain, daemon=True)
            reader.start()
            try:
                yield child, finished, offloaded
            finally:
                finished.set()
        reader.join(timeout=5)


def local_server_command(
    settings: Settings, executable: Path, port: int, *, cuda: bool, mtp: bool
) -> list[str]:
    args = [
        str(executable.resolve()),
        "--model",
        str((settings.model_dir / GGUF).resolve()),
        "--alias",
        settings.llm_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(settings.llm_context),
        "--threads",
        str(settings.llm_threads),
        "--threads-batch",
        str(settings.llm_threads),
        "--parallel",
        "1",
        "--n-gpu-layers",
        "auto" if cuda else "0",
        "--jinja",
        "--reasoning",
        "off",
        "--no-agent",
        "--no-ui-mcp-proxy",
        "--cors-origins",
        f"http://127.0.0.1:{port}",
        "--log-verbosity",
        "4" if cuda else "3",
    ]
    if mtp:
        args.extend(
            [
                "--spec-type",
                "draft-mtp",
                "--model-draft",
                str((settings.model_dir / MTP_GGUF).resolve()),
                "--spec-draft-ngl",
                "all",
            ]
        )
    return args


def run_local(
    settings: Settings, executable: Path, cuda: bool, *, open_browser: bool, mtp: bool = False
) -> bool:
    env = os.environ.copy()
    key = settings.llm_api_key.get_secret_value() or token_urlsafe(32)
    llm_url = "http://127.0.0.1:8081"
    env.update(LLAMA_API_KEY=key, RAG_LLM_API_KEY=key, RAG_LLM_URL=llm_url)
    args = local_server_command(settings, executable, 8081, cuda=cuda, mtp=mtp)
    log_path = settings.data_dir / "launcher-llm.log"
    with startup_log(args, env, log_path) as (llm, startup_finished, offloaded):
        if not wait_health(llm_url, llm):
            return False
        try:
            probe(settings, llm_url, key)
        except (httpx.HTTPError, ValueError, RuntimeError):
            return False
        if cuda and not offloaded.wait(timeout=1):
            return False
        startup_finished.set()
        mode = "CUDA 12.9 + MTP" if mtp else "CUDA 12.9" if cuda else "CPU"
        print(f"Inference ready: {mode}", flush=True)
        return run_web(settings, env, open_browser=open_browser, model=llm)


def run_web(settings: Settings, env: dict | None, *, open_browser: bool, model=None) -> bool:
    host = web_host(settings.bind_host)
    authority = f"[{host}]" if ":" in host else host
    app_url = f"http://{authority}:{settings.port}"
    with (
        process([sys.executable, "-m", "app.worker"], env=env) as worker,
        process(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:create_app",
                "--factory",
                "--host",
                settings.bind_host,
                "--port",
                str(settings.port),
                "--no-access-log",
                "--limit-concurrency",
                "32",
            ],
            env=env,
        ) as app,
    ):
        if not wait_health(app_url, app):
            raise RuntimeError("WebUI failed to start")
        print(f"WebUI: {app_url} (Ctrl+C to stop)", flush=True)
        if open_browser:
            webbrowser.open(app_url)
        while worker.poll() is None and app.poll() is None:
            if model is not None and model.poll() is not None:
                return False
            sleep(0.5)
    raise RuntimeError("A local service stopped")


def web_host(bind_host: str) -> str:
    return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(bind_host, bind_host)


def windows(args: argparse.Namespace) -> None:
    settings = get_settings()
    local = settings.llm_provider == "local"
    if not args.prepare_only:
        if local and settings.port == 8081:
            raise RuntimeError("RAG_PORT must differ from the local inference port 8081")
        addresses = [(web_host(settings.bind_host), settings.port)]
        if local:
            addresses.append(("127.0.0.1", 8081))
        for host, port in addresses:
            try:
                connection = socket.create_connection((host, port), timeout=1)
            except OSError:
                continue
            with connection:
                raise RuntimeError(f"Local port {port} is already in use")
    prepare(["e5"] + (["qwen"] if local else []) + (["ocr"] if settings.ocr_enabled else []))
    if not local:
        if not args.prepare_only:
            command.upgrade(Config("alembic.ini"), "head")
            run_web(settings, None, open_browser=not args.no_browser)
        return
    runtime = None
    mtp = False
    if not args.cpu and has_nvidia():
        try:
            executable = prepare_windows_runtime(settings.model_dir, True)
            if cuda_device(executable):
                runtime = executable
                if settings.llm_mtp:
                    try:
                        prepare(["mtp"])
                    except (OSError, RuntimeError, httpx.HTTPError) as error:
                        print(
                            f"MTP preparation failed ({type(error).__name__}). Using CUDA.",
                            flush=True,
                        )
                    else:
                        mtp = True
            else:
                print("No usable CUDA device. Selecting CPU.", flush=True)
        except (
            OSError,
            ValueError,
            RuntimeError,
            httpx.HTTPError,
            subprocess.SubprocessError,
        ) as error:
            print(f"CUDA preparation failed ({type(error).__name__}). Selecting CPU.", flush=True)
    if args.prepare_only:
        if runtime is None:
            prepare_windows_runtime(settings.model_dir, False)
        return
    command.upgrade(Config("alembic.ini"), "head")
    if runtime:
        if mtp:
            if run_local(settings, runtime, True, open_browser=not args.no_browser, mtp=True):
                return
            print("MTP generation failed. Retrying CUDA without MTP.", flush=True)
        if run_local(settings, runtime, True, open_browser=not args.no_browser):
            return
        print("CUDA generation failed. Selecting CPU.", flush=True)
    if not run_local(
        settings,
        prepare_windows_runtime(settings.model_dir, False),
        False,
        open_browser=not args.no_browser,
    ):
        raise RuntimeError("CPU generation failed")


def compose(args: argparse.Namespace) -> None:
    settings = get_settings()
    base = ["docker", "compose", "-f", "compose.yaml"]
    env = {**os.environ, "RAG_LLM_PROVIDER": settings.llm_provider}
    command_args = ["up", "--build", "-d", "--wait"]
    check = ["exec", "-T", "app", "python", "-m", "app.launcher", "probe"]
    if settings.llm_provider != "local":
        subprocess.run([*base, "--profile", "local-llm", "stop", "llm"], check=True, env=env)
        subprocess.run([*base, *command_args], check=True, env=env)
        return
    base.extend(["--profile", "local-llm"])
    if not args.cpu and has_nvidia():
        gpu = [*base, "-f", "compose.cuda.yaml"]
        mtp = settings.llm_mtp
        if settings.llm_mtp:
            try:
                prepare(["mtp"])
            except (OSError, RuntimeError, httpx.HTTPError):
                mtp = False
        for with_mtp in (True, False) if mtp else (False,):
            env["RAG_LLM_MTP"] = str(with_mtp).lower()
            status = subprocess.run([*gpu, *command_args], check=False, env=env).returncode
            if status == 0 and subprocess.run([*gpu, *check], check=False, env=env).returncode == 0:
                print("Compose inference ready: CUDA 12" + (" + MTP" if with_mtp else ""))
                return
        print("Compose CUDA unavailable. Selecting CPU.", flush=True)
    subprocess.run([*base, *command_args], check=True, env=env)
    subprocess.run([*base, *check], check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    targets = parser.add_subparsers(dest="target", required=True)
    desktop = targets.add_parser("windows")
    desktop.add_argument("--cpu", action="store_true")
    desktop.add_argument("--no-browser", action="store_true")
    desktop.add_argument("--prepare-only", action="store_true")
    targets.add_parser("compose").add_argument("--cpu", action="store_true")
    targets.add_parser("probe")
    args = parser.parse_args()
    try:
        if args.target == "windows":
            windows(args)
        elif args.target == "compose":
            compose(args)
        else:
            settings = get_settings()
            if not wait_health(settings.llm_url, timeout=100):
                raise RuntimeError("llama-server is unavailable")
            probe(settings, settings.llm_url, settings.llm_api_key.get_secret_value())
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
