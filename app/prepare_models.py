import argparse
import os
from pathlib import Path
from uuid import uuid4

import httpx

from app.config import get_settings
from app.embedding import sha256

E5 = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
QWEN = "https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/8d43d974efc48399cb58957ad49c8b26bf5a109c"
GGUF = "Qwen3.5-4B-Q4_K_M.gguf"
MTP_GGUF = "mtp-Qwen3.5-4B-Q4_0.gguf"


def download(url: str, path: Path, expected: str) -> None:
    if path.is_file() and sha256(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.download")
    print(f"Downloading {path.name}", flush=True)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=90) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for block in response.iter_bytes(1024 * 1024):
                    output.write(block)
        if sha256(temporary) != expected:
            raise RuntimeError(f"Checksum mismatch: {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(models_to_prepare: list[str]) -> None:
    root = get_settings().model_dir
    for model in models_to_prepare:
        if model == "e5":
            download(
                f"{E5}/tokenizer.json",
                root / "e5" / "tokenizer.json",
                "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            )
            download(
                f"{E5}/onnx/model_quantized.onnx",
                root / "e5" / "model_quantized.onnx",
                "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
            )
        elif model == "qwen":
            download(
                f"{QWEN}/{GGUF}",
                root / GGUF,
                "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14",
            )
        elif model == "mtp":
            download(
                f"{QWEN}/{MTP_GGUF}",
                root / MTP_GGUF,
                "ed8be990c89a87df4bfa09201707802fb0a59308ce10cda664a820ee352e71df",
            )
        else:
            os.environ.setdefault("LITEPARSE_MODEL_DIR", str((root / "liteparse").resolve()))
            from liteparse import models

            print(models.pull("ocria-nano@1.0.0"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local model files")
    parser.add_argument("models", nargs="+", choices=["e5", "qwen", "mtp", "ocr"])
    prepare(parser.parse_args().models)


if __name__ == "__main__":
    main()
