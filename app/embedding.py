from hashlib import file_digest
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from app.config import Settings

DIMENSION = 384
LIMIT = 512


class EmbeddingError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


class E5:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = Lock()
        self.tokenizer = None
        self.session = None
        self.pad_id = 0
        self._space = ""

    def load(self) -> None:
        if self.session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        with self.lock:
            if self.session is not None:
                return
            try:
                directory = self.settings.model_dir / "e5"
                graph = directory / "model_quantized.onnx"
                tokenizer_path = directory / "tokenizer.json"
                options = ort.SessionOptions()
                options.intra_op_num_threads = self.settings.embedding_threads
                options.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    str(graph), sess_options=options, providers=["CPUExecutionProvider"]
                )
                tokenizer = Tokenizer.from_file(str(tokenizer_path))
                tokenizer.no_truncation()
                tokenizer.no_padding()
                inputs = {item.name for item in session.get_inputs()}
                outputs = {item.name for item in session.get_outputs()}
                pad_id = tokenizer.token_to_id("<pad>")
                if (
                    not {"input_ids", "attention_mask"} <= inputs
                    or inputs - {"input_ids", "attention_mask", "token_type_ids"}
                    or not outputs & {"last_hidden_state", "sentence_embedding"}
                    or pad_id is None
                ):
                    raise ValueError("Unsupported E5 graph")
                self._space = f"e5-small:v1:{sha256(graph)}:{sha256(tokenizer_path)}"
                self.tokenizer = tokenizer
                self.pad_id = pad_id
                self.session = session
            except Exception as error:
                raise EmbeddingError("E5_UNAVAILABLE") from error

    @property
    def space(self) -> str:
        self.load()
        return self._space

    def count(self, text: str) -> int:
        self.load()
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        self.load()
        return self.tokenizer.encode(text, add_special_tokens=False).offsets

    def encode(self, texts: list[str], *, query: bool = False) -> NDArray[np.float32]:
        self.load()
        if not texts:
            return np.empty((0, DIMENSION), dtype=np.float32)
        output = []
        prefix = "query: " if query else "passage: "
        for start in range(0, len(texts), self.settings.embedding_batch):
            encodings = [
                self.tokenizer.encode(prefix + value)
                for value in texts[start : start + self.settings.embedding_batch]
            ]
            length = max(len(encoding.ids) for encoding in encodings)
            if length > LIMIT:
                raise EmbeddingError("E5_TOKEN_LIMIT")
            input_ids = np.full((len(encodings), length), self.pad_id, dtype=np.int64)
            mask = np.zeros_like(input_ids)
            for row, encoding in enumerate(encodings):
                input_ids[row, : len(encoding.ids)] = encoding.ids
                mask[row, : len(encoding.ids)] = 1
            inputs = {"input_ids": input_ids, "attention_mask": mask}
            if any(item.name == "token_type_ids" for item in self.session.get_inputs()):
                inputs["token_type_ids"] = np.zeros_like(mask)
            names = {item.name for item in self.session.get_outputs()}
            name = "sentence_embedding" if "sentence_embedding" in names else "last_hidden_state"
            with self.lock:
                values = self.session.run([name], inputs)[0]
            if name == "last_hidden_state" and values.shape == (*mask.shape, DIMENSION):
                values = (values * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            if values.shape != (len(encodings), DIMENSION) or not np.isfinite(values).all():
                raise EmbeddingError("E5_INVALID_OUTPUT")
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if (norms <= 0).any() or not np.isfinite(norms).all():
                raise EmbeddingError("E5_INVALID_NORM")
            output.append((values / norms).astype("<f4"))
        return np.concatenate(output)
