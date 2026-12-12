import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from compassays import panel as _panel  # noqa: E402
from compassays.tokenization import NATIVE_BIN, QWEN4_GGUF, QWEN4_HF_TOKENIZER  # noqa: E402

TEST_SALT = "5eed" * 8


@pytest.fixture(autouse=True)
def _isolated_ledger(tmp_path, monkeypatch):
    """Tests never write to the real seed ledger."""
    monkeypatch.setattr(_panel, "LEDGER", tmp_path / "ledger.jsonl")


def has_node() -> bool:
    return bool(shutil.which("node") or shutil.which("nodejs"))


@pytest.fixture(scope="session")
def hf_tok():
    if not Path(QWEN4_HF_TOKENIZER).exists():
        pytest.skip("Qwen4 tokenizer.json not available")
    pytest.importorskip("tokenizers")
    from compassays.tokenization import HFTokenizer
    return HFTokenizer()


@pytest.fixture(scope="session")
def native_tok():
    if not (Path(NATIVE_BIN).exists() and Path(QWEN4_GGUF).exists()):
        pytest.skip("native tokenizer not built (native/build.sh) or GGUF missing")
    from compassays.tokenization import NativeTokenizer
    t = NativeTokenizer()
    yield t
    t.close()
