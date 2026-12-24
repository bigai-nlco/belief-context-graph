from __future__ import annotations

import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from bcg.construct.unified.llm import LocalEmbeddingClient as UnifiedLocalEmbedder

@pytest.mark.parametrize("client_class", [UnifiedLocalEmbedder])
def test_local_embedding_encode_is_serialized_across_workers(client_class: Any) -> None:
    class FakeModel:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def encode(self, batch: list[str], **_kwargs: Any) -> list[list[float]]:
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.01)
            with self.lock:
                self.active -= 1
            return [[1.0, 0.0] for _ in batch]

    client = client_class(
        {"model": "fake", "device": "cpu", "batch_size": 1, "max_length": 512}
    )
    fake = FakeModel()
    client._ensure_model = lambda: fake

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(
            executor.map(
                lambda index: client.embed([f"uncached-{index}"], purpose="test"),
                range(8),
            )
        )

    assert fake.max_active == 1


@pytest.mark.parametrize("client_class", [UnifiedLocalEmbedder])
@pytest.mark.parametrize(("configured_max", "expected_max"), [(8_192, 256), (128, 128)])
def test_local_embedding_max_length_never_exceeds_native_limit(
    client_class: Any,
    configured_max: int,
    expected_max: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModel:
        max_seq_length = 256

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = lambda *_args, **_kwargs: FakeModel()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    client = client_class(
        {"model": "fake", "device": "cpu", "max_length": configured_max}
    )

    assert client._ensure_model().max_seq_length == expected_max
