"""LightRAG behind the same interface as our own graph. Needs `uv sync --extra lightrag`.

It shows what it takes to bring in another framework: LightRAG has its own prompts, its own storage
(files in a folder, no server) and its own idea of a search, and none of that is visible outside.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

from lightrag import LightRAG, QueryParam, __version__
from lightrag.base import DocStatus
from lightrag.utils import EmbeddingFunc, Tokenizer

from agentic_rag.domain import Chunk, SearchHit
from agentic_rag.retrieval.base import SearchQuery
from agentic_rag.retrieval.embeddings import Embedder
from agentic_rag.retrieval.graph.base import GraphIndex
from agentic_rag.text import tokenize

type Complete = Callable[[str, str], str]
"""Sends a system prompt and a prompt to a model."""

# Our chunks are small and we choose the passages ourselves, so nothing may be cut off.
_NO_LIMIT = 1_000_000


class LightRagGraph(GraphIndex):
    """Every document becomes one LightRAG document, split exactly where our chunks end.

    `documents.json` in the folder remembers which chunks went in, because LightRAG returns text
    and a citation needs the chunk.
    """

    def __init__(
        self,
        folder: Path,
        complete: Complete,
        model: str,
        embedder: Embedder,
        *,
        things: int = 10,
        similarity: float = 0.1,
    ) -> None:
        """A search starts from the best `things` with at least this `similarity`."""
        # Vectors of different embedders cannot be compared, so each gets its own folder.
        self._folder = folder / embedder.version
        self._complete = complete
        self._model = model
        self._embedder = embedder
        self._things = things
        self._similarity = similarity
        self._opened: LightRAG | None = None
        self._opening = threading.Lock()
        # LightRAG handles one batch at a time and sends the passages of it in parallel.
        self._writing = threading.Lock()

    @property
    def version(self) -> str:
        return f"lightrag-{__version__}|{self._model}|{self._embedder.version}"

    def fingerprints(self) -> dict[str, str]:
        return {key: entry["fingerprint"] for key, entry in self._entries().items()}

    def replace(self, document_id: str, fingerprint: str, chunks: Sequence[Chunk]) -> None:
        with self._writing:
            entries = self._entries()
            name = f"{document_id}@{_short_hash(fingerprint)}"
            self._insert(name, chunks)
            old = entries.get(document_id)
            entries[document_id] = {
                "name": name,
                "fingerprint": fingerprint,
                "chunks": [asdict(chunk) for chunk in chunks],
            }
            self._save(entries)
            # The old version goes last, so a failure before this point loses nothing.
            if old is not None and old["name"] != name:
                self._remove(old["name"])

    def delete(self, document_ids: Sequence[str]) -> None:
        with self._writing:
            entries = self._entries()
            for entry in [entries.pop(key) for key in document_ids if key in entries]:
                self._save(entries)
                self._remove(entry["name"])

    def search(self, query: SearchQuery) -> list[SearchHit]:
        entries = self._entries()
        words = " ".join(tokenize(query.text))
        if not words or not entries:
            return []
        param = QueryParam(
            mode="hybrid",
            # LightRAG asks a model for keywords unless it gets some.
            hl_keywords=[words],
            ll_keywords=[words],
            top_k=self._things,
            chunk_top_k=_NO_LIMIT,
            enable_rerank=False,
        )
        # It refuses very short questions, and "G2" is a fair one.
        result = _wait(self._rag().aquery_data(f"Question: {query.text}", param))
        known = {
            (_file(entry["name"]), chunk.searchable_text.strip()): chunk
            for entry in entries.values()
            for chunk in (Chunk(**fields) for fields in entry["chunks"])
        }
        found = [
            known.get((item["file_path"], item["content"].strip()))
            for item in result.get("data", {}).get("chunks", [])
        ]
        # It returns an order and no scores.
        hits = [
            SearchHit(chunk, 1 / place)
            for place, chunk in enumerate(found, start=1)
            if chunk is not None and query.allows(chunk)
        ]
        return hits[: query.limit]

    def close(self) -> None:
        with self._opening:
            if self._opened is not None:
                _wait(self._opened.finalize_storages())
                self._opened = None

    def _insert(self, name: str, chunks: Sequence[Chunk]) -> None:
        # LightRAG rejects a text it already has. With the name in it, the same text can be read
        # again after a change of model. No line breaks, because the end of a text is trimmed.
        border = f"<|{name}|>"
        text = "".join(chunk.searchable_text + border for chunk in chunks)
        rag = self._rag()
        _wait(rag.ainsert(text, border, True, ids=name, file_paths=_file(name)))
        # A failed extraction is written down and not raised.
        status = _wait(rag.doc_status.get_by_id(name)) or {}
        if status.get("status") != DocStatus.PROCESSED:
            self._remove(name)
            raise RuntimeError(f"LightRAG could not read {name}: {status.get('error_msg')}")

    def _remove(self, name: str) -> None:
        result = _wait(self._rag().adelete_by_doc_id(name, delete_llm_cache=True))
        if result.status not in ("success", "not_found"):
            raise RuntimeError(f"LightRAG could not delete {name}: {result.message}")

    def _rag(self) -> LightRAG:
        with self._opening:
            if self._opened is None:
                self._folder.mkdir(parents=True, exist_ok=True)
                self._opened = _wait(self._open())
            return self._opened

    async def _open(self) -> LightRAG:
        async def embed(texts: list[str]) -> Any:
            return self._embedder.embed(texts)

        async def complete(prompt: str, system_prompt: str | None = None, **_: Any) -> str:
            return await asyncio.to_thread(self._complete, system_prompt or "", prompt)

        for chatty in ("lightrag", "nano-vectordb"):
            logging.getLogger(chatty).setLevel(logging.ERROR)
        rag = LightRAG(
            working_dir=str(self._folder),
            # Two graphs in one process would share their memory without a name of their own.
            workspace=_short_hash(str(self._folder.resolve())),
            tokenizer=Tokenizer("letters", _Letters()),
            chunk_token_size=_NO_LIMIT,
            embedding_func=EmbeddingFunc(
                embedding_dim=self._embedder.embed(["size"]).shape[1],
                func=embed,
                max_token_size=_NO_LIMIT,
                model_name=self._embedder.version,
            ),
            llm_model_func=complete,
            llm_model_name=self._model,
            # A second look at every passage would double the number of calls.
            entity_extract_max_gleaning=0,
            max_entity_tokens=_NO_LIMIT,
            max_relation_tokens=_NO_LIMIT,
            max_total_tokens=3 * _NO_LIMIT,
            related_chunk_number=20,
            vector_db_storage_cls_kwargs={"cosine_better_than_threshold": self._similarity},
        )
        await rag.initialize_storages()
        return rag

    def _entries(self) -> dict[str, Any]:
        path = self._folder / "documents.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _save(self, entries: dict[str, Any]) -> None:
        path = self._folder / "documents.json"
        unfinished = path.with_suffix(".new")
        unfinished.write_text(json.dumps(entries))
        unfinished.replace(path)


class _Letters:
    """Counts every letter as a token. LightRAG's own tokenizer has to be downloaded."""

    def encode(self, content: str) -> list[int]:
        return [ord(letter) for letter in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(map(chr, tokens))


@cache
def _loop() -> asyncio.AbstractEventLoop:
    """LightRAG shares its locks in the whole process, so all of it must run in one loop."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name="lightrag", daemon=True).start()
    return loop


def _wait[T](work: Coroutine[Any, Any, T]) -> T:
    return asyncio.run_coroutine_threadsafe(work, _loop()).result()


def _file(name: str) -> str:
    return f"{name}.md"


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]
