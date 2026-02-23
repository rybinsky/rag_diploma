from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Protocol, Tuple, runtime_checkable

import pandas as pd

from .configs import GraphRAGLocalConfig


@runtime_checkable
class _EmbeddingsLike(Protocol):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        ...

    def embed_query(self, text: str) -> List[float]:
        ...


class _GraphRAGEmbeddingsAdapter:
    """
    Делает твой embeddings объект совместимым с тем, что GraphRAG ожидает
    (разные версии GraphRAG могут дергать разные методы).
    """

    def __init__(self, embeddings: _EmbeddingsLike):
        self.embeddings = embeddings

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def __call__(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)


class _SimpleTokenizer:
    """
    Фоллбэк-токенайзер только для бюджетирования.
    """

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(range(len(text.split())))

    def decode(self, ids: list[int]) -> str:
        return ""


def _build_default_tokenizer() -> Any:
    """
    Пытаемся tiktoken (лучше), иначе fallback.
    """
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")

        class _TikTokenizer:
            def encode(self, text: str) -> list[int]:
                return enc.encode(text or "")

            def decode(self, ids: list[int]) -> str:
                return enc.decode(ids)

            # ✅ то, чего не хватает GraphRAG
            def num_tokens(self, text: str) -> int:
                return len(self.encode(text))

            # ✅ алиасы на случай других версий
            def count_tokens(self, text: str) -> int:
                return self.num_tokens(text)

            def get_num_tokens(self, text: str) -> int:
                return self.num_tokens(text)

        return _TikTokenizer()
    except Exception:

        class _SimpleTokenizer:
            def encode(self, text: str) -> list[int]:
                if not text:
                    return []
                return list(range(len(text.split())))

            def decode(self, ids: list[int]) -> str:
                return ""

            # ✅ то же самое для фоллбэка
            def num_tokens(self, text: str) -> int:
                return len(self.encode(text))

            def count_tokens(self, text: str) -> int:
                return self.num_tokens(text)

            def get_num_tokens(self, text: str) -> int:
                return self.num_tokens(text)

        return _SimpleTokenizer()


class _GraphRAGLocalContextBuilder:
    """
    Lazy load parquet + LanceDB + LocalSearchMixedContext.

    ВАЖНО: для entity mapping и пр. используется твой embeddings endpoint.
    """

    def __init__(
        self,
        cfg: GraphRAGLocalConfig,
        embeddings: _EmbeddingsLike,
        tokenizer: Optional[Any] = None,
    ):
        self.cfg = cfg
        self._loaded = False
        self.context_builder: Optional[Any] = None

        self._embeddings = embeddings
        self._tokenizer_override = tokenizer

    def _load(self) -> None:
        if self._loaded:
            return

        index_dir = Path(self.cfg.index_dir)
        if not index_dir.exists():
            raise FileNotFoundError(f"GraphRAG index_dir not found: {index_dir}")

        from graphrag.config.models.vector_store_schema_config import VectorStoreSchemaConfig
        from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
        from graphrag.query.indexer_adapters import (
            read_indexer_covariates,
            read_indexer_entities,
            read_indexer_relationships,
            read_indexer_reports,
            read_indexer_text_units,
        )
        from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
        from graphrag.vector_stores.lancedb import LanceDBVectorStore

        tokenizer = self._tokenizer_override or _build_default_tokenizer()
        text_embedder = _GraphRAGEmbeddingsAdapter(self._embeddings)

        def _p(name: str) -> Path:
            return index_dir / f"{name}.parquet"

        entities_df = pd.read_parquet(_p("entities"))
        communities_df = pd.read_parquet(_p("communities"))
        relationships_df = pd.read_parquet(_p("relationships"))
        reports_df = pd.read_parquet(_p("community_reports"))
        text_units_df = pd.read_parquet(_p("text_units"))

        covariates = None
        cov_path = _p("covariates")
        if cov_path.exists():
            covariates_df = pd.read_parquet(cov_path)
            covariates = read_indexer_covariates(covariates_df)

        entities = read_indexer_entities(entities_df, communities_df, self.cfg.community_level)
        relationships = read_indexer_relationships(relationships_df)
        reports = read_indexer_reports(reports_df, communities_df, self.cfg.community_level)
        text_units = read_indexer_text_units(text_units_df)

        lancedb_uri = str(index_dir / self.cfg.lancedb_subdir)
        description_embedding_store = LanceDBVectorStore(
            vector_store_schema_config=VectorStoreSchemaConfig(index_name="default-entity-description")
        )
        description_embedding_store.connect(db_uri=lancedb_uri)

        self.context_builder = LocalSearchMixedContext(
            community_reports=reports,
            text_units=text_units,
            entities=entities,
            relationships=relationships,
            covariates=covariates,
            entity_text_embeddings=description_embedding_store,
            embedding_vectorstore_key=EntityVectorStoreKey.ID,
            text_embedder=text_embedder,
            tokenizer=tokenizer,
        )

        self._loaded = True

    def build_context(self, query: str) -> Tuple[str, Optional[Any]]:
        self._load()
        assert self.context_builder is not None

        params = dict(
            max_tokens=self.cfg.max_context_tokens,
            text_unit_prop=self.cfg.text_unit_prop,
            community_prop=self.cfg.community_prop,
            top_k_mapped_entities=self.cfg.top_k_mapped_entities,
            top_k_relationships=self.cfg.top_k_relationships,
            include_entity_rank=self.cfg.include_entity_rank,
            include_relationship_weight=self.cfg.include_relationship_weight,
            include_community_rank=self.cfg.include_community_rank,
            return_candidate_context=self.cfg.return_candidate_context,
            use_community_summary=self.cfg.use_community_summary,
        )

        res = self.context_builder.build_context(query=query, conversation_history=None, **params)

        return res.context_chunks, res.context_records
