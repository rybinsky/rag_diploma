from pathlib import Path
from typing import Any, Optional, Tuple

import pandas as pd

from .configs import GraphRAGLocalConfig
from .utils import extract_retrieved_contexts


class _GraphRAGLocalContextBuilder:
    """
    Ленивая загрузка индексных parquet + подключение LanceDB,
    и создание LocalSearchMixedContext (GraphRAG).
    """

    def __init__(self, cfg: GraphRAGLocalConfig):
        self.cfg = cfg
        self._loaded = False
        self.context_builder = None

    def _load(self) -> None:
        if self._loaded:
            return

        index_dir = Path(self.cfg.index_dir)
        if not index_dir.exists():
            raise FileNotFoundError(f"GraphRAG index_dir not found: {index_dir}")

        # optional dependency
        import os as _os

        from graphrag.config.enums import ModelType
        from graphrag.config.models.language_model_config import LanguageModelConfig
        from graphrag.config.models.vector_store_schema_config import VectorStoreSchemaConfig
        from graphrag.language_model.manager import ModelManager
        from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
        from graphrag.query.indexer_adapters import (
            read_indexer_covariates,
            read_indexer_entities,
            read_indexer_relationships,
            read_indexer_reports,
            read_indexer_text_units,
        )
        from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
        from graphrag.tokenizer.get_tokenizer import get_tokenizer
        from graphrag.vector_stores.lancedb import LanceDBVectorStore

        api_key = _os.environ.get(self.cfg.api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Missing API key for GraphRAG. Please set env {self.cfg.api_key_env}=... "
                f"(used for embeddings in Local Search)."
            )

        # tokenizer нужен MixedContext для бюджетирования токенов
        chat_config = LanguageModelConfig(
            api_key=api_key,
            type=ModelType.Chat,
            model_provider="openai",
            model="gpt-4.1",
            max_retries=5,
        )
        tokenizer = get_tokenizer(chat_config)

        # embedding model for entity mapping
        embedding_config = LanguageModelConfig(
            api_key=api_key,
            type=ModelType.Embedding,
            model_provider=self.cfg.embedding_model_provider,
            model=self.cfg.embedding_model_name,
            max_retries=10,
        )
        text_embedder = ModelManager().get_or_create_embedding_model(
            name="graphrag_local_embedding",
            model_type=ModelType.Embedding,
            config=embedding_config,
        )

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

        # connect LanceDB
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
        if isinstance(res, tuple) and len(res) == 2:
            return res[0], res[1]
        return res, None
