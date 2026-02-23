from dataclasses import dataclass


@dataclass
class GraphRAGLocalConfig:
    index_dir: str
    community_level: int = 2
    lancedb_subdir: str = "lancedb"

    max_context_tokens: int = 12_000
    text_unit_prop: float = 0.5
    community_prop: float = 0.1
    top_k_mapped_entities: int = 10
    top_k_relationships: int = 10
    include_entity_rank: bool = True
    include_relationship_weight: bool = True
    include_community_rank: bool = False
    use_community_summary: bool = True
    return_candidate_context: bool = True


@dataclass
class PerIdGraphRAGIndexConfig:
    index_root: str
    settings_template_path: str = ""
    graphrag_cli: str = "graphrag"
    force_rebuild: bool = False

    llm_base_url: str = "http://localhost:8765/v1"
    llm_api_key: str = "EMPTY"
    llm_model_name: str = "Qwen/Qwen3-VL-30B-A3B-Instruct"

    embedding_base_url: str = "http://localhost:8865/v1"
    embedding_api_key: str = "EMPTY"
    embedding_model_name: str = "BAAI/bge-base-en-v1.5"
