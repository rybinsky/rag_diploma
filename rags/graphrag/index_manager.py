import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .configs import PerIdGraphRAGIndexConfig


class PerIdGraphRAGIndexManager:
    def __init__(self, cfg: PerIdGraphRAGIndexConfig):
        self.cfg = cfg
        self.root = Path(cfg.index_root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _id_root(self, sample_id: Any) -> Path:
        return self.root / str(sample_id)

    @staticmethod
    def _ready_marker(id_root: Path) -> Path:
        return id_root / ".ready"

    @staticmethod
    def _lock_path(id_root: Path) -> Path:
        return id_root / ".lock"

    @staticmethod
    def _acquire_lock(lock_path: Path) -> int:
        # межпроцессный lock через O_EXCL
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
        return fd

    @staticmethod
    def _release_lock(fd: int, lock_path: Path) -> None:
        try:
            os.close(fd)
        finally:
            lock_path.unlink(missing_ok=True)

    def _patch_settings_yaml(self, src: Path, dst: Path) -> None:
        """
        Копируем settings.yaml из шаблона и патчим:
          - chat model -> твой llm_base_url / llm_model_name / llm_api_key
          - embedding model -> твой embedding_base_url / embedding_model_name / embedding_api_key

        Поддерживаем 2 формата:
          A) "новый" schema: completion_models / embedding_models (официальный) :contentReference[oaicite:2]{index=2}
          B) "старый" schema: llm: ... / embeddings: ... (частые темплейты) :contentReference[oaicite:3]{index=3}
        """
        try:
            import yaml  # PyYAML
        except Exception as e:
            raise RuntimeError(
                "PyYAML is required to patch GraphRAG settings.yaml. Please `pip install pyyaml`."
            ) from e

        data: Dict[str, Any] = yaml.safe_load(src.read_text(encoding="utf-8")) or {}

        llm_api_base = self.cfg.llm_base_url
        llm_api_key = self.cfg.llm_api_key
        llm_model = self.cfg.llm_model_name

        emb_api_base = self.cfg.embedding_base_url
        emb_api_key = self.cfg.embedding_api_key
        emb_model = self.cfg.embedding_model_name

        def _patch_model_block(block: Dict[str, Any], *, api_base: str, api_key: str, model: str) -> None:
            # GraphRAG config supports api_base/api_key fields on model configs :contentReference[oaicite:4]{index=4}
            block["api_base"] = api_base
            block["api_key"] = api_key
            block["model"] = model

            # иногда темплейты держат "auth_method"
            if "auth_method" in block:
                block["auth_method"] = "api_key"

            # часто встречается type: openai_chat / azure_openai_chat / embedding etc
            # не трогаем, если уже есть. Если нет — попробуем выставить разумно.
            if "type" not in block:
                # это либо completion/chat либо embedding
                pass

        # ---------- A) NEW SCHEMA: completion_models / embedding_models ----------
        # Пример из официальных доков: completion_models.default_completion_model, embedding_models.default_embedding_model :contentReference[oaicite:5]{index=5}
        completion_models = data.get("completion_models")
        embedding_models = data.get("embedding_models")

        if isinstance(completion_models, dict) and completion_models:
            # Патчим все completion модели (или можно только дефолтную)
            for _, cfg in completion_models.items():
                if isinstance(cfg, dict):
                    _patch_model_block(cfg, api_base=llm_api_base, api_key=llm_api_key, model=llm_model)

        if isinstance(embedding_models, dict) and embedding_models:
            for _, cfg in embedding_models.items():
                if isinstance(cfg, dict):
                    _patch_model_block(cfg, api_base=emb_api_base, api_key=emb_api_key, model=emb_model)

        # Иногда в новых конфигах бывает "models:" как dict (пример в ноутбуке про custom vector store) :contentReference[oaicite:6]{index=6}
        models = data.get("models")
        if isinstance(models, dict) and models:
            # эвристика: если type == embedding -> embeddings, иначе -> completion/chat
            for _, cfg in models.items():
                if not isinstance(cfg, dict):
                    continue
                t = str(cfg.get("type", "")).lower()
                if "embed" in t:
                    _patch_model_block(cfg, api_base=emb_api_base, api_key=emb_api_key, model=emb_model)
                else:
                    _patch_model_block(cfg, api_base=llm_api_base, api_key=llm_api_key, model=llm_model)

        # ---------- B) OLD SCHEMA: llm / embeddings ----------
        llm_block = data.get("llm")
        if isinstance(llm_block, dict):
            # часто: type: openai_chat, model, api_base, api_key :contentReference[oaicite:7]{index=7}
            llm_block.setdefault("type", "openai_chat")
            _patch_model_block(llm_block, api_base=llm_api_base, api_key=llm_api_key, model=llm_model)

        emb_block = data.get("embeddings")
        if isinstance(emb_block, dict):
            # Встречаются варианты:
            # embeddings:
            #   llm:
            #     api_key: ...
            #     type: openai_embedding
            #     model: ...
            #     api_base: ...
            #
            # либо embeddings: { model: ..., api_base: ... } в некоторых гайдах
            inner_llm = emb_block.get("llm")
            if isinstance(inner_llm, dict):
                inner_llm.setdefault("type", "openai_embedding")
                _patch_model_block(inner_llm, api_base=emb_api_base, api_key=emb_api_key, model=emb_model)
            else:
                # плоский вариант
                _patch_model_block(emb_block, api_base=emb_api_base, api_key=emb_api_key, model=emb_model)

        # На всякий случай выставим encoding_model если он есть/нужен; не обязателен.
        # Не трогаем, чтобы не ломать темплейт.

        dst.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def ensure_index(self, sample_id: Any, docs_text: List[str]) -> Path:
        """
        Гарантирует, что <index_root>/<id>/output готов.
        Возвращает путь к index_dir = <index_root>/<id>/output.

        ВАЖНО: индексация работает через твои endpoints, т.к. мы патчим settings.yaml.
        """
        id_root = self._id_root(sample_id)
        id_root.mkdir(parents=True, exist_ok=True)

        ready = self._ready_marker(id_root)
        output_dir = id_root / "output"
        input_dir = id_root / "input"
        settings_path = id_root / "settings.yaml"

        if (not self.cfg.force_rebuild) and ready.exists() and output_dir.exists():
            return output_dir

        lock_path = self._lock_path(id_root)
        fd: Optional[int] = None

        try:
            try:
                fd = self._acquire_lock(lock_path)
            except FileExistsError:
                # кто-то строит индекс — ждём готовность
                while not ready.exists():
                    time.sleep(0.5)
                return output_dir

            # после захвата lock — ещё раз проверим
            if (not self.cfg.force_rebuild) and ready.exists() and output_dir.exists():
                return output_dir

            # 0) проверить template
            if not self.cfg.settings_template_path:
                raise RuntimeError(
                    "settings_template_path is empty. "
                    "Create a template once via `graphrag init --root <template_dir>` "
                    "and set settings_template_path=<template_dir>/settings.yaml."
                )

            tpl = Path(self.cfg.settings_template_path)
            if not tpl.exists():
                raise FileNotFoundError(f"settings_template_path not found: {tpl}")

            # 1) подготовить input
            if input_dir.exists():
                shutil.rmtree(input_dir)
            input_dir.mkdir(parents=True, exist_ok=True)

            for i, t in enumerate(docs_text):
                (input_dir / f"doc_{i}.txt").write_text(t, encoding="utf-8")

            # 2) settings.yaml (копируем + патчим под твои endpoints)
            self._patch_settings_yaml(tpl, settings_path)

            # 3) очистка output при force_rebuild
            if output_dir.exists() and self.cfg.force_rebuild:
                shutil.rmtree(output_dir)

            # 4) запускаем indexing
            env = os.environ.copy()

            env.setdefault("GRAPHRAG_API_KEY", "EMPTY")

            subprocess.run(
                [self.cfg.graphrag_cli, "index", "--root", str(id_root)],
                check=True,
                env=env,
            )

            # 5) marker
            ready.write_text("ok", encoding="utf-8")
            return output_dir

        finally:
            if fd is not None:
                self._release_lock(fd, lock_path)
