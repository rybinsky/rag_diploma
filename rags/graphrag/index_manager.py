import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, List, Optional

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

    def ensure_index(self, sample_id: Any, docs_text: List[str]) -> Path:
        """
        Гарантирует, что <index_root>/<id>/output готов.
        Возвращает путь к index_dir = <index_root>/<id>/output.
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

            # 0) проверки env
            api_key = os.environ.get(self.cfg.api_key_env)
            if not api_key:
                raise EnvironmentError(f"Missing env {self.cfg.api_key_env}=... required for GraphRAG indexing.")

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

            # сохраняем документы (как текстовые файлы)
            for i, t in enumerate(docs_text):
                (input_dir / f"doc_{i}.txt").write_text(t, encoding="utf-8")

            # 2) settings.yaml
            shutil.copy(tpl, settings_path)

            # 3) очистка output при force_rebuild
            if output_dir.exists() and self.cfg.force_rebuild:
                shutil.rmtree(output_dir)

            # 4) запускаем indexing
            # graphrag index --root <project_root>
            env = os.environ.copy()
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
