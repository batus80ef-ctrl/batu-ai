"""Oturum bazlı konuşma geçmişi yönetimi (JSON kalıcılığı)."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from google.genai import types

from config import SESSIONS_DIR

_VALID_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class MemoryError(Exception):
    """Bellek ve oturum yönetimi hataları için temel istisna."""


class SessionNotFoundError(MemoryError):
    """İstenen oturum dosyası bulunamadığında fırlatılır."""


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Listeleme ekranları için hafif oturum özeti."""

    session_id: str
    title: str
    model: str
    created_at: str
    updated_at: str
    turn_count: int


@dataclass(slots=True)
class SessionData:
    """Tam oturum verisi ve SDK uyumlu konuşma geçmişi."""

    session_id: str
    title: str
    model: str
    created_at: str
    updated_at: str
    turn_count: int
    history: list[types.Content]


class MemoryManager:
    """Konuşma geçmişini JSON formatında kaydeder, listeler ve geri yükler."""

    def __init__(self, sessions_dir: Path | str = SESSIONS_DIR) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def create_session_id() -> str:
        """Zaman damgalı, çakışmasız oturum kimliği üretir."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        return f"{timestamp}_{suffix}"

    def _get_session_path(self, session_id: str) -> Path:
        """Yol geçişi (path traversal) korumalı oturum dosya yolunu döndürür."""
        if not session_id or not _VALID_SESSION_ID_RE.match(session_id):
            raise MemoryError(f"Geçersiz oturum kimliği: {session_id!r}")
        path = (self.sessions_dir / f"{session_id}.json").resolve()
        if path.parent != self.sessions_dir.resolve():
            raise MemoryError(f"Geçersiz oturum yolu: {session_id!r}")
        return path

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def extract_display_messages(
        history: Sequence[types.Content],
    ) -> list[tuple[str, str]]:
        """Ardışık aynı rol parçalarını birleştirerek okunabilir (rol, metin) listesi üretir."""
        messages: list[tuple[str, str]] = []
        for item in history:
            role = item.role or "model"
            text_parts = [
                part.text
                for part in (item.parts or [])
                if getattr(part, "text", None)
            ]
            chunk_text = "".join(text_parts)
            if not chunk_text:
                continue

            if messages and messages[-1][0] == role:
                prev_role, prev_text = messages[-1]
                messages[-1] = (prev_role, prev_text + chunk_text)
            else:
                messages.append((role, chunk_text))
        return messages

    @classmethod
    def _derive_title(cls, history: Sequence[types.Content]) -> str:
        """İlk kullanıcı mesajından kısa bir oturum başlığı türetir."""
        for role, text in cls.extract_display_messages(history):
            if role == "user":
                single_line = " ".join(text.split())
                if len(single_line) > 52:
                    return single_line[:49] + "..."
                return single_line or "Yeni Oturum"
        return "Yeni Oturum"

    @classmethod
    def _count_turns(cls, history: Sequence[types.Content]) -> int:
        """Birleştirilmiş mesaj sayısını döndürür."""
        return len(cls.extract_display_messages(history))

    def save_session(
        self,
        session_id: str,
        history: Sequence[types.Content],
        *,
        model: str,
        title: str | None = None,
    ) -> Path:
        """Oturum geçmişini atomik olarak JSON dosyasına kaydeder."""
        path = self._get_session_path(session_id)
        now = self._now_iso()

        created_at = now
        existing_title: str | None = None
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                created_at = existing.get("created_at", now)
                existing_title = existing.get("title")
            except (OSError, json.JSONDecodeError):
                pass

        resolved_title = title or existing_title or self._derive_title(history)
        serialized_history: list[dict[str, Any]] = [
            content.model_dump(mode="json", exclude_none=True)
            for content in history
        ]

        payload: dict[str, Any] = {
            "session_id": session_id,
            "title": resolved_title,
            "model": model,
            "created_at": created_at,
            "updated_at": now,
            "turn_count": self._count_turns(history),
            "history": serialized_history,
        }

        tmp_path = path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
        except OSError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise MemoryError(
                f"Oturum kaydedilemedi ({session_id}): {exc}"
            ) from exc

        return path

    def load_session(self, session_id: str) -> SessionData:
        """Kayıtlı bir oturumu okuyup SDK Content nesnelerine dönüştürür."""
        path = self._get_session_path(session_id)
        if not path.exists():
            raise SessionNotFoundError(f"Oturum bulunamadı: {session_id}")

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            history = [
                types.Content.model_validate(item)
                for item in raw.get("history", [])
            ]
        except (OSError, json.JSONDecodeError, Exception) as exc:
            raise MemoryError(
                f"Oturum okunamadı veya bozuk ({session_id}): {exc}"
            ) from exc

        return SessionData(
            session_id=raw.get("session_id", session_id),
            title=raw.get("title", "İsimsiz Oturum"),
            model=raw.get("model", ""),
            created_at=raw.get("created_at", ""),
            updated_at=raw.get("updated_at", ""),
            turn_count=int(raw.get("turn_count", self._count_turns(history))),
            history=history,
        )

    def list_sessions(self) -> list[SessionSummary]:
        """Kayıtlı oturumları en yeniden en eskiye sıralı listeler."""
        summaries: list[SessionSummary] = []
        for file_path in self.sessions_dir.glob("*.json"):
            try:
                raw = json.loads(file_path.read_text(encoding="utf-8"))
                summaries.append(
                    SessionSummary(
                        session_id=raw.get("session_id", file_path.stem),
                        title=raw.get("title", "İsimsiz Oturum"),
                        model=raw.get("model", "-"),
                        created_at=raw.get("created_at", ""),
                        updated_at=raw.get("updated_at", ""),
                        turn_count=int(raw.get("turn_count", 0)),
                    )
                )
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                continue

        summaries.sort(key=lambda item: item.updated_at, reverse=True)
        return summaries

    def delete_session(self, session_id: str) -> bool:
        """Belirtilen oturumu diskten siler."""
        path = self._get_session_path(session_id)
        if not path.exists():
            return False
        try:
            path.unlink()
            return True
        except OSError as exc:
            raise MemoryError(
                f"Oturum silinemedi ({session_id}): {exc}"
            ) from exc
