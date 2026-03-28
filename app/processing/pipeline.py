import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from app.core.ssl_compat import configure_https_context, configure_native_thread_env, subprocess_ssl_env

configure_https_context()
configure_native_thread_env()

from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from app.core.config import get_settings
from app.core.exceptions import ValidationErrorException
from app.processing.schemas import ProcessedVideo
from app.utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)


def _parse_last_json_line(stdout: str) -> dict[str, Any] | None:
    for line in reversed([ln.strip() for ln in stdout.splitlines() if ln.strip()]):
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


class MediaPipeline:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.temp_dir = Path(self.settings.data_temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._whisper = WhisperModel("base", device="cpu", compute_type="int8")

    @retry_with_backoff("download_media")
    def _download_media(self, url: str, item_id: str) -> Path:
        target = self.temp_dir / f"{item_id}.%(ext)s"
        cmd = ["yt-dlp", "--no-playlist", "-o", str(target), url]
        subprocess.run(cmd, check=True)
        candidates = sorted(self.temp_dir.glob(f"{item_id}.*"))
        if not candidates:
            raise FileNotFoundError("Downloaded media not found")
        return candidates[0]

    def _probe_has_audio(self, media_path: Path) -> bool:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(media_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            return False
        payload = json.loads(result.stdout or "{}")
        return bool(payload.get("streams"))

    def _probe_duration(self, media_path: Path) -> float:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            return 0.0
        return float(result.stdout.strip())

    @retry_with_backoff("extract_vocals")
    def _extract_vocals(self, media_path: Path, item_id: str) -> Path:
        vocals_dir = self.temp_dir / f"{item_id}_demucs"
        candidate = vocals_dir / "htdemucs" / item_id / "vocals.wav"
        if candidate.exists():
            logger.info(
                "Skipping demucs because cached vocals exists",
                extra={"extra_data": {"video_id": item_id, "stage": "extract_vocals", "path": str(candidate)}},
            )
            return candidate

        torch_home = Path(self.settings.torch_home_dir).expanduser().resolve()
        torch_home.mkdir(parents=True, exist_ok=True)
        env = os.environ | subprocess_ssl_env() | {"TORCH_HOME": str(torch_home)}
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems",
            "vocals",
            "-o",
            str(vocals_dir),
            str(media_path),
        ]
        subprocess.run(cmd, check=True, env=env)
        vocals = next(vocals_dir.glob("**/vocals.wav"), None)
        if vocals is None:
            raise FileNotFoundError("Demucs vocals.wav not found")
        return vocals

    @retry_with_backoff("transcribe")
    def _transcribe(self, audio_path: Path) -> str:
        transcript_cache = audio_path.with_suffix(".transcript.txt")
        if transcript_cache.exists():
            cached_text = transcript_cache.read_text(encoding="utf-8").strip()
            if cached_text:
                logger.info(
                    "Using cached transcription",
                    extra={"extra_data": {"audio_path": str(audio_path), "cache": str(transcript_cache)}},
                )
                return cached_text

        segments, _ = self._whisper.transcribe(str(audio_path))
        text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        try:
            transcript_cache.write_text(text, encoding="utf-8")
        except Exception as exc:
            logger.warning(
                "Could not write transcription cache",
                extra={"extra_data": {"path": str(transcript_cache), "error": str(exc)}},
            )
        return text

    @retry_with_backoff("ocr")
    def _run_ocr(self, media_path: Path, every_seconds: float) -> str:
        torch_home = Path(self.settings.torch_home_dir).expanduser().resolve()
        torch_home.mkdir(parents=True, exist_ok=True)
        env = os.environ | subprocess_ssl_env() | {"TORCH_HOME": str(torch_home)}
        cmd = [
            sys.executable,
            "-m",
            "app.processing.ocr_worker",
            str(media_path.resolve()),
            str(every_seconds),
        ]
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
        payload = _parse_last_json_line(completed.stdout or "")
        if payload is None:
            err = (completed.stderr or completed.stdout or "").strip()

            # If EasyOCR only complains about CPU mode and does not emit a JSON payload,
            # treat as no OCR text and continue; this avoids retry loops on non-actionable conditions.
            if "Using CPU. Note: This module is much faster with a GPU." in err:
                logger.warning("OCR subprocess produced CPU fallback message; returning empty text", extra={"extra_data": {"stage": "ocr"}})
                return ""

            # If OCR process exited successfully despite missing JSON, accept empty text.
            if completed.returncode == 0:
                logger.warning("OCR subprocess did not return payload but exit code is 0; returning empty text", extra={"extra_data": {"stage": "ocr"}})
                return ""

            raise RuntimeError(err or f"OCR subprocess failed (exit {completed.returncode})")

        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        return str(payload.get("text", "")).strip()

    def _enforce_media_limits(self, media_path: Path) -> None:
        max_size_bytes = self.settings.max_media_file_size_mb * 1024 * 1024
        file_size = media_path.stat().st_size
        if file_size > max_size_bytes:
            raise ValidationErrorException("Media file exceeds maximum size")
        duration = self._probe_duration(media_path)
        if duration > self.settings.max_media_duration_seconds:
            raise ValidationErrorException("Media duration exceeds maximum allowed")

    def process(self, payload: dict[str, Any]) -> ProcessedVideo:
        item_id = str(payload["id"])
        media_path: Path | None = None
        started = time.perf_counter()
        transcript: str | None = None
        ocr_text: str | None = None
        needs_reprocessing = False
        try:
            media_path = self._download_media(payload["video"], item_id)
            self._enforce_media_limits(media_path)
            has_audio = self._probe_has_audio(media_path)
            if has_audio:
                try:
                    vocals = self._extract_vocals(media_path, item_id)
                    transcript = self._transcribe(vocals)
                except Exception as exc:  # noqa: BLE001
                    logger.exception(
                        "Transcription stage failed",
                        extra={"extra_data": {"video_id": item_id, "stage": "transcription", "error": str(exc)}},
                    )
                try:
                    ocr_text = self._run_ocr(media_path, every_seconds=2.0)
                except Exception as exc:  # noqa: BLE001
                    logger.exception(
                        "OCR stage failed",
                        extra={"extra_data": {"video_id": item_id, "stage": "ocr", "error": str(exc)}},
                    )
            else:
                try:
                    ocr_text = self._run_ocr(media_path, every_seconds=1.5)
                except Exception as exc:  # noqa: BLE001
                    logger.exception(
                        "OCR stage failed",
                        extra={"extra_data": {"video_id": item_id, "stage": "ocr", "error": str(exc)}},
                    )

            if not transcript and not ocr_text and not payload.get("caption"):
                needs_reprocessing = True

            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "Pipeline completed",
                extra={"extra_data": {"video_id": item_id, "stage": "pipeline", "elapsed_ms": elapsed_ms}},
            )
            return ProcessedVideo(
                id=item_id,
                video=str(payload["video"]),
                content_url=payload.get("content_url"),
                platform=payload["platform"],
                caption=payload.get("caption", ""),
                transcript=transcript,
                ocr_text=ocr_text,
                created_at=datetime.now(timezone.utc),
                pipeline_version=self.settings.pipeline_version,
                engagement=dict(payload.get("engagement") or {}),
                needs_reprocessing=needs_reprocessing,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Pipeline fatal failure",
                extra={"extra_data": {"video_id": item_id, "stage": "pipeline_fatal", "error": str(exc)}},
            )
            raise
        finally:
            if media_path and media_path.exists():
                media_path.unlink(missing_ok=True)
