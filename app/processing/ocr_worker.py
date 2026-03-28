"""Run EasyOCR in an isolated process (macOS: avoids PyTorch + CTranslate2 in one interpreter)."""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path


def _emit(payload: dict[str, str]) -> None:
    print(json.dumps(payload), flush=True)


def main() -> int:
    from app.core.ssl_compat import configure_https_context, configure_native_thread_env, subprocess_ssl_env

    configure_https_context()
    configure_native_thread_env()
    for key, val in subprocess_ssl_env().items():
        os.environ.setdefault(key, val)
    warnings.filterwarnings("ignore")

    if len(sys.argv) != 3:
        _emit({"error": "usage: ocr_worker MEDIA_PATH EVERY_SECONDS", "text": ""})
        return 2

    media_path = Path(sys.argv[1])
    every_seconds = float(sys.argv[2])

    try:
        if not media_path.is_file():
            _emit({"error": f"not_a_file:{media_path}", "text": ""})
            return 1

        import cv2
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False)
        capture = cv2.VideoCapture(str(media_path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        frame_interval = int(max(fps * every_seconds, 1))
        frame_idx = 0
        texts: list[str] = []
        try:
            while capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_idx % frame_interval == 0:
                    texts.extend(reader.readtext(frame, detail=0))
                frame_idx += 1
        finally:
            capture.release()

        out = " ".join(texts).strip()
        _emit({"text": out})
        return 0
    except Exception as exc:  # noqa: BLE001
        _emit({"error": str(exc), "text": ""})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
