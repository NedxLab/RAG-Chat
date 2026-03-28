"""HTTPS CA bundle + native ML stack env (macOS / OpenMP)."""

from __future__ import annotations

import os
import ssl

import certifi


def configure_native_thread_env() -> None:
    for key, val in (
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
    ):
        os.environ.setdefault(key, val)


def configure_https_context() -> None:
    def _default_https_context() -> ssl.SSLContext:
        return ssl.create_default_context(cafile=certifi.where())

    ssl._create_default_https_context = _default_https_context  # noqa: SLF001


def subprocess_ssl_env() -> dict[str, str]:
    """Env vars for child processes (e.g. demucs) that do not import this module."""
    ca = certifi.where()
    return {"SSL_CERT_FILE": ca, "REQUESTS_CA_BUNDLE": ca}
