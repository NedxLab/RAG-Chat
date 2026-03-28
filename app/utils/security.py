from urllib.parse import urlparse

from app.core.exceptions import ValidationErrorException

ALLOWED_DOMAINS = {
    "instagram.com",
    "www.instagram.com",
    "tiktok.com",
    "www.tiktok.com",
    "vm.tiktok.com",
}


def validate_media_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationErrorException("Invalid URL scheme")
    # if parsed.netloc.lower() not in ALLOWED_DOMAINS:
    #     raise ValidationErrorException("URL domain is not allowed")
