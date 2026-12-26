"""Base abstraction, URL normalization, and SSRF validation utilities for ingestion sources."""

from abc import ABC, abstractmethod
import ipaddress
import socket
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from loguru import logger

from core.schemas import ScrapedDocumentSchema

# Binary and non-text extensions to automatically reject
DISALLOWED_EXTENSIONS = {
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".7z",
    ".exe",
    ".dmg",
    ".iso",
    ".bin",
    ".apk",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".svg",
    ".mp3",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wav",
}

# Tracking query parameters to strip
TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "source",
    "session_id",
}

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "instance-data",
}


def _is_public_ip(ip_str: str) -> bool:
    """Return True iff ip_str is a globally routable unicast public IP address."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    return bool(
        ip.is_global
        and not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    )


def is_safe_public_url(raw_url: str, resolve_dns: bool = True) -> bool:
    """Validate that a URL uses http(s), has no embedded credentials, and targets only public IPs."""
    try:
        parsed = urlparse(raw_url.strip())
    except Exception:
        return False

    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False
    if hostname in BLOCKED_HOSTNAMES or hostname.endswith((".localhost", ".local", ".internal")):
        return False

    # Validate explicit IP literals directly
    try:
        ipaddress.ip_address(hostname)
        return _is_public_ip(hostname)
    except ValueError:
        pass

    if not resolve_dns:
        return True

    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError:
        return False

    if not infos:
        return False

    for _, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0]
        if not _is_public_ip(ip_str):
            return False
    return True


def canonicalize_url(raw_url: str) -> Optional[str]:
    """Normalize URL, remove tracking query parameters, strip fragments, and discard binaries."""
    try:
        parsed = urlparse(raw_url.strip())
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            return None

        hostname = (parsed.hostname or "").lower()
        if not hostname:
            return None

        # Reject malformed ports cleanly
        port = parsed.port

        # Check for disallowed binary extensions in path
        path_lower = parsed.path.lower()
        for ext in DISALLOWED_EXTENSIONS:
            if path_lower.endswith(ext):
                return None

        # Filter out tracking parameters and sort for canonical deduplication
        clean_query = sorted(
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
        )

        # Normalize hostname (stripping any embedded credentials) and scheme-specific default ports
        host_fmt = f"[{hostname}]" if ":" in hostname else hostname
        is_default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        netloc = host_fmt if (port is None or is_default_port) else f"{host_fmt}:{port}"

        # Strip fragment (#) and trailing slashes from path
        path = parsed.path.rstrip("/") if parsed.path != "/" else "/"

        canonical = urlunparse(
            (
                scheme,
                netloc,
                path,
                "",  # params
                urlencode(clean_query),
                "",  # fragment
            )
        )
        return canonical
    except Exception as e:
        logger.debug(f"Failed to canonicalize URL '{raw_url}': {e}")
        return None


class BaseIngestionSource(ABC):
    """Abstract base class for all specialized ingestion engines."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def fetch(self, query: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Fetch and return a list of standardized scraped document schemas."""
        pass

