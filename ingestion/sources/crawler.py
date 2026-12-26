"""Trafilatura HTML DOM extractor and sitemap crawler for technical documentation."""

from html.parser import HTMLParser
import re
from typing import Optional
from urllib.parse import urljoin
import httpx
from loguru import logger
import trafilatura

from core.schemas import ScrapedDocumentSchema
from ingestion.sources.base import BaseIngestionSource, canonicalize_url, is_safe_public_url

USER_AGENT = "RLHF-Autonomous-Continual-Learning/1.0 (Documentation Crawler)"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB hard body cap
MAX_REDIRECTS = 3


class _LinearHTMLTextExtractor(HTMLParser):
    """Linear-time HTML text extractor skipping script/style/nav/boilerplate subtrees."""

    SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in self.SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


class TrafilaturaExtractor:
    """High-accuracy HTML DOM extractor using Text-Density Ratio pruning."""

    @staticmethod
    def extract_text(html: str, url: Optional[str] = None) -> Optional[str]:
        """Extract main body text, tables, and code blocks, stripping nav and ads."""
        if not html or not html.strip():
            return None

        # 1. Primary extraction via Trafilatura (F1 > 0.90)
        try:
            extracted = trafilatura.extract(
                html,
                url=url,
                include_tables=True,
                include_comments=False,
                include_links=False,
                favor_precision=True,
                output_format="markdown",
            )
            if extracted and len(extracted.strip()) > 30:
                return extracted.strip()
        except Exception as e:
            logger.debug(f"Trafilatura primary extraction failed: {e}")

        # 2. Fallback linear-time DOM parser (ReDoS-safe)
        return TrafilaturaExtractor._fallback_clean(html)

    @classmethod
    def extract_markdown(cls, html: str, url: Optional[str] = None) -> str:
        """Alias for extract_text returning clean Markdown string."""
        return cls.extract_text(html, url=url) or ""

    @staticmethod
    def _fallback_clean(html: str) -> Optional[str]:
        """Fallback linear-time HTML parser stripping script, style, navigation, and tags."""
        try:
            parser = _LinearHTMLTextExtractor()
            parser.feed(html[:MAX_RESPONSE_BYTES])
            parser.close()
            text = parser.get_text()
            return text if len(text) > 30 else None
        except Exception:
            return None


class SitemapCrawlerSource(BaseIngestionSource):
    """Deep crawler extracting documentation pages and sitemaps via Trafilatura."""

    def __init__(self, timeout: float = 10.0, max_response_bytes: int = MAX_RESPONSE_BYTES):
        super().__init__(name="sitemap_crawler")
        self.timeout = timeout
        self.max_response_bytes = int(max_response_bytes)
        self.extractor = TrafilaturaExtractor()

    async def fetch(self, query: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Fetch content from direct public URL or list of URLs."""
        if max_results <= 0:
            return []
        results: list[ScrapedDocumentSchema] = []
        urls = [query] if isinstance(query, str) else list(query)

        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(
            timeout=self.timeout,
            headers=headers,
            follow_redirects=False,
        ) as client:
            for raw_url in urls[:max_results]:
                canon_url = canonicalize_url(raw_url)
                if not canon_url or not is_safe_public_url(canon_url):
                    logger.warning(f"Rejected unsafe or non-public crawl URL: '{raw_url}'")
                    continue
                doc = await self.fetch_single_url(client, canon_url)
                if doc:
                    results.append(doc)

        return results

    async def fetch_single_url(
        self, client: httpx.AsyncClient, url: str
    ) -> Optional[ScrapedDocumentSchema]:
        """Fetch and extract clean markdown from a single validated public URL with bounded body size."""
        try:
            current_url = url
            for _ in range(MAX_REDIRECTS + 1):
                if not is_safe_public_url(current_url):
                    logger.warning(f"Blocked SSRF target URL: '{current_url}'")
                    return None

                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            return None
                        next_url = canonicalize_url(urljoin(current_url, location))
                        if not next_url:
                            return None
                        current_url = next_url
                        continue

                    if resp.status_code != 200:
                        logger.debug(f"HTTP {resp.status_code} fetching '{current_url}'")
                        return None

                    content_type = resp.headers.get("content-type", "").lower()
                    if content_type and not any(
                        allowed in content_type
                        for allowed in ("text/html", "application/xhtml+xml", "text/plain", "text/markdown")
                    ):
                        logger.debug(f"Skipping unsupported Content-Type '{content_type}' for '{current_url}'")
                        return None

                    chunks = bytearray()
                    async for chunk in resp.aiter_bytes():
                        remaining = self.max_response_bytes - len(chunks)
                        if remaining <= 0:
                            break
                        chunks.extend(chunk[:remaining])

                    encoding = resp.encoding or "utf-8"
                    raw_text = chunks.decode(encoding, errors="replace")
                    clean_markdown = self.extractor.extract_text(raw_text, url=current_url)
                    if not clean_markdown:
                        return None

                    doc = ScrapedDocumentSchema(
                        url=current_url,
                        raw_html=raw_text[:50000],
                        clean_markdown=clean_markdown,
                    )
                    doc.compute_hash()
                    return doc

            logger.debug(f"Exceeded max redirects ({MAX_REDIRECTS}) fetching '{url}'")
            return None
        except Exception as e:
            logger.debug(f"Failed to crawl URL '{url}': {e}")
            return None
