"""Auxiliary DuckDuckGo search client with randomized jitter exponential backoff."""

import asyncio
from html import unescape
from html.parser import HTMLParser
import random
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse
import httpx
from loguru import logger

from core.schemas import ScrapedDocumentSchema
from ingestion.sources.base import BaseIngestionSource, canonicalize_url

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:123.0) Gecko/20100101 Firefox/123.0",
]


class _DDGResultsParser(HTMLParser):
    """Linear-time ReDoS-safe DuckDuckGo HTML result parser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, str]] = []
        self._current: Optional[dict[str, str]] = None
        self._in_title_anchor = False
        self._in_snippet_anchor = False
        self._buf: list[str] = []
        self._result_div_depth = 0

    def _flush_current(self) -> None:
        if self._current and self._current.get("raw_link"):
            self.items.append(self._current)
        self._current = None

    def handle_starttag(self, tag: str, attrs) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())
        tag_l = tag.lower()

        if tag_l == "div":
            if "result" in classes and ("results_links" in classes or "web-result" in classes):
                self._flush_current()
                self._current = {"raw_link": "", "title": "", "snippet": ""}
                self._result_div_depth = 1
            elif self._result_div_depth > 0:
                self._result_div_depth += 1
        elif tag_l == "a":
            href = attr_map.get("href") or ""
            if "result__a" in classes:
                if self._current is None:
                    self._current = {"raw_link": "", "title": "", "snippet": ""}
                if href and not self._current["raw_link"]:
                    self._current["raw_link"] = href
                self._in_title_anchor = True
                self._buf = []
            elif "result__url" in classes:
                if self._current is None or self._current.get("raw_link"):
                    self._flush_current()
                    self._current = {"raw_link": "", "title": "", "snippet": ""}
                self._current["raw_link"] = href
            elif "result__snippet" in classes:
                if self._current is not None:
                    self._in_snippet_anchor = True
                    self._buf = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "a":
            if self._in_title_anchor and self._current is not None:
                self._current["title"] = " ".join("".join(self._buf).split())
                self._in_title_anchor = False
                self._buf = []
            if self._in_snippet_anchor and self._current is not None:
                self._current["snippet"] = " ".join("".join(self._buf).split())
                self._in_snippet_anchor = False
                self._buf = []
        elif tag_l == "div" and self._result_div_depth > 0:
            self._result_div_depth -= 1
            if self._result_div_depth == 0:
                self._flush_current()

    def handle_data(self, data: str) -> None:
        if (self._in_title_anchor or self._in_snippet_anchor) and data:
            self._buf.append(data)

    def finalize(self) -> list[dict[str, str]]:
        self._flush_current()
        return self.items


class DuckDuckGoSource(BaseIngestionSource):
    """Auxiliary long-tail search engine with exponential backoff and jitter."""

    def __init__(self, timeout: float = 8.0, max_retries: int = 2):
        super().__init__(name="duckduckgo")
        self.timeout = timeout
        self.max_retries = max_retries

    async def fetch(self, query: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Execute DuckDuckGo HTML search and extract ranked candidate links and snippets."""
        if max_results <= 0:
            return []
        results: list[ScrapedDocumentSchema] = []

        for attempt in range(self.max_retries + 1):
            headers = {
                "User-Agent": random.choice(USER_AGENTS),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            }
            try:
                async with httpx.AsyncClient(timeout=self.timeout, headers=headers, follow_redirects=True) as client:
                    data = {"q": query, "b": ""}
                    resp = await client.post(DDG_HTML_URL, data=data)

                    if resp.status_code == 200:
                        parsed_items = self._parse_results(resp.text)
                        for item in parsed_items[:max_results]:
                            doc = ScrapedDocumentSchema(
                                url=item["url"],
                                raw_html=item["snippet"],
                                clean_markdown=f"# {item['title']}\n\n{item['snippet']}",
                            )
                            doc.compute_hash()
                            results.append(doc)
                        return results
                    elif resp.status_code in (429, 202):
                        if attempt < self.max_retries:
                            wait_sec = min(10.0, 1.5 * (2**attempt) + random.uniform(0.1, 1.0))
                            logger.debug(
                                f"DuckDuckGo rate-limited (HTTP {resp.status_code}). Backing off {wait_sec:.2f}s..."
                            )
                            await asyncio.sleep(wait_sec)
                    else:
                        logger.debug(f"DuckDuckGo returned HTTP {resp.status_code}")
                        break
            except Exception as e:
                logger.debug(f"DuckDuckGo attempt {attempt} failed: {e}")
                if attempt < self.max_retries:
                    await asyncio.sleep(1.0)

        return results

    def parse_html(self, html: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Parse raw HTML and return list of ScrapedDocumentSchema documents."""
        if max_results <= 0:
            return []
        parsed_items = self._parse_results(html)
        results = []
        for item in parsed_items[:max_results]:
            doc = ScrapedDocumentSchema(
                url=item["url"],
                raw_html=item["snippet"],
                clean_markdown=f"# {item['title']}\n\n{item['snippet']}",
            )
            doc.compute_hash()
            results.append(doc)
        return results

    def _parse_results(self, html: str) -> list[dict[str, str]]:
        """Extract links, titles, and snippets from DuckDuckGo HTML in linear time."""
        parser = _DDGResultsParser()
        parser.feed(html)
        parser.close()

        items: list[dict[str, str]] = []
        for raw_item in parser.finalize():
            real_url = self._extract_real_url(unescape(raw_item["raw_link"]))
            canon = canonicalize_url(real_url) if real_url else None
            if not canon:
                continue
            title = raw_item["title"] or "Web Search Result"
            snippet = raw_item["snippet"] or canon
            items.append({"url": canon, "title": title, "snippet": snippet})
        return items

    def _extract_real_url(self, ddg_link: str) -> Optional[str]:
        """Decode DuckDuckGo redirection link (/l/?uddg=...)."""
        parsed = urlparse(ddg_link)
        if parsed.path.startswith("/l/"):
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return unquote(qs["uddg"][0])
        if ddg_link.startswith(("http://", "https://")):
            return ddg_link
        return None
