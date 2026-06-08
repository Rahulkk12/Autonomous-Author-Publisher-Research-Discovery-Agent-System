import os
import re
import urllib.parse
import logging
from typing import Dict, Any, List, Optional
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Try loading playwright if needed, but requests + bs4 is default
HAS_PLAYWRIGHT = False
try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:
    pass


class SemanticScraper:
    """Scrapes academic/web portals and extracts key text and structured candidates."""
    def __init__(self, use_playwright: bool = False, timeout: int = 15):
        self.use_playwright = use_playwright and HAS_PLAYWRIGHT
        self.timeout = timeout
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5"
        }

    def fetch_page_content(self, url: str) -> str:
        """Fetches the raw HTML of a web page using Playwright or requests."""
        if self.use_playwright:
            try:
                logger.info(f"Fetching URL with Playwright: {url}")
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    context = browser.new_context(user_agent=self.headers["User-Agent"])
                    page = context.new_page()
                    page.goto(url, timeout=self.timeout * 1000, wait_until="domcontentloaded")
                    # Wait slightly for JS to render
                    page.wait_for_timeout(2000)
                    html = page.content()
                    browser.close()
                    return html
            except Exception as e:
                logger.warning(f"Playwright fetch failed for {url}: {e}. Falling back to requests.")

        # Requests fallback
        logger.info(f"Fetching URL with requests: {url}")
        response = requests.get(url, headers=self.headers, timeout=self.timeout)
        response.raise_for_status()
        return response.text

    def extract_clean_text(self, soup: BeautifulSoup) -> str:
        """Removes script, style, and navigation noise, returning clean text."""
        # Remove script and style elements
        for element in soup(["script", "style", "header", "footer", "nav", "noscript"]):
            element.decompose()
            
        # Get text
        text = soup.get_text(separator=" ")
        
        # Break into lines and remove leading/trailing spaces
        lines = (line.strip() for line in text.splitlines())
        # Break multi-headlines into a line each
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        # Drop blank lines
        clean_text = "\n".join(chunk for chunk in chunks if chunk)
        
        return clean_text

    def extract_candidates(self, html: str, base_url: str) -> Dict[str, Any]:
        """Parses HTML and extracts structured candidates (emails, links, ISBNs, book tables)."""
        soup = BeautifulSoup(html, "html.parser")
        
        # Extract title
        title = soup.title.string.strip() if soup.title else ""
        
        # Clean text
        text = self.extract_clean_text(soup)
        
        # Identify links
        links = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            # Resolve relative links
            full_url = urllib.parse.urljoin(base_url, href)
            # Basic sanitization
            if full_url.startswith("http"):
                links.append({
                    "text": a_tag.get_text(strip=True),
                    "url": full_url
                })
                
        # Clean duplicate links
        unique_links = []
        seen_urls = set()
        for link in links:
            if link["url"] not in seen_urls:
                seen_urls.add(link["url"])
                unique_links.append(link)

        # Regex search for potential ISBNs (ISBN-10 or ISBN-13 formats)
        # Matches patterns like 978-3-16-148410-0 or 10 digits
        isbn_patterns = [
            r"\b(?:ISBN(?:-1[03])?:?\s*)?((?:97[89])?\d{9}[\dX])\b",  # alphanumeric/hyphen cleanups
            r"\b(978[- ]\d[- ]\d{3}[- ]\d{5}[- ]\d)\b",
            r"\b(97[89][- ]\d{1,5}[- ]\d{1,7}[- ]\d{1,7}[- ]\d)\b"
        ]
        
        isbn_candidates = []
        for pattern in isbn_patterns:
            matches = re.findall(pattern, html, re.IGNORECASE)
            for m in matches:
                # Sanitize: strip hyphens and spaces
                sanitized = re.sub(r"[- ]", "", m).upper()
                if (len(sanitized) == 10 or len(sanitized) == 13) and sanitized not in isbn_candidates:
                    isbn_candidates.append(sanitized)

        # Extract table data as potential book catalogs
        tables_data = []
        for table in soup.find_all("table"):
            rows_data = []
            for row in table.find_all("tr"):
                cols = [col.get_text(strip=True) for col in row.find_all(["td", "th"])]
                if any(cols):
                    rows_data.append(cols)
            if len(rows_data) > 1: # only keep non-trivial tables
                tables_data.append(rows_data)

        return {
            "url": base_url,
            "title": title,
            "text": text,
            "isbn_candidates": isbn_candidates,
            "tables": tables_data,
            "links": unique_links[:20] # cap outgoing links
        }

    def scrape(self, url: str) -> Dict[str, Any]:
        """Runs the scraper pipeline for the given URL."""
        try:
            html = self.fetch_page_content(url)
            result = self.extract_candidates(html, url)
            logger.info(f"Successfully scraped {url}. Found {len(result['isbn_candidates'])} ISBN candidates.")
            return result
        except Exception as e:
            logger.error(f"Failed to scrape {url}: {e}")
            return {
                "url": url,
                "title": "",
                "text": f"Error loading page: {str(e)}",
                "isbn_candidates": [],
                "tables": [],
                "links": []
            }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scraper = SemanticScraper()
    # Scrape a mock/stable site
    res = scraper.scrape("https://en.wikipedia.org/wiki/Special:BookSources/9780136086208")
    print(f"Scraped Title: {res['title']}")
    print(f"ISBN Candidates: {res['isbn_candidates']}")
    print(f"Found Links: {len(res['links'])}")
