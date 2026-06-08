import logging
from typing import List, Dict, Any
from scraper.semantic_scraper import SemanticScraper
from scraper.self_correcting import SelfCorrectingParser

logger = logging.getLogger(__name__)

class ScraperAgent:
    """Agent responsible for scraping discovered pages and extracting raw metadata records."""
    def __init__(self, provider: str = "mock"):
        self.scraper = SemanticScraper()
        self.parser = SelfCorrectingParser(provider=provider)
        logger.info("ScraperAgent initialized.")

    def scrape_url(self, url: str) -> List[Dict[str, Any]]:
        """Scrapes a URL and parses academic records out of the page content."""
        logger.info(f"ScraperAgent: Scraping URL: {url}...")
        raw_result = self.scraper.scrape(url)
        
        # If scraper returned nothing useful, return empty
        if not raw_result.get("text") or "Error loading page" in raw_result.get("text", ""):
            logger.warning(f"ScraperAgent: Scraper failed or returned empty text for {url}.")
            return []

        # Use the self-correcting parser to extract structure
        logger.info(f"ScraperAgent: Extracting structured academic records from scraped text...")
        records = self.parser.parse_with_llm(raw_result["text"], raw_result["isbn_candidates"])
        
        # Attach source metadata
        for r in records:
            r["source_url"] = url
            r["page_title"] = raw_result.get("title", "")
            
        logger.info(f"ScraperAgent: Extracted {len(records)} candidate records from {url}.")
        return records
