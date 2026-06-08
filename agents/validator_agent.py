import logging
import re
from typing import List, Dict, Any, Tuple
from scraper.self_correcting import SelfCorrectingParser

logger = logging.getLogger(__name__)

class ValidatorAgent:
    """Agent that cross-checks, validates, deduplicates, and self-corrects incomplete records."""
    def __init__(self, provider: str = "mock"):
        self.parser = SelfCorrectingParser(provider=provider)
        self.seen_isbns = set()
        self.seen_titles = set()
        logger.info("ValidatorAgent initialized.")

    def clean_isbn(self, isbn: str) -> str:
        """Helper to sanitize and standardize ISBN strings."""
        if not isbn:
            return ""
        return re.sub(r"[- ]", "", str(isbn)).upper()

    def is_duplicate(self, record: Dict[str, Any]) -> bool:
        """Determines if a record is already known or processed."""
        isbn = self.clean_isbn(record.get("isbn"))
        title = str(record.get("book_title") or "").strip().lower()
        author = str(record.get("author_name") or "").strip().lower()
        
        # Check ISBN
        if isbn and isbn != "UNKNOWNISBN":
            if isbn in self.seen_isbns:
                return True
                
        # Check Title + Author combination
        if title and author and author != "unknown author":
            combo = f"{title}||{author}"
            if combo in self.seen_titles:
                return True
                
        return False

    def mark_processed(self, record: Dict[str, Any]):
        """Saves identifiers to prevent future duplicate processing."""
        isbn = self.clean_isbn(record.get("isbn"))
        title = str(record.get("book_title") or "").strip().lower()
        author = str(record.get("author_name") or "").strip().lower()
        
        if isbn and isbn != "UNKNOWNISBN":
            self.seen_isbns.add(isbn)
            
        if title and author and author != "unknown author":
            combo = f"{title}||{author}"
            self.seen_titles.add(combo)

    def validate_records(self, records: List[Dict[str, Any]], researcher: Any = None, scraper: Any = None) -> List[Dict[str, Any]]:
        """
        Validates, filters duplicates, and performs self-correcting searches 
        if essential data is missing.
        """
        valid_records = []
        
        for record in records:
            if self.is_duplicate(record):
                logger.info(f"ValidatorAgent: Filtered out duplicate: '{record.get('book_title')}'")
                continue
                
            # Perform self-correcting validation check
            corrected_rec, is_valid, correction_query = self.parser.validate_and_correct(record, None)
            
            # If invalid and we have references to rerun search, run self-correction loop
            if not is_valid and correction_query and researcher and scraper:
                logger.info(f"ValidatorAgent: Self-correction triggered. Querying: '{correction_query}'")
                
                # Step 1: Run search for missing details
                search_results = researcher.search_web(correction_query, num_results=2)
                
                # Step 2: Scrape the discovered pages for missing info
                refinement_records = []
                for res in search_results:
                    scraped = scraper.scrape_url(res["url"])
                    refinement_records.extend(scraped)
                    
                # Step 3: Try to find a record that completes the current one
                completed = False
                for ref_rec in refinement_records:
                    # Check if the title or author matches
                    ref_title = str(ref_rec.get("book_title") or "").lower()
                    orig_title = str(record.get("book_title") or "").lower()
                    
                    if orig_title in ref_title or ref_title in orig_title:
                        # Merge fields
                        for key in ["isbn", "publisher", "year", "affiliation", "domain"]:
                            if not corrected_rec.get(key) or corrected_rec.get(key) in ["Unknown", "Unknown ISBN"]:
                                if ref_rec.get(key) and ref_rec.get(key) not in ["Unknown", "Unknown ISBN"]:
                                    corrected_rec[key] = ref_rec[key]
                                    logger.info(f"ValidatorAgent: Self-corrected missing field '{key}': {ref_rec[key]}")
                        
                        # Double-check if now valid
                        final_rec, now_valid, _ = self.parser.validate_and_correct(corrected_rec, None)
                        if now_valid:
                            corrected_rec = final_rec
                            completed = True
                            break
                            
                if completed:
                    logger.info(f"ValidatorAgent: Self-correction succeeded for '{record.get('book_title')}'!")
                else:
                    logger.warning(f"ValidatorAgent: Self-correction loop completed, but some fields are still missing/unverified.")

            # Standardize and clean ISBN before saving
            if corrected_rec.get("isbn"):
                corrected_rec["isbn"] = self.clean_isbn(corrected_rec["isbn"])
                
            # Save to deduplication lists
            self.mark_processed(corrected_rec)
            valid_records.append(corrected_rec)
            
        return valid_records
