import os
import re
import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Import LangChain components
try:
    from langchain_openai import ChatOpenAI
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False

load_dotenv()
logger = logging.getLogger(__name__)


class AcademicRecord(BaseModel):
    author_name: Optional[str] = Field(None, description="Full name of the academic author(s)")
    book_title: Optional[str] = Field(None, description="Title of the textbook or academic book")
    isbn: Optional[str] = Field(None, description="10 or 13-digit International Standard Book Number")
    publisher: Optional[str] = Field(None, description="Academic publisher or university press")
    year: Optional[str] = Field(None, description="Year of publication")
    domain: Optional[str] = Field(None, description="Academic field or domain (e.g. Computer Science, Physics)")
    affiliation: Optional[str] = Field(None, description="Author's academic institution or affiliation")
    summary: Optional[str] = Field(None, description="Brief summary of the book or author's contribution")


class SelfCorrectingParser:
    """Enriches raw scraped text into structured records with a self-correcting loop."""
    def __init__(self, provider: str = "mock"):
        self.provider = provider
        self.llm = None
        self.parser = JsonOutputParser(pydantic_object=AcademicRecord)
        
        if not HAS_LANGCHAIN:
            logger.warning("LangChain not available. Using local rule-based parsing engine.")
            self.provider = "mock"
            return

        api_provider = os.getenv("LLM_PROVIDER", provider)
        if api_provider == "openai" and os.getenv("OPENAI_API_KEY"):
            try:
                self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
                self.provider = "openai"
                logger.info("SelfCorrectingParser: Initialized OpenAI LLM")
            except Exception as e:
                logger.warning(f"Failed to load OpenAI LLM: {e}. Falling back to mock.")
                self.provider = "mock"
        elif api_provider == "gemini" and os.getenv("GEMINI_API_KEY"):
            try:
                # Use gemini-1.5-flash or gemini-pro
                self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.0)
                self.provider = "gemini"
                logger.info("SelfCorrectingParser: Initialized Gemini LLM")
            except Exception as e:
                logger.warning(f"Failed to load Gemini LLM: {e}. Falling back to mock.")
                self.provider = "mock"
        else:
            logger.info("SelfCorrectingParser: Operating in local rule-based mock mode.")
            self.provider = "mock"

    def parse_with_llm(self, text: str, isbn_candidates: List[str]) -> List[Dict[str, Any]]:
        """Sends clean text and raw scraper entities to the LLM for structured extraction."""
        if self.provider == "mock" or not self.llm:
            return self._mock_parse(text, isbn_candidates)
            
        prompt = ChatPromptTemplate.from_template(
            "You are an expert academic metadata extraction system.\n"
            "Given the following plain text scraped from a webpage, extract ALL academic books, textbooks, or publications mentioned.\n"
            "Here is the text:\n"
            "```\n"
            "{text}\n"
            "```\n"
            "Additionally, here are potential ISBNs found in the page source: {isbn_candidates}\n\n"
            "Extract as many records as possible. Format your response as a JSON list of objects matching the schema.\n"
            "{format_instructions}\n"
            "If a field is missing, set it to null. Ensure ISBNs match one of the candidate ISBNs if possible, or extract them directly."
        )
        
        chain = prompt | self.llm | self.parser
        
        try:
            # We truncate the input text to stay within context limits
            truncated_text = text[:8000]
            result = chain.invoke({
                "text": truncated_text,
                "isbn_candidates": ", ".join(isbn_candidates),
                "format_instructions": self.parser.get_format_instructions()
            })
            
            if isinstance(result, dict):
                # If LLM returned a single object instead of a list, wrap it
                if "records" in result:
                    return result["records"]
                return [result]
            elif isinstance(result, list):
                return result
            return []
        except Exception as e:
            logger.error(f"LLM parsing error: {e}. Falling back to local parser.")
            return self._mock_parse(text, isbn_candidates)

    def _mock_parse(self, text: str, isbn_candidates: List[str]) -> List[Dict[str, Any]]:
        """Rule-based text analysis for local offline testing."""
        records = []
        
        # Look for typical structured patterns (e.g. lines with titles, authors, etc.)
        lines = text.split("\n")
        
        # Simple heuristic: scan for book indicators
        book_title = None
        author_name = None
        publisher = None
        year = None
        domain = "Academic"
        affiliation = None
        summary = ""
        
        # Regex search for year
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", text)
        if year_match:
            year = year_match.group(1)
            
        # Regex search for potential publishers
        pub_match = re.search(r"\b(Pearson|O'Reilly|Springer|MIT Press|Oxford University Press|Cambridge University Press|Wiley|Addison-Wesley)\b", text, re.IGNORECASE)
        if pub_match:
            publisher = pub_match.group(1)
            
        # Parse titles and authors if they are labeled
        for line in lines:
            if ":" in line:
                parts = line.split(":", 1)
                key = parts[0].strip().lower()
                val = parts[1].strip()
                
                # Check for strict keys rather than substring to avoid collisions
                if any(k in key for k in ["title", "book_title"]):
                    book_title = val
                elif key in ["author", "authors", "author_name", "by"]:
                    author_name = val
                elif "publisher" in key:
                    publisher = val
                elif "affiliation" in key or "institution" in key:
                    affiliation = val
                elif "subject" in key or "domain" in key:
                    domain = val
                    
        # If we failed to extract structured fields but have general text, let's check for "Title by Author" pattern
        if not book_title or not author_name or author_name == "Unknown Author":
            for line in lines:
                if " by " in line and ":" not in line:
                    parts = line.split(" by ", 1)
                    if len(parts[0]) > 2 and len(parts[0]) < 120 and len(parts[1]) > 2 and len(parts[1]) < 120:
                        if not book_title or book_title == "Untitled Document":
                            book_title = parts[0].strip()
                        if not author_name or author_name == "Unknown Author":
                            author_name = parts[1].strip()
                            if author_name.endswith("."):
                                author_name = author_name[:-1]
                        break

        if not book_title:
            # Look for uppercase headings or first line
            first_line = lines[0] if lines else ""
            if len(first_line) > 5 and len(first_line) < 100:
                book_title = first_line
                    
        if not author_name:
            # Guess author name from text
            author_match = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)(?: is a| is professor| publishes)\b", text)
            if author_match:
                author_name = author_match.group(1)
            else:
                author_name = "Unknown Author"
                
        isbn = isbn_candidates[0] if isbn_candidates else "Unknown ISBN"
        
        records.append({
            "author_name": author_name or "Unknown Author",
            "book_title": book_title or "Untitled Document",
            "isbn": isbn,
            "publisher": publisher or "Unknown Publisher",
            "year": year or "2024",
            "domain": domain,
            "affiliation": affiliation or "Unknown Affiliation",
            "summary": text[:200] + "..." if len(text) > 200 else text
        })
        
        return records

    def validate_and_correct(self, record: Dict[str, Any], raw_scraper: Any) -> Tuple[Dict[str, Any], bool, Optional[str]]:
        """
        Validates a single record.
        Returns:
            - The record (possibly corrected or filled)
            - bool: True if the record is complete and valid, False otherwise
            - str: A query suggestion to fetch the missing details if incomplete
        """
        # Critical fields required for academic index
        required_fields = ["author_name", "book_title", "isbn"]
        missing_fields = []
        
        for field in required_fields:
            val = record.get(field)
            if not val or val == "Unknown" or "unknown" in str(val).lower() or "untitled" in str(val).lower():
                missing_fields.append(field)
                
        # Basic ISBN validation: must be digits (possibly with hyphens/X)
        isbn = record.get("isbn")
        if isbn and isbn != "Unknown ISBN":
            clean_isbn = re.sub(r"[- ]", "", str(isbn)).upper()
            if not re.match(r"^\d{9}[\dIX]$|^\d{13}$", clean_isbn):
                # Invalid ISBN format
                missing_fields.append("isbn")
        else:
            missing_fields.append("isbn")

        if not missing_fields:
            return record, True, None
            
        # Self-correction loop trigger:
        # Formulate a search query targeted to resolve the missing fields.
        author = record.get("author_name") or "Unknown Author"
        title = record.get("book_title") or "Untitled Academic Book"
        
        query_parts = []
        if "isbn" in missing_fields:
            query_parts.append(f"ISBN number")
        if "author_name" in missing_fields:
            query_parts.append(f"author name")
        if "publisher" in missing_fields or not record.get("publisher"):
            query_parts.append(f"publisher")
            
        refinement_query = f"Find the {' and '.join(query_parts)} for the book '{title}' by {author}"
        logger.info(f"Record incomplete. Missing: {missing_fields}. Self-correction query generated: {refinement_query}")
        
        return record, False, refinement_query


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = SelfCorrectingParser(provider="mock")
    
    # Text with missing ISBN
    sample_text = "Artificial Intelligence: A Modern Approach is a textbook by Stuart Russell and Peter Norvig.\n" \
                  "It was published by Pearson in 2020. It covers agent systems, machine learning, and NLP."
                  
    records = parser.parse_with_llm(sample_text, [])
    print("Parsed Records:", records)
    
    for r in records:
        corrected, is_valid, correction_query = parser.validate_and_correct(r, None)
        print(f"Is Valid: {is_valid}")
        if not is_valid:
            print(f"Correction query: {correction_query}")
