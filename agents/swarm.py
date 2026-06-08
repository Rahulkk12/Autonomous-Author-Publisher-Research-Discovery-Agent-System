import logging
from typing import Dict, Any, List
from agents.research_agent import ResearchAgent
from agents.scraper_agent import ScraperAgent
from agents.validator_agent import ValidatorAgent
from agents.indexer_agent import IndexerAgent

logger = logging.getLogger(__name__)

class AcademicSwarm:
    """Orchestrates the multi-agent pipeline: Research -> Scrape -> Validate -> Index."""
    def __init__(self, provider: str = "mock"):
        self.provider = provider
        self.researcher = ResearchAgent()
        self.scraper = ScraperAgent(provider=provider)
        self.validator = ValidatorAgent(provider=provider)
        self.indexer = IndexerAgent()
        logger.info(f"AcademicSwarm initialized with LLM provider: {provider}")

    def run(self, topic: str, depth: int = 5) -> Dict[str, Any]:
        """Runs the complete multi-agent pipeline for a given research topic."""
        logger.info(f"\n{'='*20} STARTING SWARM RUN: {topic.upper()} (Depth={depth}) {'='*20}")
        
        # Step 1: Research (Web Search)
        search_results = self.researcher.search_web(topic, num_results=depth)
        
        # Step 2: Scraping & Semantic Extraction
        all_candidates = []
        for i, res in enumerate(search_results):
            url = res["url"]
            logger.info(f"Swarm: [{i+1}/{len(search_results)}] Scraping URL: {url}")
            records = self.scraper.scrape_url(url)
            if records:
                all_candidates.extend(records)
                
        logger.info(f"Swarm: Gathered {len(all_candidates)} candidates across all scraped sources.")

        # Step 3: Validation & Self-Correction
        # Pass researcher and scraper references to enable the self-correcting lookup loop
        logger.info("Swarm: Initiating validation and self-correcting pipeline...")
        clean_records = self.validator.validate_records(
            all_candidates, 
            researcher=self.researcher, 
            scraper=self.scraper
        )
        logger.info(f"Swarm: Validation complete. {len(clean_records)} clean records ready for indexing.")

        # Step 4: Indexing in Vector DB
        indexed_count = self.indexer.index_records(clean_records)
        
        # Build execution report
        report = {
            "topic": topic,
            "urls_searched": [r["url"] for r in search_results],
            "total_candidates_found": len(all_candidates),
            "validated_clean_records": len(clean_records),
            "indexed_records_count": indexed_count,
            "records": clean_records
        }
        
        logger.info(f"{'='*20} SWARM RUN COMPLETED {'='*20}\n")
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    swarm = AcademicSwarm(provider="mock")
    res = swarm.run("AI textbooks published after 2020", depth=2)
    print("Swarm run summary:")
    print(f"Candidates found: {res['total_candidates_found']}")
    print(f"Indexed records: {res['indexed_records_count']}")
