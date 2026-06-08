import logging
from typing import List, Dict, Any
from vector_store.chroma_store import get_vector_store

logger = logging.getLogger(__name__)

class IndexerAgent:
    """Agent that stores validated academic records in the semantic vector database."""
    def __init__(self):
        self.vector_store = get_vector_store()
        logger.info("IndexerAgent initialized.")

    def index_records(self, records: List[Dict[str, Any]]) -> int:
        """Pushes clean records into the vector database."""
        if not records:
            logger.info("IndexerAgent: No records to index.")
            return 0
            
        logger.info(f"IndexerAgent: Indexing {len(records)} records...")
        try:
            self.vector_store.add_records(records)
            logger.info("IndexerAgent: Successfully indexed all records.")
            return len(records)
        except Exception as e:
            logger.error(f"IndexerAgent: Failed to index records: {e}")
            return 0
