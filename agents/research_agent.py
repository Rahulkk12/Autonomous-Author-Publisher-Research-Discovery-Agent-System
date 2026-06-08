import logging
from typing import List, Dict, Any
from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)

class ResearchAgent:
    """Agent that searches the web for academic books, authors, publishers, and ISBNs."""
    def __init__(self):
        logger.info("ResearchAgent initialized.")

    def search_web(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Queries DuckDuckGo search for relevant webpages."""
        logger.info(f"ResearchAgent: Searching web for '{query}'...")
        results = []
        try:
            with DDGS() as ddgs:
                ddg_results = list(ddgs.text(query, max_results=num_results))
                for r in ddg_results:
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", "")
                    })
        except Exception as e:
            logger.warning(f"DuckDuckGo search failed: {e}. Using simulated research fallback.")
            results = self._simulated_search(query)
            
        if not results:
            logger.info("DuckDuckGo returned 0 results. Using simulated research fallback.")
            results = self._simulated_search(query)

        logger.info(f"ResearchAgent: Discovered {len(results)} search results.")
        return results

    def _simulated_search(self, query: str) -> List[Dict[str, Any]]:
        """Simulates search results if internet access or DDG library is offline."""
        query_lower = query.lower()
        simulated_db = [
            {
                "title": "Artificial Intelligence: A Modern Approach - Stuart Russell",
                "url": "https://en.wikipedia.org/wiki/Artificial_Intelligence:_A_Modern_Approach",
                "snippet": "Artificial Intelligence: A Modern Approach (AIMA) is a university textbook on computer science written by Stuart J. Russell and Peter Norvig. Published by Pearson in 2020."
            },
            {
                "title": "MIT Press - Academic Computer Science Books",
                "url": "https://mitpress.mit.edu/books/category/computer-science",
                "snippet": "The MIT Press is a leading publisher of books on artificial intelligence, machine learning, and programming languages. Featuring authors like Harold Abelson and Gerald Jay Sussman."
            },
            {
                "title": "Introduction to Algorithms - Thomas H. Cormen",
                "url": "https://en.wikipedia.org/wiki/Introduction_to_Algorithms",
                "snippet": "Introduction to Algorithms is a book by Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, and Clifford Stein. Published by MIT Press and McGraw-Hill. ISBN: 978-0262033848."
            },
            {
                "title": "Pattern Recognition and Machine Learning - Christopher Bishop",
                "url": "https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf",
                "snippet": "This textbook for graduate students presents pattern recognition and machine learning. Published by Springer in 2006. ISBN-13: 978-0387310732."
            },
            {
                "title": "O'Reilly Media - Designing Data-Intensive Applications",
                "url": "https://www.oreilly.com/library/view/designing-data-intensive-applications/9781491903063/",
                "snippet": "Designing Data-Intensive Applications: The Big Ideas Behind Reliable, Scalable, and Maintainable Systems by Martin Kleppmann. Published by O'Reilly Media in 2017. ISBN-10: 1491903076."
            }
        ]
        
        # Filter simulated DB by query terms
        matches = []
        words = query_lower.split()
        for doc in simulated_db:
            score = sum(1 for w in words if w in doc["title"].lower() or w in doc["snippet"].lower())
            if score > 0:
                matches.append((doc, score))
                
        # Sort by match score
        matches.sort(key=lambda x: x[1], reverse=True)
        results = [m[0] for m in matches]
        
        # If no matches, return some default academic resources
        if not results:
            results = simulated_db[:3]
            
        return results
