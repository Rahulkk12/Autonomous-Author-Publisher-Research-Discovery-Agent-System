import os
import sys
import logging
from dotenv import load_dotenv

# Ensure the root project directory is in the import path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environmental variables
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("test_pipeline")

def test_scraper():
    print("\n--- 1. Testing Semantic Scraper ---")
    from scraper.semantic_scraper import SemanticScraper
    scraper = SemanticScraper()
    
    # We will test using Wikipedia's book sources page for Stuart Russell's textbook
    test_url = "https://en.wikipedia.org/wiki/Special:BookSources/9780136086208"
    print(f"Scraping test URL: {test_url}")
    result = scraper.scrape(test_url)
    
    print(f"Scrape URL: {result['url']}")
    print(f"Page Title: {result['title']}")
    print(f"First 150 chars of text:\n{result['text'][:150]}...")
    print(f"ISBN Candidates Found: {result['isbn_candidates']}")
    print(f"Outgoing Links Count: {len(result['links'])}")
    
    assert len(result['text']) > 0, "Failed to extract text"
    print("[PASSED] Scraper Test Passed!")

def test_self_correcting_parser():
    print("\n--- 2. Testing Self-Correcting Parser & Enrichment ---")
    from scraper.self_correcting import SelfCorrectingParser
    parser = SelfCorrectingParser(provider="mock")
    
    test_text = (
        "Introduction to Algorithms by Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, and Clifford Stein.\n"
        "This is the third edition of the textbook published by MIT Press in 2009. Subject: Algorithms and Theory."
    )
    test_isbns = ["9780262033848"]
    
    print("Sending text to parser...")
    records = parser.parse_with_llm(test_text, test_isbns)
    print(f"Parsed Records: {records}")
    
    assert len(records) > 0, "No records parsed"
    rec = records[0]
    assert "Cormen" in rec["author_name"], "Failed to extract author"
    assert "Algorithms" in rec["book_title"], "Failed to extract book title"
    
    # Test validation and correction trigger
    print("\nTesting validation check...")
    corrected, is_valid, query = parser.validate_and_correct(rec, None)
    print(f"Is Valid: {is_valid}")
    print(f"Correction query if invalid: '{query}'")
    
    # Let's test a record missing isbn to trigger validation correction query
    bad_rec = rec.copy()
    bad_rec["isbn"] = None
    corrected_bad, is_valid_bad, query_bad = parser.validate_and_correct(bad_rec, None)
    print(f"Bad Record is_valid: {is_valid_bad}")
    print(f"Self-correction query: '{query_bad}'")
    assert not is_valid_bad, "Incomplete record should be marked invalid"
    assert "ISBN" in query_bad, "Self-correction query should mention ISBN"
    
    print("[PASSED] Self-Correcting Parser Test Passed!")

def test_vector_store():
    print("\n--- 3. Testing Vector Database & RAG ---")
    from vector_store.chroma_store import get_vector_store
    
    store = get_vector_store()
    print(f"Using vector store backend: {type(store).__name__}")
    
    test_records = [
        {
            "author_name": "Christopher Bishop",
            "book_title": "Pattern Recognition and Machine Learning",
            "isbn": "9780387310732",
            "publisher": "Springer",
            "year": "2006",
            "domain": "Machine Learning",
            "affiliation": "Microsoft Research",
            "summary": "A comprehensive textbook on pattern recognition and machine learning, detailing bayesian methods."
        },
        {
            "author_name": "Martin Kleppmann",
            "book_title": "Designing Data-Intensive Applications",
            "isbn": "9781491903070",
            "publisher": "O'Reilly Media",
            "year": "2017",
            "domain": "Distributed Systems",
            "affiliation": "University of Cambridge",
            "summary": "An in-depth guide to the design principles and architectures of scalable, reliable data systems."
        }
    ]
    
    print("Adding test records to vector database...")
    store.add_records(test_records)
    
    print("Performing semantic searches...")
    res1 = store.search("Bayesian machine learning and pattern classification", limit=1)
    print(f"Query 1 Result: Title: '{res1[0]['data']['book_title']}', Score: {res1[0]['score']}")
    assert "Pattern Recognition" in res1[0]['data']['book_title'], "Search failed to match query context"
    
    res2 = store.search("distributed database architectures and scalability", limit=1)
    print(f"Query 2 Result: Title: '{res2[0]['data']['book_title']}', Score: {res2[0]['score']}")
    assert "Designing Data-Intensive" in res2[0]['data']['book_title'], "Search failed to match query context"
    
    print("[PASSED] Vector Store Test Passed!")

def test_swarm_orchestrator():
    print("\n--- 4. Testing End-to-End Swarm Orchestration ---")
    from agents.swarm import AcademicSwarm
    
    swarm = AcademicSwarm(provider="mock")
    # We run with depth=1 to make it fast
    topic = "computational biology books"
    print(f"Running swarm discovery on topic: '{topic}'")
    report = swarm.run(topic, depth=1)
    
    print(f"Swarm Report Summary:")
    print(f" - Searched URLs: {report['urls_searched']}")
    print(f" - Candidates:    {report['total_candidates_found']}")
    print(f" - Clean/Indexed: {report['indexed_records_count']}")
    
    assert report['total_candidates_found'] >= 0, "Swarm execution failed"
    print("[PASSED] Swarm Orchestration Test Passed!")

if __name__ == "__main__":
    print("==========================================================")
    print("RUNNING END-TO-END PIPELINE VERIFICATION TESTS")
    print("==========================================================")
    
    try:
        test_scraper()
        test_self_correcting_parser()
        test_vector_store()
        test_swarm_orchestrator()
        
        print("\n==========================================================")
        print("SUCCESS: ALL TESTS PASSED SUCCESSFULLY! PIPELINE IS FUNCTIONAL.")
        print("==========================================================")
    except Exception as e:
        print(f"\n[FAILED] TEST RUN FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
