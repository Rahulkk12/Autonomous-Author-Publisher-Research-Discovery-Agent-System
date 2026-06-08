import sys
import os
import argparse
import logging
from dotenv import load_dotenv

# Set logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("main_orchestrator")

load_dotenv()

def run_swarm_cli(topic: str, depth: int, provider: str):
    """Executes the swarm pipeline via CLI and prints progress."""
    from agents.swarm import AcademicSwarm
    
    print("\n" + "="*80)
    print(f"INITIALIZING ACADEMIC SWARM PIPELINE FOR TOPIC: '{topic.upper()}'")
    print(f"   Provider: {provider} | Depth: {depth}")
    print("="*80 + "\n")
    
    swarm = AcademicSwarm(provider=provider)
    report = swarm.run(topic, depth=depth)
    
    print("\n" + "="*80)
    print("SWARM REPORT SUMMARY")
    print("="*80)
    print(f"Topic Investigated:   {report['topic']}")
    print(f"Total Sources Crawled: {len(report['urls_searched'])}")
    print(f"Candidates Found:      {report['total_candidates_found']}")
    print(f"Validated & Cleaned:  {report['validated_clean_records']}")
    print(f"Indexed in Vector DB:  {report['indexed_records_count']}")
    
    print("\nIndexed Academic Records Detail:")
    for idx, record in enumerate(report["records"]):
        print(f"\n  [{idx+1}] Title:     {record.get('book_title')}")
        print(f"      Author:    {record.get('author_name')}")
        print(f"      ISBN:      {record.get('isbn')}")
        print(f"      Publisher: {record.get('publisher')} ({record.get('year')})")
        print(f"      Domain:    {record.get('domain')}")
        print(f"      Source:    {record.get('source_url')}")
    print("="*80 + "\n")

def run_search_cli(query: str, limit: int, provider: str):
    """Performs a semantic vector search and LLM-RAG synthesis from the CLI."""
    from api.app import synthesize_answer
    from vector_store.chroma_store import get_vector_store
    
    print("\n" + "="*80)
    print(f"EXECUTING SEMANTIC VECTOR DB SEARCH: '{query}'")
    print("="*80 + "\n")
    
    store = get_vector_store()
    hits = store.search(query, limit=limit)
    
    print(f"Retrieved {len(hits)} matching records from vector store.\n")
    
    print("Synthesizing Answer:")
    answer = synthesize_answer(query, hits, provider=provider)
    print(f"\n{answer}\n")
    
    print("="*80)
    print("MATCHED DATABASE RECORDS")
    print("="*80)
    for i, hit in enumerate(hits):
        data = hit["data"]
        print(f"[{i+1}] Title:     {data.get('book_title')}")
        print(f"    Author:    {data.get('author_name')}")
        print(f"    ISBN:      {data.get('isbn')}")
        print(f"    Publisher: {data.get('publisher')} ({data.get('year')})")
        print(f"    Score:     {hit['score']}")
        print(f"    Summary:   {data.get('summary')[:120]}...\n")
    print("="*80 + "\n")

def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Author-Publisher Research & Discovery Agent System - CLI & Service Manager"
    )
    
    # CLI options
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-swarm", type=str, help="Research, scrape, validate and index a topic")
    group.add_argument("--search", type=str, help="Semantic vector search natural language query")
    group.add_argument("--start-api", action="store_true", help="Start the FastAPI REST API server")
    group.add_argument("--start-mcp", action="store_true", help="Start the Model Context Protocol stdio server")
    
    # Configuration options
    parser.add_argument("--depth", type=int, default=3, help="Search depth/number of organic urls to scrape (default: 3)")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "openai", "gemini"], 
                        help="LLM & embeddings provider to use (default: mock)")
    
    args = parser.parse_args()
    
    if args.run_swarm:
        run_swarm_cli(args.run_swarm, args.depth, args.provider)
    elif args.search:
        run_search_cli(args.search, args.depth, args.provider) # using depth argument as default limit in search
    elif args.start_api:
        import uvicorn
        port = int(os.getenv("API_PORT", 8000))
        host = os.getenv("API_HOST", "127.0.0.1")
        logger.info(f"Starting API Server on http://{host}:{port}")
        uvicorn.run("api.app:app", host=host, port=port, reload=False)
    elif args.start_mcp:
        logger.info("Starting MCP stdio Server...")
        from mcp_server import main as mcp_main
        mcp_main()

if __name__ == "__main__":
    main()
