import sys
import os
import json
import logging
from typing import Dict, Any, List

# Load env variables
from dotenv import load_dotenv
load_dotenv()

# Setup logging to stderr because stdout is used for JSON-RPC communication in MCP stdio mode!
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr
)
logger = logging.getLogger("mcp_server")

# Try to import our business modules
try:
    from vector_store.chroma_store import get_vector_store
    from agents.swarm import AcademicSwarm
except ImportError as e:
    logger.error(f"Failed to import business modules: {e}")
    sys.exit(1)

# Check if FastMCP is available from the 'mcp' package
try:
    from mcp.server.fastmcp import FastMCP
    HAS_FASTMCP = True
except ImportError:
    HAS_FASTMCP = False

# Fallback: if FastMCP is not installed or errors out, we will implement a custom stdio JSON-RPC loop.
# Let's define the business logic functions first

def tool_research_topic(topic: str, depth: int = 3) -> str:
    """Discovers, scrapes, validates, and indexes academic records on a given topic."""
    logger.info(f"MCP Tool 'research_topic' called with topic='{topic}', depth={depth}")
    try:
        swarm = AcademicSwarm(provider="mock") # Use mock LLM/Embeddings or env-configured defaults
        report = swarm.run(topic, depth=depth)
        summary = (
            f"Swarm Run Complete for topic '{topic}':\n"
            f"- Candidates Found: {report['total_candidates_found']}\n"
            f"- Validated Clean Records: {report['validated_clean_records']}\n"
            f"- Indexed Records: {report['indexed_records_count']}\n"
            f"- Sources Searched: {', '.join(report['urls_searched'])}"
        )
        return summary
    except Exception as e:
        logger.error(f"Error in research_topic: {e}")
        return f"Error running swarm: {str(e)}"

def tool_query_database(query: str, limit: int = 5) -> str:
    """Semantic vector search RAG interface to find authors, publishers, books, and ISBNs."""
    logger.info(f"MCP Tool 'query_database' called with query='{query}', limit={limit}")
    try:
        store = get_vector_store()
        hits = store.search(query, limit=limit)
        if not hits:
            return f"No records found in database matching: '{query}'"
            
        lines = [f"Semantic Search Results for query '{query}':"]
        for i, hit in enumerate(hits):
            data = hit["data"]
            lines.append(
                f"\n[{i+1}] Title: {data.get('book_title')}\n"
                f"    Author: {data.get('author_name')}\n"
                f"    ISBN: {data.get('isbn')}\n"
                f"    Publisher: {data.get('publisher')} ({data.get('year')})\n"
                f"    Domain/Subject: {data.get('domain')}\n"
                f"    Affiliation: {data.get('affiliation')}\n"
                f"    Summary: {data.get('summary')}\n"
                f"    Source: {data.get('source_url', 'Direct Entry')}\n"
                f"    Match Confidence Score: {hit['score']}"
            )
        return "\n".join(lines)
    except Exception as e:
        logger.error(f"Error in query_database: {e}")
        return f"Error querying database: {str(e)}"

def tool_get_stats() -> str:
    """Retrieves the count of academic records currently in the vector store."""
    logger.info("MCP Tool 'get_stats' called.")
    try:
        store = get_vector_store()
        records = store.get_all()
        return f"Database current contains {len(records)} indexed academic records."
    except Exception as e:
        logger.error(f"Error in get_stats: {e}")
        return f"Error fetching stats: {str(e)}"

def tool_route_query(query: str) -> str:
    """Intelligently routes a query to either database lookup or web discovery agents."""
    logger.info(f"MCP Tool 'route_query' called with query='{query}'")
    query_lower = query.lower()
    
    # Simple semantic context routing heuristic
    search_keywords = ["find", "search", "show", "query", "who is", "what books", "get me", "lookup", "history", "database", "exist"]
    research_keywords = ["discover", "research", "scrape", "crawl", "find new", "search the web", "look up web", "collect", "index new"]
    
    is_search = any(kw in query_lower for kw in search_keywords)
    is_research = any(kw in query_lower for kw in research_keywords)
    
    if is_research and not is_search:
        logger.info("Routing query to: Web Research & Discovery Agents")
        # Extract topic from query
        topic = query
        for kw in research_keywords:
            if query_lower.startswith(kw):
                topic = query[len(kw):].strip()
                break
        return f"[Routed to ResearchAgent] Starting web discovery pipeline for topic: '{topic}'\n\n" + tool_research_topic(topic, depth=3)
    else:
        logger.info("Routing query to: Semantic Vector DB Search")
        return f"[Routed to Indexer/QueryAgent] Querying vector store for: '{query}'\n\n" + tool_query_database(query)


# Start FastMCP server if available
if HAS_FASTMCP:
    logger.info("Initializing MCP Server using FastMCP SDK")
    mcp_app = FastMCP("AuthorPublisherAgentSystem")

    @mcp_app.tool()
    def research_topic(topic: str, depth: int = 3) -> str:
        """Discovers, scrapes, validates, and indexes academic records on a given topic."""
        return tool_research_topic(topic, depth)

    @mcp_app.tool()
    def query_database(query: str, limit: int = 5) -> str:
        """Semantic vector search RAG interface to find authors, publishers, books, and ISBNs."""
        return tool_query_database(query, limit)

    @mcp_app.tool()
    def get_stats() -> str:
        """Retrieves the count of academic records currently in the vector store."""
        return tool_get_stats()

    @mcp_app.tool()
    def route_query(query: str) -> str:
        """Intelligently routes a query to either database lookup or web discovery agents."""
        return tool_route_query(query)

    def main():
        mcp_app.run()

else:
    # Custom stdio JSON-RPC 2.0 loop implementation
    logger.info("Initializing Custom stdio JSON-RPC MCP Server")
    
    def send_response(response_id: Any, result: Any = None, error: Any = None):
        response = {"jsonrpc": "2.0", "id": response_id}
        if error:
            response["error"] = error
        else:
            response["result"] = result
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()

    def main():
        logger.info("MCP stdio loop started. Waiting for requests...")
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                    
                request = json.loads(line)
                req_id = request.get("id")
                method = request.get("method")
                params = request.get("params", {})

                if method == "initialize":
                    # Send capabilities list
                    send_response(req_id, {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {}
                        },
                        "serverInfo": {
                            "name": "AuthorPublisherAgentSystem",
                            "version": "1.0.0"
                        }
                    })
                elif method == "tools/list":
                    # Send list of tools
                    send_response(req_id, {
                        "tools": [
                            {
                                "name": "research_topic",
                                "description": "Discovers, scrapes, validates, and indexes academic records on a topic.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "topic": {"type": "string", "description": "Topic or field of books to find"},
                                        "depth": {"type": "integer", "description": "Number of pages to scrape", "default": 3}
                                    },
                                    "required": ["topic"]
                                }
                            },
                            {
                                "name": "query_database",
                                "description": "Semantic vector search RAG interface to find authors, publishers, books, and ISBNs.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string", "description": "Natural language search string"},
                                        "limit": {"type": "integer", "description": "Max number of results to return", "default": 5}
                                    },
                                    "required": ["query"]
                                }
                            },
                            {
                                "name": "get_stats",
                                "description": "Retrieves the count of academic records currently in the vector store.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {}
                                }
                            },
                            {
                                "name": "route_query",
                                "description": "Intelligently routes a query to either database lookup or web discovery agents.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string", "description": "User question or command"}
                                    },
                                    "required": ["query"]
                                }
                            }
                        ]
                    })
                elif method == "tools/call":
                    tool_name = params.get("name")
                    args = params.get("arguments", {})
                    
                    result_text = ""
                    if tool_name == "research_topic":
                        result_text = tool_research_topic(args.get("topic"), args.get("depth", 3))
                    elif tool_name == "query_database":
                        result_text = tool_query_database(args.get("query"), args.get("limit", 5))
                    elif tool_name == "get_stats":
                        result_text = tool_get_stats()
                    elif tool_name == "route_query":
                        result_text = tool_route_query(args.get("query"))
                    else:
                        send_response(req_id, error={"code": -32601, "message": f"Method not found: {tool_name}"})
                        continue

                    send_response(req_id, {
                        "content": [
                            {"type": "text", "text": result_text}
                        ]
                    })
                elif method == "ping":
                    send_response(req_id, "pong")
                else:
                    # Generic response to standard JSON-RPC
                    send_response(req_id, error={"code": -32601, "message": f"Method not found: {method}"})
            except Exception as e:
                logger.error(f"Error in stdio loop: {e}")
                
if __name__ == "__main__":
    main()
