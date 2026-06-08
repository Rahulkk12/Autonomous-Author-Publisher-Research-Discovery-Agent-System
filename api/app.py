import os
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from dotenv import load_dotenv

from vector_store.chroma_store import get_vector_store
from agents.swarm import AcademicSwarm

# Import LLM components for RAG synthesis
try:
    from langchain_openai import ChatOpenAI
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Autonomous Author-Publisher Research & Discovery API",
    description="REST API for New Edge SoftSol's academic discovery and indexing system.",
    version="1.0.0"
)

# Shared vector store instance
vector_store = get_vector_store()

# Input Models
class DiscoverRequest(BaseModel):
    topic: str
    depth: Optional[int] = 5
    provider: Optional[str] = "mock"

class SearchRequest(BaseModel):
    query: str
    limit: Optional[int] = 5
    provider: Optional[str] = "mock"


# Synthesize RAG Answer
def synthesize_answer(query: str, hits: List[Dict[str, Any]], provider: str = "mock") -> str:
    """Takes semantic search hits and synthesizes a natural language response."""
    if not hits:
        return "No relevant academic records were found in the database for your query."

    # Format the context
    context_items = []
    for hit in hits:
        data = hit["data"]
        context_items.append(
            f"- Title: {data.get('book_title', 'N/A')}\n"
            f"  Author(s): {data.get('author_name', 'N/A')}\n"
            f"  ISBN: {data.get('isbn', 'N/A')}\n"
            f"  Publisher: {data.get('publisher', 'N/A')}\n"
            f"  Year: {data.get('year', 'N/A')}\n"
            f"  Domain: {data.get('domain', 'N/A')}\n"
            f"  Affiliation: {data.get('affiliation', 'N/A')}\n"
            f"  Summary: {data.get('summary', 'N/A')}\n"
        )
    context_str = "\n".join(context_items)

    api_provider = os.getenv("LLM_PROVIDER", provider)
    
    if HAS_LANGCHAIN and api_provider != "mock":
        llm = None
        if api_provider == "openai" and os.getenv("OPENAI_API_KEY"):
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
        elif api_provider == "gemini" and os.getenv("GEMINI_API_KEY"):
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)

        if llm:
            try:
                prompt = ChatPromptTemplate.from_template(
                    "You are an expert academic research assistant.\n"
                    "Use the following search results from the database to answer the user's query.\n"
                    "If the answer cannot be found in the results, state that clearly.\n\n"
                    "Search Results:\n"
                    "{context}\n\n"
                    "User Query: {query}\n\n"
                    "Answer the query comprehensively. Cite the author, book title, and ISBN in your response."
                )
                chain = prompt | llm
                response = chain.invoke({"context": context_str, "query": query})
                return response.content
            except Exception as e:
                logger.error(f"RAG synthesis error: {e}. Falling back to rule-based response.")

    # Rule-based fallback synthesis
    response_lines = [
        f"Based on the database records, here are the details related to your query '{query}':\n"
    ]
    for hit in hits:
        data = hit["data"]
        response_lines.append(
            f"- '{data.get('book_title')}' by {data.get('author_name')} (ISBN: {data.get('isbn')}). "
            f"Published by {data.get('publisher')} in {data.get('year')}. "
            f"Field: {data.get('domain')}. Affiliation: {data.get('affiliation')}.\n"
            f"  Summary: {data.get('summary')}"
        )
    return "\n".join(response_lines)


@app.get("/health")
def health_check():
    """Returns the service health status and vector store type."""
    return {
        "status": "healthy",
        "vector_store_backend": type(vector_store).__name__,
        "providers_loaded": {
            "langchain": HAS_LANGCHAIN,
            "openai_api_key_set": bool(os.getenv("OPENAI_API_KEY")),
            "gemini_api_key_set": bool(os.getenv("GEMINI_API_KEY"))
        }
    }

@app.post("/discover")
def discover_topic(request: DiscoverRequest):
    """Triggers the agent swarm to discover and index academic records."""
    try:
        swarm = AcademicSwarm(provider=request.provider)
        report = swarm.run(request.topic, depth=request.depth)
        return {
            "message": "Swarm discovery run completed successfully.",
            "report": {
                "topic": report["topic"],
                "total_candidates_found": report["total_candidates_found"],
                "validated_clean_records": report["validated_clean_records"],
                "indexed_records_count": report["indexed_records_count"],
                "urls_searched": report["urls_searched"]
            }
        }
    except Exception as e:
        logger.error(f"Swarm discovery failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
def search_records(request: SearchRequest):
    """Executes a semantic vector search and returns an LLM-synthesized answer."""
    try:
        hits = vector_store.search(request.query, limit=request.limit)
        answer = synthesize_answer(request.query, hits, provider=request.provider)
        return {
            "query": request.query,
            "synthesized_answer": answer,
            "results": hits
        }
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/records")
def get_all_records():
    """Retrieves all currently indexed records in the vector database."""
    try:
        records = vector_store.get_all()
        return {
            "count": len(records),
            "records": records
        }
    except Exception as e:
        logger.error(f"Failed to fetch records: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
