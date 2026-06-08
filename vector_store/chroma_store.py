import os
import json
import logging
import math
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Try importing numpy for vector calculations
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Try importing chromadb
try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False

# Try importing SentenceTransformers for local embedding fallback
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

# Try importing LangChain embeddings
try:
    from langchain_openai import OpenAIEmbeddings
    HAS_OPENAI_EMB = True
except ImportError:
    HAS_OPENAI_EMB = False

try:
    from langchain_google_genai import GoogleGenAIEmbeddings
    HAS_GEMINI_EMB = True
except ImportError:
    HAS_GEMINI_EMB = False


class LocalEmbedder:
    """Helper class to generate embeddings locally using SentenceTransformers or a simple fallback."""
    def __init__(self, provider: str = "local"):
        self.provider = provider
        self.model = None
        
        if provider == "openai" and HAS_OPENAI_EMB and os.getenv("OPENAI_API_KEY"):
            try:
                self.model = OpenAIEmbeddings()
                logger.info("Using OpenAI Embeddings")
                return
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI Embeddings: {e}. Falling back.")
                
        if provider == "gemini" and HAS_GEMINI_EMB and os.getenv("GEMINI_API_KEY"):
            try:
                self.model = GoogleGenAIEmbeddings(model="models/embedding-001")
                logger.info("Using Gemini Embeddings")
                return
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini Embeddings: {e}. Falling back.")

        # Local fallback
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("Using local SentenceTransformer (all-MiniLM-L6-v2) for embeddings.")
                self.provider = "local"
            except Exception as e:
                logger.warning(f"Failed to initialize SentenceTransformer: {e}. Using mock embedding.")
                self.model = None
        else:
            logger.warning("SentenceTransformers not available. Using mock embeddings.")

    def embed_query(self, text: str) -> List[float]:
        if self.model:
            try:
                if isinstance(self.model, SentenceTransformer):
                    return self.model.encode(text).tolist()
                else:
                    return self.model.embed_query(text)
            except Exception as e:
                logger.error(f"Error generating embedding: {e}")
        
        # Simple mock embedding (deterministically hash text to 128 float values)
        return self._mock_embed(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.model:
            try:
                if isinstance(self.model, SentenceTransformer):
                    return self.model.encode(texts).tolist()
                else:
                    return self.model.embed_documents(texts)
            except Exception as e:
                logger.error(f"Error generating list of embeddings: {e}")
                
        return [self._mock_embed(t) for t in texts]

    def _mock_embed(self, text: str) -> List[float]:
        """Simple TF-like hash embedding for fallback testing without external models."""
        dims = 128
        vec = [0.0] * dims
        for i, char in enumerate(text):
            idx = (ord(char) + i) % dims
            vec[idx] += 1.0
        # Normalize
        norm = math.sqrt(sum(x*x for x in vec))
        if norm > 0:
            vec = [x/norm for x in vec]
        return vec


class BaseVectorStore:
    def add_records(self, records: List[Dict[str, Any]]):
        raise NotImplementedError
        
    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def get_all(self) -> List[Dict[str, Any]]:
        raise NotImplementedError


class ChromaVectorStore(BaseVectorStore):
    def __init__(self, db_dir: str, embedder: LocalEmbedder):
        self.db_dir = db_dir
        self.embedder = embedder
        logger.info(f"Initializing ChromaDB persistent client at {db_dir}")
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(
            name="academic_records",
            metadata={"hnsw:space": "cosine"}
        )

    def add_records(self, records: List[Dict[str, Any]]):
        if not records:
            return
            
        ids = []
        documents = []
        metadatas = []
        embeddings = []
        
        for idx, rec in enumerate(records):
            # Form clean ID
            rec_id = rec.get("isbn") or rec.get("id") or f"rec_{rec.get('author_name', 'unknown')}_{rec.get('book_title', 'unknown')}_{idx}"
            rec_id = rec_id.replace(" ", "_").replace("/", "_")
            
            # Stringify for indexing
            doc_str = f"Author: {rec.get('author_name', 'N/A')}\n" \
                      f"Title: {rec.get('book_title', 'N/A')}\n" \
                      f"ISBN: {rec.get('isbn', 'N/A')}\n" \
                      f"Publisher: {rec.get('publisher', 'N/A')}\n" \
                      f"Year: {rec.get('year', 'N/A')}\n" \
                      f"Subject/Domain: {rec.get('domain', 'N/A')}\n" \
                      f"Affiliation: {rec.get('affiliation', 'N/A')}\n" \
                      f"Summary: {rec.get('summary', '')}"
                      
            # Prepare metadata
            metadata = {
                "author_name": str(rec.get("author_name") or ""),
                "book_title": str(rec.get("book_title") or ""),
                "isbn": str(rec.get("isbn") or ""),
                "publisher": str(rec.get("publisher") or ""),
                "year": str(rec.get("year") or ""),
                "domain": str(rec.get("domain") or ""),
                "affiliation": str(rec.get("affiliation") or ""),
                "summary": str(rec.get("summary") or "")
            }
            
            ids.append(rec_id)
            documents.append(doc_str)
            metadatas.append(metadata)
            embeddings.append(self.embedder.embed_query(doc_str))
            
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )
        logger.info(f"Successfully added {len(records)} records to ChromaDB.")

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        query_embedding = self.embedder.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit
        )
        
        hits = []
        if results and results.get("metadatas") and len(results["metadatas"]) > 0:
            metadatas = results["metadatas"][0]
            ids = results["ids"][0]
            distances = results.get("distances", [[]])[0] if results.get("distances") else [0.0] * len(metadatas)
            
            for m, r_id, dist in zip(metadatas, ids, distances):
                # Chroma cosine distance is 1 - similarity. Let's return score as similarity.
                similarity = 1.0 - dist if dist is not None else 0.0
                hits.append({
                    "id": r_id,
                    "score": round(similarity, 4),
                    "data": m
                })
        return hits

    def get_all(self) -> List[Dict[str, Any]]:
        results = self.collection.get()
        records = []
        if results and results.get("metadatas"):
            for r_id, metadata in zip(results["ids"], results["metadatas"]):
                records.append({
                    "id": r_id,
                    "data": metadata
                })
        return records


class JSONVectorStore(BaseVectorStore):
    """Fallback database storing embeddings & metadata in a JSON file, calculating similarity in memory."""
    def __init__(self, db_dir: str, embedder: LocalEmbedder):
        self.db_dir = db_dir
        self.embedder = embedder
        self.filepath = os.path.join(db_dir, "vector_store.json")
        os.makedirs(db_dir, exist_ok=True)
        
        self.records = []
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.records = json.load(f)
                logger.info(f"Loaded {len(self.records)} records from JSON vector store.")
            except Exception as e:
                logger.error(f"Error loading JSON vector store: {e}")
                self.records = []
        else:
            self.records = []

    def save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.records, f, indent=2)
            logger.info(f"Saved {len(self.records)} records to JSON vector store.")
        except Exception as e:
            logger.error(f"Error saving JSON vector store: {e}")

    def add_records(self, records: List[Dict[str, Any]]):
        for idx, rec in enumerate(records):
            rec_id = rec.get("isbn") or rec.get("id") or f"rec_{rec.get('author_name', 'unknown')}_{rec.get('book_title', 'unknown')}_{idx}"
            rec_id = rec_id.replace(" ", "_").replace("/", "_")
            
            doc_str = f"Author: {rec.get('author_name', 'N/A')}\n" \
                      f"Title: {rec.get('book_title', 'N/A')}\n" \
                      f"ISBN: {rec.get('isbn', 'N/A')}\n" \
                      f"Publisher: {rec.get('publisher', 'N/A')}\n" \
                      f"Year: {rec.get('year', 'N/A')}\n" \
                      f"Subject/Domain: {rec.get('domain', 'N/A')}\n" \
                      f"Affiliation: {rec.get('affiliation', 'N/A')}\n" \
                      f"Summary: {rec.get('summary', '')}"
                      
            embedding = self.embedder.embed_query(doc_str)
            
            # Remove duplicate IDs if they exist
            self.records = [r for r in self.records if r["id"] != rec_id]
            
            self.records.append({
                "id": rec_id,
                "embedding": embedding,
                "metadata": rec
            })
            
        self.save()

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        if HAS_NUMPY:
            n1 = np.array(v1)
            n2 = np.array(v2)
            denom = np.linalg.norm(n1) * np.linalg.norm(n2)
            if denom == 0:
                return 0.0
            return float(np.dot(n1, n2) / denom)
        else:
            # Native python fallback
            dot_product = sum(x*y for x, y in zip(v1, v2))
            norm_a = math.sqrt(sum(x*x for x in v1))
            norm_b = math.sqrt(sum(x*x for x in v2))
            if norm_a * norm_b == 0:
                return 0.0
            return dot_product / (norm_a * norm_b)

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        query_emb = self.embedder.embed_query(query)
        scored_records = []
        
        for r in self.records:
            sim = self._cosine_similarity(query_emb, r["embedding"])
            scored_records.append({
                "id": r["id"],
                "score": round(sim, 4),
                "data": r["metadata"]
            })
            
        scored_records.sort(key=lambda x: x["score"], reverse=True)
        return scored_records[:limit]

    def get_all(self) -> List[Dict[str, Any]]:
        return [{"id": r["id"], "data": r["metadata"]} for r in self.records]


def get_vector_store() -> BaseVectorStore:
    """Detects capabilities and returns the best vector store."""
    db_dir = os.getenv("VECTOR_DB_DIR", "./db_vector")
    provider = os.getenv("EMBEDDING_PROVIDER", "local")
    
    embedder = LocalEmbedder(provider=provider)
    
    if HAS_CHROMA:
        try:
            return ChromaVectorStore(db_dir, embedder)
        except Exception as e:
            logger.warning(f"Failed to start ChromaDB client: {e}. Falling back to JSON vector store.")
            
    return JSONVectorStore(db_dir, embedder)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    store = get_vector_store()
    print(f"Initialized Vector Store backend: {type(store).__name__}")
    
    # Test record
    test_rec = {
        "author_name": "Stuart Russell",
        "book_title": "Artificial Intelligence: A Modern Approach",
        "isbn": "978-0136086208",
        "publisher": "Pearson",
        "year": "2020",
        "domain": "Artificial Intelligence",
        "affiliation": "UC Berkeley",
        "summary": "The leading textbook in artificial intelligence, covering agent models, search, reasoning, and machine learning."
    }
    
    store.add_records([test_rec])
    results = store.search("AI textbooks published after 2018", limit=2)
    print("Search Results:")
    for r in results:
        print(f"- ID: {r['id']}, Score: {r['score']}, Title: {r['data']['book_title']}")
