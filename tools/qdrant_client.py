"""Qdrant vector store client — indexing and retrieval for all financial documents."""
from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Tell tiktoken to use a local cache directory so it never needs to download
# the encoding file at runtime. The file is pre-cached by running:
#   python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
_tiktoken_cache = os.path.expanduser("~/.tiktoken")
os.makedirs(_tiktoken_cache, exist_ok=True)
os.environ.setdefault("TIKTOKEN_CACHE_DIR", _tiktoken_cache)

from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

COLLECTION_NAME = "mgmt_credibility"
EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_DIM = 1536
CHUNK_SIZE = 2000    # ~512 tokens
CHUNK_OVERLAP = 256  # ~64 tokens


def _qdrant_url() -> str:
    url = os.environ.get("QDRANT_URL", "").strip()
    if not url:
        raise ValueError("QDRANT_URL is not set. Add it to your .env file.")
    if "your-cluster" in url:
        raise ValueError(
            "QDRANT_URL is still set to the placeholder value. "
            "Replace 'your-cluster.qdrant.io' with your actual Qdrant cluster URL from cloud.qdrant.io."
        )
    return url


def _qdrant_api_key() -> str:
    return os.environ.get("QDRANT_API_KEY", "").strip()


def get_client() -> QdrantClient:
    try:
        return QdrantClient(url=_qdrant_url(), api_key=_qdrant_api_key())
    except Exception as e:
        if "nodename nor servname" in str(e) or "Name or service not known" in str(e):
            raise ConnectionError(
                f"Cannot connect to Qdrant — hostname could not be resolved. "
                f"Check that QDRANT_URL in your .env is correct. Got: {_qdrant_url()}"
            ) from e
        raise


def get_embeddings():
    """Return an OpenAIEmbeddings instance with aggressive retry/timeout settings."""
    # Lazy import so tiktoken is only loaded after the cache dir is set above
    from langchain_openai import OpenAIEmbeddings
    try:
        return OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            max_retries=5,        # retry up to 5 times on transient errors
            request_timeout=60,   # 60-second timeout per request
        )
    except Exception as e:
        if "openaipublic" in str(e) or "tiktoken" in str(e) or "cl100k" in str(e):
            raise RuntimeError(
                "tiktoken could not download its encoding file. "
                "Run this once in your terminal to pre-cache it:\n"
                "  python -c \"import tiktoken; tiktoken.get_encoding('cl100k_base')\"\n"
                "Or manually download it:\n"
                "  mkdir -p ~/.tiktoken && curl -L "
                "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken "
                "-o ~/.tiktoken/9b5ad71b2ce5302211f9c61530b329a4922fc6a4fcd1eb3fb1d8c4c53e3dd65d"
            ) from e
        raise


def _embed_with_backoff(embeddings, text: str, retries: int = 4, base_delay: float = 2.0) -> Optional[List[float]]:
    """
    Embed a single string with manual exponential-backoff retry.
    Returns None if all attempts fail (caller must handle gracefully).
    """
    for attempt in range(retries):
        try:
            return embeddings.embed_query(text)
        except Exception as e:
            err_str = str(e).lower()
            is_transient = any(kw in err_str for kw in (
                "connection", "timeout", "rate limit", "503", "502", "500",
                "network", "reset by peer", "eof", "timed out",
            ))
            if not is_transient or attempt == retries - 1:
                logger.error("Embedding failed after %d attempt(s): %s", attempt + 1, e)
                return None
            delay = base_delay * (2 ** attempt)
            logger.warning("Embedding attempt %d failed (%s). Retrying in %.1fs...", attempt + 1, e, delay)
            time.sleep(delay)
    return None


def ensure_collection() -> None:
    """
    Create the Qdrant collection and payload indexes if they do not already exist.

    Raises ConnectionError on DNS / network failure so callers get a clear message
    instead of a raw socket.gaierror.
    """
    try:
        client = get_client()
        existing = [c.name for c in client.get_collections().collections]
    except ConnectionError:
        raise  # already wrapped with a friendly message by get_client()
    except Exception as e:
        err_str = str(e).lower()
        if "nodename nor servname" in err_str or "name or service not known" in err_str or "getaddrinfo" in err_str:
            raise ConnectionError(
                f"Cannot reach Qdrant — DNS resolution failed. "
                f"Check QDRANT_URL in your .env. Detail: {e}"
            ) from e
        raise

    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        # Create keyword indexes for every field we filter on.
        # Qdrant requires an index to be present before filtered search is allowed.
        for field in ("ticker", "quarter", "doc_type", "section"):
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )


def _doc_id(ticker: str, quarter: str, doc_type: str, section: str, chunk_index: int) -> str:
    """Deterministic ID for deduplication."""
    key = f"{ticker}|{quarter}|{doc_type}|{section}|{chunk_index}"
    return hashlib.md5(key.encode()).hexdigest()


def _chunk_exists(client: QdrantClient, point_id: str) -> bool:
    """Check if a point with this ID already exists."""
    try:
        results = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[point_id],
            with_payload=False,
            with_vectors=False,
        )
        return len(results) > 0
    except Exception:
        return False


def index_document(
    text: str,
    ticker: str,
    quarter: str,
    doc_type: str,
    section: str,
    date: str = "",
) -> int:
    """
    Chunk text, embed, deduplicate, and upsert into Qdrant.
    Returns the number of new chunks actually upserted.
    Raises ConnectionError if Qdrant is unreachable; caller should catch this.
    """
    if not text or not text.strip():
        return 0

    ensure_collection()  # raises ConnectionError on DNS failure — caller must handle
    client = get_client()
    embeddings = get_embeddings()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,   # explicit character counting — no tiktoken needed
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)

    points_to_upsert = []
    for i, chunk in enumerate(chunks):
        point_id = _doc_id(ticker, quarter, doc_type, section, i)
        if _chunk_exists(client, point_id):
            continue  # Skip already-indexed chunks

        vector = _embed_with_backoff(embeddings, chunk)
        if vector is None:
            logger.warning(
                "index_document: skipping chunk %d for %s/%s/%s — embedding failed",
                i, ticker, quarter, doc_type,
            )
            continue
        points_to_upsert.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "ticker": ticker,
                    "quarter": quarter,
                    "doc_type": doc_type,
                    "section": section,
                    "date": date,
                    "chunk_index": i,
                    "text": chunk,
                },
            )
        )

    if points_to_upsert:
        # Upsert in batches of 100
        for batch_start in range(0, len(points_to_upsert), 100):
            batch = points_to_upsert[batch_start : batch_start + 100]
            client.upsert(collection_name=COLLECTION_NAME, points=batch)

    return len(points_to_upsert)


def similarity_search(
    query: str,
    ticker: str,
    quarter: str,
    doc_type: Optional[str] = None,
    section: Optional[str] = None,
    k: int = 6,
) -> List[str]:
    """
    Run filtered similarity search and return a list of matching text chunks.
    Filters always include ticker and quarter; doc_type and section are optional.
    Returns [] on any connection or embedding failure so callers degrade gracefully.
    """
    try:
        ensure_collection()
    except (ConnectionError, Exception) as e:
        logger.error("similarity_search: cannot reach Qdrant — %s. Returning empty results.", e)
        return []

    client = get_client()
    embeddings = get_embeddings()

    must_conditions = [
        FieldCondition(key="ticker", match=MatchValue(value=ticker)),
        FieldCondition(key="quarter", match=MatchValue(value=quarter)),
    ]
    if doc_type:
        must_conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    if section:
        must_conditions.append(FieldCondition(key="section", match=MatchValue(value=section)))

    query_vector = _embed_with_backoff(embeddings, query)
    if query_vector is None:
        logger.warning(
            "similarity_search: embedding failed for query '%s...' — returning empty results",
            query[:60],
        )
        return []

    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=Filter(must=must_conditions),
            limit=k,
            with_payload=True,
        )
        return [r.payload.get("text", "") for r in response.points if r.payload]
    except Exception as e:
        logger.error("similarity_search: Qdrant query failed — %s. Returning empty results.", e)
        return []


def similarity_search_multi_quarter(
    query: str,
    ticker: str,
    quarters: List[str],
    doc_type: Optional[str] = None,
    section: Optional[str] = None,
    k_per_quarter: int = 4,
) -> Dict[str, List[str]]:
    """Run similarity search across multiple quarters, returning results keyed by quarter."""
    return {
        q: similarity_search(query, ticker, q, doc_type, section, k=k_per_quarter)
        for q in quarters
    }


if __name__ == "__main__":
    ensure_collection()
    print("Collection ready:", COLLECTION_NAME)
    count = index_document(
        "This is a test document about revenue growth.",
        ticker="TEST",
        quarter="Q1_2024",
        doc_type="transcript",
        section="prepared_remarks",
        date="2024-04-01",
    )
    print(f"Indexed {count} new chunks")
    results = similarity_search("revenue growth", ticker="TEST", quarter="Q1_2024")
    print("Search results:", results)
