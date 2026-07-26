from sentence_transformers import SentenceTransformer

from app.core.logger import get_logger

logger = get_logger(__name__)

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

logger.info("Embedding model loaded.")


def generate_embeddings(chunks):
    """
    Generate embeddings for document chunks.
    """

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True
    )

    logger.info(f"Generated embeddings for {len(chunks)} chunks.")

    return embeddings.tolist()


def generate_query_embedding(query: str):
    """
    Generate an embedding for the user's query.
    """

    embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    logger.info("Generated query embedding.")

    return embedding.tolist()