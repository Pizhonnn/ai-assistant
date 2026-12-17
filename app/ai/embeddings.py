from enum import StrEnum
from functools import cache

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langfuse import observe

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


@cache
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.chat_model_api_key,
    )


@observe()
def embed(
    texts: list[str],
    task_type: EmbeddingTaskType,
) -> list[list[float]]:
    embeddings = get_embeddings()

    if task_type == EmbeddingTaskType.RETRIEVAL_QUERY:
        return [
            embeddings.embed_query(
                text,
                output_dimensionality=settings.embedding_dimensions,
            )
            for text in texts
        ]

    return embeddings.embed_documents(
        texts,
        task_type=task_type.value,
        output_dimensionality=settings.embedding_dimensions,
    )