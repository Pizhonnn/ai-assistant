from app.ai.embeddings import EmbeddingTaskType, embed
from sqlalchemy.orm import Session

from app.repositories.chunks import search_chunks


def search(db: Session, question: str, top_k: int = 3):
    vector = embed([question], task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT)[0]
    return search_chunks(db, vector, top_k)


def get_context(db: Session, question: str):
    chunks = search(db, question)

    for chunk_id, content, distance in chunks:
        print(f"ID: {chunk_id}")
        print(f"Distance: {distance:.4f}")
        print(f"Текст: {content}")
        print("-" * 50)

    return [
        {"id": chunk_id, "content": content}
        for chunk_id, content, _ in chunks
    ]