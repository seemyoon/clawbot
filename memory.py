import hashlib
import time
from typing import List

import config
from langchain_chroma import Chroma
from langchain_core.documents import Document


class VectorDB:
    def __init__(self):
        self.vectordb = Chroma(
            persist_directory=config.PERSIST_DIR,
            collection_name=config.COLLECTION_NAME,
            embedding_function=config.EMBEDDER
        )

    def save(self, text: str, metadata: dict | None = None) -> str:
        if metadata is None:
            metadata = {}
        metadata["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        doc_id = hashlib.md5(f"{text}{time.time()}".encode()).hexdigest()

        doc = Document(page_content=text, metadata=metadata)
        self.vectordb.add_documents(documents=[doc], ids=[doc_id])
        return doc_id

    def query(self, query: str, top_k: int) -> List[str]:
        count = self.vectordb._collection.count()

        if count == 0:
            return []

        results = self.vectordb.similarity_search(query=query, k=min(top_k, count))

        return [document.page_content for document in results]

    def get_all_memories(self) -> dict:
        count = self.vectordb._collection.count()

        if count == 0:
            return {"documents": [], "metadatas": [], "ids": []}

        return self.vectordb._collection.get(include=["documents", "metadatas"])

    def memory_count(self) -> int:
        return self.vectordb._collection.count()

    def query_memories_with_scores(self, query: str, n: int = 5) -> list[tuple[str, float, dict]]:
        count = self.vectordb._collection.count()
        if count == 0:
            return []
        results = self.vectordb.similarity_search_with_relevance_scores(
            query, k=min(n, count)
        )
        return [(doc.page_content, score, doc.metadata) for doc, score in results]

    def delete_by_category(self, category: str) -> None:
        results = self.vectordb._collection.get(
            where={"category": category}
        )
        ids = results.get("ids", [])
        if ids:
            self.vectordb._collection.delete(ids=ids)

    @staticmethod
    def should_save(text: str) -> tuple[bool, str]:
        lower = text.lower()

        for category, keywords in config.MEMORY_PATTERNS.items():
            if any(keyword in lower for keyword in keywords):
                return True, category

        return False, None
