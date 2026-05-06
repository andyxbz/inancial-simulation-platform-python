from typing import Any
from uuid import uuid4

import chromadb
from sentence_transformers import SentenceTransformer


class MilvusFinanceClient:
    def __init__(
        self,
        uri: str = "./vector_store/chroma",
        collection_name: str = "finance_chunks",
        embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.collection_name = collection_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.client = chromadb.PersistentClient(path=uri)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return

        texts = [item["text"] for item in chunks]
        company_ids = [int(item["company_id"]) for item in chunks]
        years = [int(item["year"]) for item in chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()

        ids = [f"{company_ids[i]}-{years[i]}-{i}-{uuid4().hex[:8]}" for i in range(len(chunks))]
        metadatas = [
            {
                "company_id": company_ids[i],
                "year": years[i],
            }
            for i in range(len(chunks))
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def search_chunks(
        self,
        question: str,
        company_id: int,
        year: int | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        query_vector = self.embedder.encode([question], normalize_embeddings=True).tolist()[0]

        where: dict[str, Any]
        if year is None:
            where = {"company_id": int(company_id)}
        else:
            where = {
                "$and": [
                    {"company_id": int(company_id)},
                    {"year": int(year)},
                ]
            }

        search_result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = search_result.get("ids", [[]])[0]
        distances = search_result.get("distances", [[]])[0]
        metadatas = search_result.get("metadatas", [[]])[0]
        documents = search_result.get("documents", [[]])[0]

        hits = []
        for i in range(len(ids)):
            distance = float(distances[i]) if i < len(distances) else 1.0
            metadata = metadatas[i] if i < len(metadatas) else {}
            text = documents[i] if i < len(documents) else ""

            hits.append(
                {
                    "id": ids[i],
                    "score": 1 - distance,
                    "company_id": metadata.get("company_id"),
                    "year": metadata.get("year"),
                    "text": text,
                }
            )
        return hits
