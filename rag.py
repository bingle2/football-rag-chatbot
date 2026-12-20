"""3단계: 질문과 관련된 청크를 ChromaDB에서 찾는다.

실행: python rag.py "오프사이드가 뭐야?"
"""
import json
import sys

import chromadb

from build_db import COLLECTION_NAME, DB_DIR
from embedder import Embedder

TOP_K = 3


def load_collection():
    """build_db.py로 만들어 둔 컬렉션을 연다."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_collection(COLLECTION_NAME, embedding_function=None)


def retrieve(question, collection, embedder, k=TOP_K):
    """질문과 가까운 청크 k개를 거리가 작은 순서로 돌려준다."""
    result = collection.query(
        query_embeddings=embedder.embed([question]),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    # 질문을 여러 개 넣을 수 있는 구조라 결과가 이중 목록이다. 질문이 하나이므로 [0]만 쓴다.
    docs = []
    for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                    result["distances"][0]):
        docs.append({
            "id": meta["item_id"],
            "title": meta["title"],
            "area": meta["area"],
            "scope": meta["scope"],
            "sources": json.loads(meta["sources"]),  # JSON 문자열 -> 목록
            "text": text,
            "distance": distance,
        })
    return docs


def format_sources(sources):
    return ", ".join(f"{source['file']} {source['pages']}쪽" for source in sources)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('사용법: python rag.py "질문"')

    docs = retrieve(question, load_collection(), Embedder())
    print(f"질문: {question}")
    for rank, doc in enumerate(docs, start=1):
        print(f"\n{rank}위  {doc['id']} {doc['title']}  (거리 {doc['distance']:.4f})")
        print(f"     적용 범위: {doc['scope']}")
        print(f"     출처: {format_sources(doc['sources'])}")


if __name__ == "__main__":
    main()
