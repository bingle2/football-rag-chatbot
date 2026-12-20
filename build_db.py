"""2단계: 청크 80개를 임베딩해 ChromaDB에 저장한다.

실행: python build_db.py
TXT를 수정했으면 다시 실행한다. 같은 ID는 갱신되고 중복 저장되지 않는다.
"""
import sys
from pathlib import Path

import chromadb

from embedder import Embedder
from parse_chunks import load_chunks

DB_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "football"
BATCH_SIZE = 16


def build():
    chunks = load_chunks()
    print(f"[1/3] 청크 {len(chunks)}개 읽음")

    embedder = Embedder()
    vectors = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        vectors.extend(embedder.embed([chunk["text"] for chunk in batch]))
    print(f"[2/3] 임베딩 완료: {len(vectors)}개 x {len(vectors[0])}차원")

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,              # 벡터를 직접 만들어 넣으므로 내장 임베딩은 쓰지 않는다.
        metadata={"hnsw:space": "cosine"},    # 벡터 사이의 거리를 코사인 거리로 계산한다.
    )

    ids = [chunk["id"] for chunk in chunks]
    # upsert: 같은 ID가 있으면 갱신(update), 없으면 추가(insert)
    collection.upsert(
        ids=ids,
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=vectors,
    )

    # upsert는 삭제를 하지 않으므로, TXT에서 없어진 항목은 DB에서도 지운다.
    old_ids = sorted(set(collection.get(include=[])["ids"]) - set(ids))
    if old_ids:
        collection.delete(ids=old_ids)
        print(f"      TXT에 없는 항목 삭제: {old_ids}")

    print(f"[3/3] 저장 완료: {collection.count()}개 -> {DB_DIR.name}/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
