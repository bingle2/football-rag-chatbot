"""3~4단계: 질문과 관련된 청크를 ChromaDB에서 찾고, 그 내용을 근거로 답변을 만든다.

실행: python rag.py "오프사이드가 뭐야?"
"""
import json
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from build_db import COLLECTION_NAME, DB_DIR
from embedder import Embedder

TOP_K = 5  # 5단계 평가에서 3과 비교해 정했다.
LLM_MODEL = "gpt-5.5"
BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/gateway"  # 수업용 API 게이트웨이

SYSTEM_PROMPT = """당신은 축구 입문자를 돕는 챗봇입니다. 아래 규칙을 지켜 답하세요.

1. 제공된 참고 문서에 있는 내용만 근거로 답합니다. 알고 있는 지식이나 추측을 더하지 않습니다.
2. 참고 문서로 답할 수 없으면 "제공된 자료에서 확인할 수 없습니다."라고 답합니다. 질문의 일부만 답할 수 있으면 그 부분만 답하고, 나머지는 확인할 수 없다고 밝힙니다.
3. 참고 문서의 '적용 범위'를 확인합니다. 특정 대회, 시즌, 보고서의 내용이면 그 이름과 시기를 밝히고, 모든 축구에 적용되는 규칙처럼 설명하지 않습니다. 용어의 정의도 특정 규정이나 보고서에서 가져왔으면 그 이름을 밝힙니다.
4. 질문에 대회 이름이 없는데 대회마다 규정이 다르면 대회별로 나누어 설명합니다.
5. 질문과 관련 없는 참고 문서는 사용하지 않습니다.
6. 결론을 먼저 말하고, 입문자가 이해하기 쉬운 한국어 존댓말로 간결하게 설명합니다.
7. 근거로 사용한 문서의 ID를 문단이나 목록 항목의 끝에 한 번만 [02-006]처럼 표시합니다. 확인할 수 없다고 답할 때는 ID를 표시하지 않습니다."""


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


def create_client():
    """API 키를 읽어 LLM 클라이언트를 만든다."""
    # .env의 OPENAI_API_KEY를 읽는다. 컴퓨터에 같은 이름의 환경 변수가 있어도 .env를 우선한다.
    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
    return OpenAI(base_url=BASE_URL, timeout=60)


def build_messages(question, docs):
    """검색된 청크를 질문과 함께 LLM에 보낼 메시지로 만든다."""
    context = "\n\n".join(f"[문서 ID: {doc['id']}]\n{doc['text']}" for doc in docs)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"참고 문서:\n{context}\n\n질문: {question}"},
    ]


def generate(question, docs, client):
    """검색된 청크를 근거로 답변을 만든다. (답변, 근거로 쓴 청크 목록)을 돌려준다."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=build_messages(question, docs),
        temperature=0,  # 같은 질문에 되도록 일정한 답을 내도록 한다.
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("모델이 빈 답변을 돌려주었습니다.")
    # 답변에 ID가 표시된 청크만 출처로 보여 준다. 파일명과 쪽수는 DB의 값을 그대로 쓴다.
    used_docs = [doc for doc in docs if doc["id"] in answer]
    return answer, used_docs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('사용법: python rag.py "질문"')

    docs = retrieve(question, load_collection(), Embedder())
    answer, used_docs = generate(question, docs, create_client())

    print(f"질문: {question}")
    print("\n[검색 결과]")
    for rank, doc in enumerate(docs, start=1):
        print(f"{rank}위 {doc['id']} {doc['title']} (거리 {doc['distance']:.4f})")
    print(f"\n[답변]\n{answer}\n\n[출처]")
    for doc in used_docs:
        print(f"- {doc['id']} {doc['title']} | {doc['scope']} | {format_sources(doc['sources'])}")
    if not used_docs:
        print("없음")


if __name__ == "__main__":
    main()
