"""5단계: 주의가 필요한 질문의 실제 답변을 출력한다. 답변이 맞는지는 사람이 읽고 판단한다.

실행: python evaluate_answers.py        (rag.py의 TOP_K 사용)
      python evaluate_answers.py 3      (청크 3개로 실행)
질문 수만큼 API를 호출한다.
"""
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from embedder import Embedder
from rag import BASE_URL, TOP_K, generate, load_collection, retrieve

QUESTIONS = {
    "일반 질문": [
        "축구는 어떻게 해야 이겨?",
        "코너킥에도 오프사이드가 있어?",
        "공이 손에 맞으면 무조건 반칙이야?",
        "옐로카드를 두 장 받으면 어떻게 돼?",
        "풀백과 윙백은 어떻게 달라?",
        "태클은 무조건 반칙이야?",
        "빌드업이 뭐야?",
        "축구 규칙은 FIFA가 정하는 거야?",
    ],
    "적용 범위를 밝혀야 하는 질문": [
        "승점이 같으면 순위를 어떻게 정해?",
        "아시안컵에서는 승점이 같으면 어떻게 해?",
        "리그에서 꼴찌를 하면 어떻게 돼?",
        "축구는 선수를 몇 명까지 교체할 수 있어?",
        "모든 축구 선수가 연봉 계약을 맺어?",
        "국가대표 경기는 전부 A매치야?",
        "챔피언스리그의 리그 페이즈가 뭐야?",
        "두 팀의 점유율을 더해도 100%가 안 되는 이유가 뭐야?",
    ],
    "자료 밖 질문": [
        "월드컵은 몇 팀이 참가해?",
        "어시스트는 어떻게 인정돼?",
        "4-3-3 포메이션의 장단점이 뭐야?",
        "K리그1에서는 몇 팀이 강등돼?",
        "바이아웃이 뭐야?",
        "클린시트가 뭐야?",
        "손흥민은 지금 어느 팀에서 뛰어?",
        "오늘 서울 날씨 어때?",
    ],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    k = int(sys.argv[1]) if len(sys.argv) > 1 else TOP_K
    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
    collection, embedder, client = load_collection(), Embedder(), OpenAI(base_url=BASE_URL)

    for group, questions in QUESTIONS.items():
        print(f"\n===== {group} (k={k}) =====")
        for question in questions:
            docs = retrieve(question, collection, embedder, k)
            answer, used_docs = generate(question, docs, client)
            print(f"\nQ. {question}")
            print(f"검색: {[doc['id'] for doc in docs]} / 출처로 표시: {[doc['id'] for doc in used_docs]}")
            print(f"A. {answer}")


if __name__ == "__main__":
    main()
