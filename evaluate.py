"""5단계: 세부 목차의 예상 질문 80개와 새 질문 24개로 검색 품질을 평가한다.

실행: python evaluate.py
질문마다 정답 항목 ID가 정해져 있으므로, 그 ID가 검색 결과의 몇 위인지 센다.
"""
import re
import sys
from pathlib import Path

from embedder import Embedder
from rag import load_collection, retrieve

OUTLINE = Path(__file__).resolve().parent / "documents" / "docs" / "축구_RAG_세부목차.md"
# 표의 행: | 01-001 | 소제목 | 주요 설명 내용 | 예상 사용자 질문 | ...
ROW_PATTERN = re.compile(r"^\| (\d{2}-\d{3}) \| [^|]+ \| [^|]+ \| ([^|]+) \|")

# 설계 문서에 없는 새 표현의 질문. 예상 질문에만 잘 맞는 설정을 고르지 않으려고 따로 둔다.
NEW_QUESTIONS = [
    ("01-002", "골라인을 얼마나 넘어야 득점으로 쳐줘?"),
    ("01-005", "경기할 때 반지 끼고 뛰어도 되나요?"),
    ("01-007", "추가시간은 왜 주는 거예요?"),
    ("01-008", "팔에 완장 찬 선수는 뭐 하는 사람이야?"),
    ("02-002", "후반전은 누가 먼저 공을 차?"),
    ("02-004", "스로인 할 때 발을 들어도 돼?"),
    ("02-006", "수비수랑 같은 선상에 있으면 오프사이드야?"),
    ("02-008", "스로인 받을 때도 오프사이드에 걸려?"),
    ("02-011", "백패스를 골키퍼가 손으로 잡으면 안 되는 이유가 뭐야?"),
    ("02-013", "퇴장당하면 다른 선수를 대신 넣을 수 있어?"),
    ("02-015", "간접 프리킥이 그대로 골대에 들어가면 득점이야?"),
    ("02-017", "승부차기는 몇 명이 차?"),
    ("02-020", "심판은 언제 비디오 판독을 해?"),
    ("03-002", "중앙 수비수는 보통 몇 명이야?"),
    ("03-006", "측면 공격수를 뭐라고 불러?"),
    ("05-006", "하이프레스가 무슨 뜻이야?"),
    ("05-007", "수비를 내려서 하는 전술을 뭐라고 해?"),
    ("06-002", "아시아 축구를 관리하는 단체는 어디야?"),
    ("06-005", "분데스리가는 어느 나라 리그야?"),
    ("07-004", "K3랑 K4 사이 승강 플레이오프는 어떻게 치러?"),
    ("07-007", "아시안컵 조별리그에서 몇 팀이 올라가?"),
    ("08-007", "xG가 뭐야?"),
    ("09-005", "선수를 빌려오는 것도 가능해?"),
    ("09-007", "1월에도 선수를 영입할 수 있어?"),
]


def load_questions():
    """(정답 항목 ID, 예상 질문) 목록을 설계 문서의 표에서 읽는다."""
    questions = []
    for line in OUTLINE.read_text(encoding="utf-8").splitlines():
        if match := ROW_PATTERN.match(line):
            questions.append((match[1], match[2].strip()))
    if len(questions) != 80:
        raise ValueError(f"예상 질문이 80개가 아님: {len(questions)}개")
    return questions


def find_ranks(questions, collection, embedder):
    """질문마다 80개 청크를 모두 정렬해 정답 항목의 순위를 구한다."""
    ranks = []
    for answer_id, question in questions:
        ids = [doc["id"] for doc in retrieve(question, collection, embedder, k=80)]
        ranks.append(ids.index(answer_id) + 1)
    return ranks


def hit_at(ranks, k):
    """정답이 k위 안에 든 질문의 비율"""
    return sum(rank <= k for rank in ranks) / len(ranks)


def mrr(ranks):
    """정답 순위의 역수(1위 1점, 2위 0.5점, 3위 0.33점 ...)를 평균한 값"""
    return sum(1 / rank for rank in ranks) / len(ranks)


def report(name, questions, collection, embedder):
    ranks = find_ranks(questions, collection, embedder)
    print(f"\n===== {name} {len(questions)}개 =====")
    for k in (1, 3, 5):
        print(f"Hit@{k}: {hit_at(ranks, k):.1%} ({sum(rank <= k for rank in ranks)}/{len(ranks)})")
    print(f"MRR: {mrr(ranks):.3f}")
    for (answer_id, question), rank in zip(questions, ranks):
        if rank > 3:
            print(f"  3위 밖: {rank}위  {answer_id}  {question}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    collection, embedder = load_collection(), Embedder()
    report("예상 질문", load_questions(), collection, embedder)
    report("새 질문", NEW_QUESTIONS, collection, embedder)


if __name__ == "__main__":
    main()
