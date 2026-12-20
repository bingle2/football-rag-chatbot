"""1단계: TXT 문서를 읽어 소제목 단위의 청크로 나눈다.

실행: python parse_chunks.py

TXT 형식
    # 01. 축구 기초                    <- 영역 (파일마다 하나)
    ## 01-001 축구 경기의 목적과 ...     <- 항목 ID와 소제목 (청크의 시작)
    @scope IFAB 2025/26               <- 적용 범위
    @source 파일명.pdf | 84            <- 출처 (여러 줄 가능)
    본문
"""
import json
import re
import sys
from pathlib import Path

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"
EXPECTED_CHUNKS = 80

AREA_PATTERN = re.compile(r"^# (\d{2})\. (.+)$")           # 예: # 01. 축구 기초
ITEM_PATTERN = re.compile(r"^## (\d{2}-\d{3}) (.+)$")      # 예: ## 01-001 소제목


def parse_file(path):
    """TXT 파일 하나를 읽어 항목(dict) 목록으로 바꾼다."""
    area_id, area = None, None
    items = []

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.rstrip()

        if match := AREA_PATTERN.match(line):
            area_id, area = match.groups()
        elif match := ITEM_PATTERN.match(line):
            # 새 소제목을 만나면 새 항목을 시작한다. 이후의 줄은 이 항목에 속한다.
            item_id, title = match.groups()
            items.append({"item_id": item_id, "title": title, "area_id": area_id,
                          "area": area, "scope": "", "sources": [], "body": []})
        elif items and line.startswith("@scope "):
            items[-1]["scope"] = line.removeprefix("@scope ").strip()
        elif items and line.startswith("@source ") and line.count(" | ") == 1:
            file_name, pages = line.removeprefix("@source ").split(" | ")
            items[-1]["sources"].append({"file": file_name.strip(), "pages": pages.strip()})
        elif line.startswith(("#", "@")) or (line and not items):
            # 위 규칙에 맞지 않는 제목·메타데이터 줄은 본문에 섞지 않고 오류로 알린다.
            raise ValueError(f"형식 오류 {path.name}:{line_no}: {line}")
        elif items:
            items[-1]["body"].append(line)

    for item in items:
        item["body"] = "\n".join(item["body"]).strip()
    return items


def make_chunk(item):
    """항목 하나를 ChromaDB에 넣을 id, text, metadata 형태로 바꾼다."""
    # 영역·소제목·적용 범위를 본문 앞에 붙여, 청크만 봐도 무엇에 대한 글인지 알 수 있게 한다.
    text = (f"영역: {item['area']}\n"
            f"소제목: {item['title']}\n"
            f"적용 범위: {item['scope']}\n\n"
            f"{item['body']}")
    return {
        "id": item["item_id"],
        "text": text,
        "metadata": {
            "area_id": item["area_id"],
            "area": item["area"],
            "item_id": item["item_id"],
            "title": item["title"],
            "scope": item["scope"],
            # 출처는 파일명과 쪽수를 짝지은 목록이므로 JSON 문자열 하나로 저장한다.
            "sources": json.dumps(item["sources"], ensure_ascii=False),
        },
    }


def validate(items):
    """빠진 정보나 중복이 있으면 DB를 만들기 전에 멈춘다."""
    errors = []
    seen = set()
    for item in items:
        item_id = item["item_id"]
        for key in ("area", "scope", "sources", "body"):
            if not item[key]:
                errors.append(f"{item_id}: {key} 없음")
        if item["area_id"] != item_id[:2]:
            errors.append(f"{item_id}: 영역 번호 {item['area_id']}와 맞지 않음")
        if item_id in seen:
            errors.append(f"{item_id}: ID 중복")
        seen.add(item_id)
    if len(items) != EXPECTED_CHUNKS:
        errors.append(f"항목 수가 {EXPECTED_CHUNKS}개가 아님: {len(items)}개")
    if errors:
        raise ValueError("검증 실패\n" + "\n".join(errors))


def load_chunks(documents_dir=DOCUMENTS_DIR):
    """documents 폴더 바로 아래의 TXT만 읽는다(docs/, pdf/ 하위 폴더는 제외)."""
    items = []
    for path in sorted(Path(documents_dir).glob("*.txt")):
        items.extend(parse_file(path))
    validate(items)
    return [make_chunk(item) for item in items]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    chunks = load_chunks()

    counts = {}
    for chunk in chunks:
        meta = chunk["metadata"]
        label = f"{meta['area_id']}. {meta['area']}"
        counts[label] = counts.get(label, 0) + 1
    for label, count in counts.items():
        print(f"{label}: {count}개")

    lengths = [len(chunk["text"]) for chunk in chunks]
    print(f"\n전체 청크: {len(chunks)}개")
    print(f"청크 길이(글자): 최소 {min(lengths)}, 평균 {sum(lengths) / len(lengths):.0f}, 최대 {max(lengths)}")

    sample = next(chunk for chunk in chunks if chunk["id"] == "03-001")
    print("\n[예시 청크 03-001]")
    print(sample["text"])
    print(json.dumps(sample["metadata"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
