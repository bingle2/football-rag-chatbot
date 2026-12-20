# 축구 입문자를 위한 RAG 챗봇

축구 입문자가 규칙, 용어, 포지션, 전술, 대회 구조 등을 질문하면 직접 구축한 지식 문서를 근거로 답하는 챗봇입니다. 딥러닝 수업 기말 프로젝트이며, 현재 4단계(답변 생성)까지 구현했습니다.

## 파이프라인

TXT 문서 → 파싱 → 청킹 → 임베딩 → ChromaDB → RAG 챗봇(Streamlit)

## 지식 문서

`documents/`의 TXT 9개, 소제목 80개로 구성됩니다. 소제목 하나가 청크 하나가 됩니다. 원천 PDF 8개는 용량과 저작권을 고려해 저장소에 넣지 않았으며, 파일명과 근거 쪽수는 [세부 목차](documents/docs/축구_RAG_세부목차.md)에 있습니다.

## 실행

```powershell
pip install -r requirements.txt
python parse_chunks.py   # 청크 확인
python build_db.py       # 임베딩 후 chroma_db/에 저장
python rag.py "오프사이드가 뭐야?"  # 검색 후 답변 생성
```

답변 생성에는 `.env` 파일의 `OPENAI_API_KEY`가 필요합니다. 이 파일은 저장소에 올리지 않습니다.

단계별 실행 결과와 코드 설명은 [구현 기록](구현기록.md)에 정리합니다.
