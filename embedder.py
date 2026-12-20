"""문장을 임베딩 벡터로 바꾼다. DB 구축과 질문 검색에서 같은 코드를 쓴다."""
import torch
from transformers import AutoModel, AutoTokenizer

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512


class Embedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
        self.model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
        self.model.eval()  # 학습이 아니라 추론에만 쓴다(드롭아웃 끄기).

    def embed(self, texts):
        """문장 목록(B개)을 768차원 벡터 목록으로 바꾼다."""
        tokens = self.tokenizer(texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=MAX_LENGTH)
        with torch.no_grad():
            hidden = self.model(**tokens).last_hidden_state    # (B, T, 768): 토큰마다 벡터 하나

        # 평균 풀링: 길이를 맞추려고 넣은 패딩을 빼고, 실제 토큰 벡터만 평균 낸다.
        mask = tokens["attention_mask"].unsqueeze(-1)          # (B, T, 1): 실제 토큰 1, 패딩 0
        vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # (B, 768): 문장마다 벡터 하나
        return vectors.tolist()
