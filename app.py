"""6단계: Streamlit 챗봇 화면.

실행: python -m streamlit run app.py
"""
import streamlit as st

from embedder import Embedder
from rag import create_client, format_sources, generate, load_collection, retrieve

EXAMPLES = [
    "축구 한 경기는 몇 분이야?",
    "오프사이드 위치에 있으면 무조건 반칙이야?",
    "풀백과 윙백은 어떻게 달라?",
    "승점이 같으면 순위를 어떻게 정해?",
]


@st.cache_resource(show_spinner="처음 실행할 때는 모델을 준비하느라 시간이 걸립니다…")
def load_resources():
    """DB, 임베딩 모델, LLM 클라이언트를 한 번만 만들어 계속 다시 쓴다."""
    return load_collection(), Embedder(), create_client()


def to_markdown(answer):
    """답변이 화면에서 깨지지 않게 다듬는다."""
    # '1~8위, 9~24위'의 물결표는 취소선으로, 한글에 붙은 '**'는 글자 그대로 보일 수 있다.
    return answer.replace("**", "").replace("~", r"\~")


def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(to_markdown(message["content"]))
        if message.get("docs"):
            with st.expander(f"근거 자료 {len(message['docs'])}개"):
                for doc in message["docs"]:
                    st.markdown(f"**[{doc['id']}] {doc['title']}**")
                    st.caption(f"적용 범위: {doc['scope']}  \n출처: {format_sources(doc['sources'])}")


def choose_example(question):
    st.session_state.example = question


def reset_chat():
    st.session_state.messages = []


def main():
    st.set_page_config(page_title="축구 입문 챗봇", page_icon="⚽")
    st.title("⚽ 축구 입문 챗봇")
    st.caption("규칙, 포지션, 전술, 대회 구조를 지식 문서에서 찾아 쉽게 설명합니다.")

    # 화면은 입력이 있을 때마다 처음부터 다시 실행되므로, 대화는 session_state에 보관한다.
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("안내")
        st.markdown("- 지식 문서에 없는 내용은 확인할 수 없다고 답합니다.\n"
                    "- 이전 대화를 기억하지 않으니, 질문마다 대상을 함께 적어 주세요.\n"
                    "- 대회 규정은 자료에 적힌 시즌 기준이며 이후 바뀌었을 수 있습니다.")
        st.button("대화 지우기", on_click=reset_chat)

    question = st.chat_input("축구에 대해 궁금한 점을 물어보세요", max_chars=300)
    question = question or st.session_state.pop("example", None)

    if not st.session_state.messages and not question:
        st.write("이렇게 물어보세요.")
        for example in EXAMPLES:
            st.button(example, on_click=choose_example, args=(example,))

    for message in st.session_state.messages:
        show_message(message)

    if not question or not question.strip():
        return

    user_message = {"role": "user", "content": question.strip()}
    show_message(user_message)
    try:
        collection, embedder, client = load_resources()
        with st.spinner("자료를 찾아 답변을 작성하고 있습니다…"):
            docs = retrieve(user_message["content"], collection, embedder)
            answer, used_docs = generate(user_message["content"], docs, client)
    except Exception as error:
        # 자세한 오류는 서버 기록에만 남기고, 화면에는 안내만 보여 준다.
        print(f"답변 생성 실패: {type(error).__name__}")
        st.error("답변을 만들지 못했습니다. 잠시 후 다시 시도해 주세요.")
        return

    answer_message = {"role": "assistant", "content": answer, "docs": used_docs}
    show_message(answer_message)
    st.session_state.messages += [user_message, answer_message]


if __name__ == "__main__":
    main()
