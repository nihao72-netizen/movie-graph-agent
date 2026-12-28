"""데모 화면: 답변 -> 찾은 영화 표 -> 따라간 선 -> 그래프 그림 순서로 보여 준다."""
import anthropic
import streamlit as st

from agent import build_agent
from build_graph import build_after, build_before
from visualize import to_html

EXAMPLES = ["평론가 점수와 관객 점수가 가장 높은 코미디 영화를 추천해 줘",
            "송강호가 출연한 코미디 영화 중에서 관객 점수가 가장 높은 영화를 추천해 줘",
            "극한직업을 재밌게 봤어. 주연으로 나온 배우들의 다른 코미디 영화는 뭐가 있지?",
            "박찬욱 영화 중에서 가장 비판을 많이 받은 영화는?"]


@st.cache_resource
def load(when):
    graph = build_after() if when == "바꾼 후" else build_before()
    return graph, build_agent(graph)


st.set_page_config(page_title="영화 고르기 도우미", page_icon="🎬", layout="wide")
st.title("🎬 영화 고르기 도우미")
st.caption("평론가 점수, 관객 점수, 장르를 같이 보고 볼 영화를 고르도록 돕습니다. 한국 영화 문서와 공개 데이터로 만든 그래프(영화 1,008편) 안에서만 찾습니다.")

when = st.sidebar.radio("어떤 그래프로 찾을까요?", ["바꾼 후", "바꾸기 전"], help="같은 에이전트에 그래프만 바꿔 끼웁니다.")
example = st.sidebar.radio("예시 질문", EXAMPLES, index=None)

with st.form("ask"):
    question = st.text_input("무엇이 궁금하세요?", value=example or "", placeholder="예: 송강호 나온 코미디 중에 관객 점수 제일 높은 거")
    asked = st.form_submit_button("찾기", type="primary")

if asked and question.strip():
    graph, agent = load(when)
    try:
        with st.spinner("그래프에서 찾는 중..."):
            result = agent.invoke({"question": question})
    except (anthropic.APIError, RuntimeError, TypeError) as e:
        st.error(f"Claude를 부르지 못했습니다. .env의 ANTHROPIC_API_KEY와 크레딧을 확인해 주세요. ({type(e).__name__})")
        st.stop()

    st.subheader("1. 답변")
    st.markdown(result["answer"])
    if result.get("check"):
        st.caption(result["check"])

    if result["rows"]:
        st.subheader("2. 찾은 영화")
        st.dataframe([{"영화": r["title"], "평론가 (로튼토마토 %)": r["critic"], "관객 (IMDb 10점)": r["audience"],
                       "이름표": r["label"], "장르": " / ".join(f"{s}: {', '.join(g)}" for s, g in r["genres"].items())}
                      for r in result["rows"]], hide_index=True)

        st.subheader("3. 따라간 선")
        st.dataframe([{"시작": h, "관계": rel, "끝": t, "메모": memo} for h, rel, t, memo in result["triples"]],
                     hide_index=True)

        st.subheader("4. 그래프 그림")
        st.caption("이번 질문에서 따라간 부분만 잘라서 그렸습니다. 점을 클릭하면 이어진 선이 켜집니다.")
        used = graph.edge_subgraph(result["edges"])
        st.iframe(to_html(used, list(used.nodes)), height=880)

    with st.expander("에이전트가 질문을 이해한 내용"):
        st.json(result["cond"])
