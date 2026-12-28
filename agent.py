"""질문 이해(AI) -> 그래프 조회(코드) -> 답 쓰기(AI). 못 찾으면 AI를 부르지 않고 바로 답한다.

그래프만 바꿔 끼우면 '바꾸기 전'과 '바꾼 후'를 같은 코드로 비교할 수 있다.
"""
import json
import os
import re
import sys
from difflib import get_close_matches
from unicodedata import normalize
from pathlib import Path
from typing import Literal, Optional, TypedDict

import anthropic
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from build_graph import build_after, build_before, node_id

load_dotenv(Path(__file__).parent / ".env")
MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")
WAIT = 60  # AI의 답을 기다리는 시간(초). 넘으면 두 번까지만 다시 시도하고 멈춘다


def ask_claude(system, text, schema=None):
    """Claude를 한 번 부른다. schema를 주면 그 모양에 맞춘 값을, 아니면 글을 돌려준다."""
    client = anthropic.Anthropic(timeout=WAIT, max_retries=2)  # .env의 ANTHROPIC_API_KEY를 읽는다
    options = dict(model=MODEL, max_tokens=16000, system=system, messages=[{"role": "user", "content": text}],
                   output_config={"effort": "low"},  # 간단한 일이라 짧게 생각하게 한다
                   betas=["server-side-fallback-2026-07-01"], fallbacks="default")  # 거절되면 다른 Claude 모델이 이어받는다
    if schema:
        reply = client.beta.messages.parse(**options, output_format=schema)
    else:
        reply = client.beta.messages.create(**options)
    if reply.stop_reason != "end_turn":
        raise RuntimeError(f"Claude가 답을 끝내지 못했다: {reply.stop_reason}")
    return reply.parsed_output if schema else "".join(b.text for b in reply.content if b.type == "text")


# "높음"의 기준 (1단계에서 사용자가 정함)
CRITIC_HIGH, AUDIENCE_HIGH = 80, 7.0
TOP = 5  # 보여 줄 영화 수
REL_KO = {"ACTED_IN": "출연", "STARRED_IN": "주연", "DIRECTED": "감독", "HAS_GENRE": "장르", "SUBGENRE_OF": "하위 장르"}


# ---------- State: 노드끼리 주고받는 메모지 ----------
class State(TypedDict, total=False):
    question: str   # 사용자의 질문
    cond: dict      # ①이 뽑은 조건
    rows: list      # ②가 찾은 영화
    triples: list   # ②가 따라간 삼중항 [머리, 관계, 꼬리, 메모]
    edges: list     # triples와 같은 선을 그래프의 (노드, 노드, 관계)로 적은 것. 그림을 그릴 때 쓴다
    notes: list     # 답에 꼭 밝혀야 할 점
    answer: str     # 최종 답
    check: str      # AI가 쓴 답을 검사한 결과


# ---------- ① 질문 이해 (AI) ----------
class Condition(BaseModel):
    """질문에서 뽑은 조건. 질문에 없는 것은 비워 둔다."""
    actors: list[str] = Field(default=[], description="출연한 배우 이름. 여러 명이면 모두 함께 나온 영화를 찾는다")
    director: Optional[str] = Field(default=None, description="감독 이름")
    films: list[str] = Field(default=[], description="점수, 장르, 감독, 출연진처럼 그 영화 자체가 궁금해서 말한 영화 제목. "
                                                     "제목만 말해도 여기에 넣는다. 다른 영화를 찾으려고 말한 제목은 base_film에 넣는다")
    base_film: Optional[str] = Field(default=None, description="'이 영화에 나온 배우들의 다른 영화'를 물을 때 그 기준 영화 제목")
    lead_only: bool = Field(default=False, description="주연이나 주인공만 말하면 true")
    genre: Optional[str] = Field(default=None, description="장르의 한글 이름. 예: 코미디, 스릴러, 공포")
    score: Literal["none", "critic", "audience", "both"] = Field(
        default="none", description="점수 기준. 평론가=critic, 관객=audience, 둘 다이거나 누구의 평가인지 말하지 않으면 both")
    order: Literal["high", "low"] = Field(default="high", description="점수가 높은 순이면 high, 비판받았거나 낮은 순이면 low")


def understand(state: State):
    cond = ask_claude(
        "한국 영화 그래프를 조회할 조건을 질문에서 뽑아라. 질문에 있는 말만 쓰고, 아는 영화나 사람을 덧붙이지 마라. "
        "이름만 말하면 그 사람이 배우인지 감독인지 판단해 알맞은 칸에 넣어라.",
        state["question"], Condition)
    return {"cond": cond.model_dump()}


# ---------- ② 그래프 조회 (코드) ----------
def squash(text):
    """괄호와 띄어쓰기를 무시하고 이름을 비교하기 위해 줄인다."""
    return re.sub(r"\(.*?\)|\W", "", text).lower()


def find_node(g, kind, name):
    if node_id(kind, name) in g:
        return node_id(kind, name)
    return next((n for n, d in g.nodes(data=True) if d["kind"] == kind and squash(d["name"]) == squash(name)), None)


def films_of(g, person, rel):
    return {b for _, b, d in g.out_edges(person, data=True) if d["rel"] == rel}


def people_in(g, film, rel):
    return {a for a, _, d in g.in_edges(film, data=True) if d["rel"] == rel}


def scores(d):
    """점수에 붙일 이름표: 둘 다 높음 / 평론가만 높음 / 관객만 높음 / 둘 다 아님"""
    c, a = d.get("critic"), d.get("audience")
    if c is None and a is None:
        return "점수 없음"
    if c is None or a is None:
        return "점수 일부 없음"
    return {(1, 1): "둘 다 높음", (1, 0): "평론가만 높음", (0, 1): "관객만 높음"}.get(
        (int(c >= CRITIC_HIGH), int(a >= AUDIENCE_HIGH)), "둘 다 아님")


def make_search(g):
    has_lead = any(d["rel"] == "STARRED_IN" for _, _, d in g.edges(data=True))

    def search(state: State):
        # sets: 조건마다 (설명, 맞는 영화들), trail: 영화마다 따라간 선
        c, notes, sets, trail = state["cond"], [], [], {}

        def step(film, a, rel, b):
            trail.setdefault(film, []).append((a, b, rel))

        def triple(edge):
            a, b, rel = edge
            memo = [str(v) for k, v in g[a][b][rel].items() if k in ("source", "character")]
            return [g.nodes[a]["name"], REL_KO[rel], g.nodes[b]["name"], ", ".join(memo)]

        def pack(rows):
            """찾은 영화에 장르와 따라간 선을 붙여 돌려준다."""
            for r in rows:
                r["genres"] = genre_sources(r["id"])
            edges = list(dict.fromkeys(e for r in rows for e in trail.get(r["id"], [])))  # 겹치는 선은 한 번만
            return {"rows": rows, "notes": notes, "edges": edges, "triples": [triple(e) for e in edges]}

        def stop(kind, node_kind, name):
            """이름 자체가 그래프에 없을 때. 비슷한 이름이 있으면 알려 준다."""
            # 자음과 모음으로 풀어서 비교한다. '헌'과 '현'은 모음 하나만 다른 글자로 본다.
            names = {normalize("NFD", d["name"]): d["name"] for _, d in g.nodes(data=True) if d["kind"] == node_kind}
            near = [names[n] for n in get_close_matches(normalize("NFD", name), names, n=3, cutoff=0.7)]
            hint = f" 혹시 {', '.join(near)}을(를) 찾으셨나요?" if near else ""
            return {"rows": [], "triples": [], "edges": [], "notes": [f"{kind} '{name}'의 정보를 찾지 못했어요.{hint}"]}

        if c.get("films") and not c["base_film"]:  # 영화 제목을 물으면 그 영화만 보여 준다
            found = {name: find_node(g, "Film", name) for name in c["films"]}
            missing = [name for name, f in found.items() if f is None]
            if len(missing) == len(found):
                return stop("영화", "Film", missing[0])
            if missing:
                notes.append(f"이 그래프에 없는 영화: {', '.join(missing)}")
            films = list(dict.fromkeys(f for f in found.values() if f))
            for f in films:
                for rel in ("DIRECTED", "STARRED_IN", "ACTED_IN"):
                    for person in sorted(people_in(g, f, rel)):
                        step(f, person, rel, f)
                for genre in sorted({b for _, b, d in g.out_edges(f, data=True) if d["rel"] == "HAS_GENRE"}):
                    step(f, f, "HAS_GENRE", genre)
            return pack([row(f) for f in films])

        # 주연만 물었는데 그래프에 주연 관계가 없으면 출연 전체로 대신하고, 그 사실을 밝힌다.
        act = "STARRED_IN" if c["lead_only"] and has_lead else "ACTED_IN"
        if c["lead_only"] and not has_lead:
            notes.append("이 그래프에는 주연과 단역의 구분이 없어 출연진 전체로 찾았다")

        for rel, kind, names in ((act, "배우", c["actors"]), ("DIRECTED", "감독", [c["director"]] if c["director"] else [])):
            for name in names:
                person = find_node(g, "Person", name)
                if person is None:
                    return stop(kind, "Person", name)
                found = films_of(g, person, rel)
                for f in found:
                    step(f, person, rel, f)
                sets.append((f"{kind} {name}의 영화", found))

        if c["base_film"]:
            base = find_node(g, "Film", c["base_film"])
            if base is None:
                return stop("영화", "Film", c["base_film"])
            found = set()
            for person in people_in(g, base, act):
                for f in films_of(g, person, "ACTED_IN") - {base}:
                    step(f, person, act, base)
                    step(f, person, "ACTED_IN", f)
                    found.add(f)
            sets.append((f"{c['base_film']} 배우들의 다른 영화", found))

        if c["genre"]:
            genre = find_node(g, "Genre", re.sub(r"\s*영화$", "", c["genre"]))
            if genre is None:
                return stop("장르", "Genre", c["genre"])
            found = set()
            for small in {genre} | people_in(g, genre, "SUBGENRE_OF"):  # 큰 장르와 그 아래 작은 장르
                for f in people_in(g, small, "HAS_GENRE"):
                    step(f, f, "HAS_GENRE", small)
                    if small != genre:
                        step(f, small, "SUBGENRE_OF", genre)
                    found.add(f)
            sets.append((f"{c['genre']} 영화", found))

        films = set.intersection(*(found for _, found in sets)) if sets else set()
        if sets and not films:  # 조건마다 몇 편이 있었는지 알려 주어, 어디서 막혔는지 보이게 한다
            parts = []
            for label, found in sets:
                names = sorted(g.nodes[f]["name"] for f in found)
                parts.append(f"- {label}: {len(names)}편" + (f" ({', '.join(names)})" if 0 < len(names) <= 10 else ""))
            return {"rows": [], "triples": [], "edges": [],
                    "notes": ["조건에 모두 맞는 영화를 찾지 못했어요. 조건별로는 이만큼 있어요.\n\n" + "\n".join(parts) + "\n\n"]}
        if not sets and c["score"] != "none":  # 조건 없이 점수만 물으면 영화 전체에서 찾는다
            films = {n for n, d in g.nodes(data=True) if d["kind"] == "Film"}
        return pack(rank(films, c, notes))

    def row(f):
        d = g.nodes[f]
        return {"id": f, "title": d["name"], "critic": d.get("critic"), "audience": d.get("audience"), "label": scores(d)}

    def left_out(rows, keys, order, notes):
        """한쪽 점수가 없어 순위에서 빠진 영화를, 있는 점수의 순서로 세 편까지 알려 준다."""
        for no, no_ko, has, has_ko, unit in (("critic", "평론가", "audience", "관객", "점"), ("audience", "관객", "critic", "평론가", "%")):
            out = [r for r in rows if r[no] is None and r[has] is not None]
            if no in keys and out:
                out.sort(key=lambda r: r[has], reverse=order == "high")
                names = ", ".join(f"{r['title']}({r[has]}{unit})" for r in out[:3])
                notes.append(f"{no_ko} 점수가 없어 순위에서 빠진 영화가 {len(out)}편 있다. "
                             f"그중 {has_ko} 점수가 가장 {'높은' if order == 'high' else '낮은'} 영화: {names}")

    def rank(films, c, notes):
        rows = [row(f) for f in sorted(films)]
        if not rows:
            return []
        if c["score"] == "none":
            if len(rows) > 20:
                notes.append(f"조건에 맞는 {len(rows)}편 중 20편만 보여 준다")
            return rows[:20]

        keys = ["critic", "audience"] if c["score"] == "both" else [c["score"]]
        ready = [r for r in rows if all(r[k] is not None for k in keys)]
        if not ready and c["score"] == "both" and any(r["audience"] is not None for r in rows):
            notes.append("두 점수가 다 있는 영화가 없어 관객 점수만으로 순서를 정했다")
            c = {**c, "score": "audience"}
            keys = ["audience"]
            ready = [r for r in rows if r["audience"] is not None]
        if not ready:
            notes.append(f"조건에 맞는 영화 {len(rows)}편은 찾았지만 이 그래프에 점수가 없어 순위를 정할 수 없다")
            return rows[:TOP]
        lowest_two = c["score"] == "both" and c["order"] == "low"
        if not lowest_two:
            left_out(rows, keys, c["order"], notes)
        if len(ready) < len(rows) and not lowest_two:
            notes.append(f"조건에 맞는 {len(rows)}편 중 {'두 점수가 다 있는' if c['score'] == 'both' else '점수가 있는'} {len(ready)}편 안에서 골랐다")

        sign = -1 if c["order"] == "high" else 1
        if len(ready) > TOP and not lowest_two:
            notes.append(f"점수가 있는 {len(ready)}편을 다 보여 준 것이 아니라 위쪽 일부만 보여 준다")
        if c["score"] != "both":
            return sorted(ready, key=lambda r: sign * r[keys[0]])[:TOP]
        if lowest_two:  # 평론가 기준 꼴찌와 관객 기준 꼴찌를 둘 다 보여 준다
            picks = []
            for k, who in (("critic", "평론가"), ("audience", "관객")):
                # 한쪽 점수만 있는 영화도 그 기준에서는 후보다
                scored = [r for r in rows if r[k] is not None]
                worst = min(scored, key=lambda r: r[k])
                notes.append(f"{who} 점수가 있는 {len(scored)}편 중 가장 낮은 영화: {worst['title']}")
                picks += [worst] if worst not in picks else []
            return picks
        # 높은 순: 이름표별로 묶고, 묶음 안에서는 두 점수를 더한 값이 큰 순서로 고른다
        ready.sort(key=lambda r: -(r["critic"] + r["audience"] * 10))
        size = {"둘 다 높음": TOP, "평론가만 높음": 3, "관객만 높음": 3}
        return [r for label, n in size.items() for r in [x for x in ready if x["label"] == label][:n]] or ready[:TOP]

    def genre_sources(film):
        """장르를 출처별로 나눈다. 예: {'원래 그래프': ['코미디'], 'OMDb': ['드라마']}"""
        out = {}
        for _, b, d in g.out_edges(film, data=True):
            if d["rel"] == "HAS_GENRE":
                for s in d.get("source", "원래 그래프").split(", "):
                    out.setdefault(s, []).append(g.nodes[b]["name"])
        return out

    return search


# ---------- ③ 답 쓰기 (AI)와 답 검사 (코드) ----------
def find_mistake(answer, rows, facts, names):
    """AI가 쓴 답에 찾은 사실과 다른 점수나 이름이 있으면 그 내용을, 없으면 None을 돌려준다.

    점수와 이름만 본다. 문장의 뜻이 맞는지는 확인하지 못한다.
    """
    def numbers(text):
        percent = {float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)}
        point = {float(n) for n in re.findall(r"(?<![\d.])(\d\.\d|\d+(?=\s*점(?!\s*만점)))(?!\d|\s*%)", text)}
        return percent, point

    always = [a | b for a, b in zip(numbers(facts["질문"] + " ".join(facts["꼭 밝힐 점"])),
                                    ({float(CRITIC_HIGH)}, {float(AUDIENCE_HIGH)}))]
    for line in answer.splitlines():
        here = [r for r in rows if r["title"] in line] or rows  # 영화 이름이 있는 줄은 그 영화의 점수만 허용한다
        for found, ok, key in zip(numbers(line), always, ("critic", "audience")):
            wrong = found - ok - {float(r[key]) for r in here if r[key] is not None}
            if wrong:
                return f"점수 {sorted(wrong)[0]:g}"
    known = json.dumps(facts, ensure_ascii=False)
    bold = set(re.findall(r"\*\*(.+?)\*\*", answer))
    # 두 글자 이름은 '공유'처럼 흔한 낱말과 헷갈려, 굵게 쓴 것만 본다
    stranger = next((n for n in names if n not in known and (n in bold or len(n) > 2 and n in answer)), None)
    return f"이름 '{stranger}'" if stranger else None


def plain_answer(rows, notes):
    """AI의 답을 버렸을 때 코드가 대신 쓰는 답"""
    def line(r):
        critic = "없음" if r["critic"] is None else f"{r['critic']}%"
        audience = "없음" if r["audience"] is None else f"{r['audience']}점"
        return f"- **{r['title']}**: 평론가 {critic}, 관객 {audience}"
    return "\n".join(["찾은 영화입니다.", "", *map(line, rows), "", *(f"- 참고: {n}" for n in notes)])


def make_write(g):
    names = [d["name"] for _, d in g.nodes(data=True) if d["kind"] in ("Film", "Person")]

    def write(state: State):
        facts = {"질문": state["question"], "조건": state["cond"],
                 "찾은 영화": [{k: v for k, v in r.items() if k != "id"} for r in state["rows"]],
                 "따라간 사실": state["triples"], "꼭 밝힐 점": state["notes"]}
        answer = ask_claude(
            "영화를 고르는 사람에게 존댓말로 짧게 답하라. 아래 '사실'에 있는 것만 쓰고, 네가 아는 영화 지식은 절대 덧붙이지 마라.\n"
            "- 평론가 점수는 로튼토마토의 %(좋게 본 평론가 비율), 관객 점수는 IMDb 10점 만점이다.\n"
            "- 조건의 score가 both이면 label(둘 다 높음, 평론가만 높음, 관객만 높음)별로 나누어 보여 준다. "
            "critic이나 audience이면 준 순서 그대로 보여 준다.\n"
            "- 여기 있는 영화는 조건에 맞는 영화의 일부일 수 있다. '그런 영화는 없다'처럼 전체를 단정하지 마라.\n"
            "- 물어본 장르가 한 출처에만 있으면 '원래 그래프에서는 코미디, OMDb에서는 드라마·스릴러'처럼 출처를 밝힌다.\n"
            "- '꼭 밝힐 점'은 빠뜨리지 않는다. 점수가 없어 순위에서 빠진 영화는 이름과 점수까지 알려 준다. "
            "점수가 없다고 되어 있으면 순위를 매기지 않는다.",
            f"질문: {state['question']}\n\n사실:\n{json.dumps(facts, ensure_ascii=False)}")
        mistake = find_mistake(answer, state["rows"], facts, names)
        if mistake:
            return {"answer": plain_answer(state["rows"], state["notes"]),
                    "check": f"AI가 쓴 답을 버리고, 코드가 찾은 결과를 그대로 보여 줍니다. (찾은 사실에 없는 내용: {mistake})"}
        return {"answer": answer, "check": "AI가 쓴 답의 점수와 이름이 찾은 사실과 맞는지 코드로 확인했습니다."}

    return write


def not_found(state: State):
    """AI를 부르지 않는 길"""
    why = state["notes"][0] if state.get("notes") else "무엇을 찾을지 알 수 없었어요. 배우, 감독, 장르나 점수를 넣어 물어봐 주세요."
    return {"answer": f"이 그래프에서는 {why.rstrip(' ')}{'' if why.endswith(chr(10)) else ' '}실제로 없다는 뜻이 아니라, 이 데이터에 없다는 뜻이에요."
            if state.get("notes") else why}


# ---------- 노드를 이어 에이전트로 만들기 ----------
def build_agent(graph):
    flow = StateGraph(State)
    flow.add_node("understand", understand)
    flow.add_node("search", make_search(graph))
    flow.add_node("write", make_write(graph))
    flow.add_node("not_found", not_found)
    flow.add_edge(START, "understand")
    flow.add_edge("understand", "search")
    flow.add_conditional_edges("search", lambda s: "write" if s["rows"] else "not_found", ["write", "not_found"])
    flow.add_edge("write", END)
    flow.add_edge("not_found", END)
    return flow.compile()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "송강호가 출연한 코미디 영화 중에서 관객 점수가 가장 높은 영화를 추천해 줘"
    for name, graph in (("바꾸기 전", build_before()), ("바꾼 후", build_after())):
        result = build_agent(graph).invoke({"question": question})
        print(f"\n===== {name} =====\n조건: {result['cond']}\n{result['answer']}")
        for h, r, t, memo in result["triples"]:
            print(f"  ({h}) -{r}-> ({t})" + (f"  [{memo}]" if memo else ""))
