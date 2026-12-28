"""바꾸기 전과 후의 그래프를 같은 시작 노드, 같은 반경, 같은 노드 상한으로 그린다."""
from pathlib import Path

from pyvis.network import Network

from build_graph import build_after, build_before, node_id

OUT = Path(__file__).parent / "output"
START, RADIUS, LIMIT = node_id("Person", "송강호"), 2, 60

KIND_COLOR = {"Person": "#4C78A8", "Film": "#F2A541", "Genre": "#59A14F", "Award": "#B0B0B0",
              "Organization": "#9C755F", "Theme": "#B07AA1", "Location": "#76B7B2"}
NEW_COLOR = {"STARRED_IN": "#D62728", "SUBGENRE_OF": "#8E44AD"}  # 새로 만든 관계
REL_KO = {"ACTED_IN": "출연", "DIRECTED": "감독", "WON_AWARD": "수상", "HAS_GENRE": "장르",
          "PRODUCED_OR_DISTRIBUTED_BY": "제작·배급", "HAS_THEME": "소재", "SET_IN": "배경",
          "STARRED_IN": "주연", "SUBGENRE_OF": "하위 장르"}
KIND_KO = {"Person": "인물", "Film": "영화", "Genre": "장르", "Award": "상", "Organization": "회사",
           "Theme": "소재", "Location": "장소"}
MEANING = {"ACTED_IN": "이 배우가 이 영화에 나왔다", "DIRECTED": "이 감독이 이 영화를 만들었다",
           "WON_AWARD": "이 상을 받았다", "HAS_GENRE": "이 영화는 이 장르다",
           "PRODUCED_OR_DISTRIBUTED_BY": "이 회사가 제작·배급했다", "HAS_THEME": "이 소재를 다룬다",
           "SET_IN": "이곳이 배경이다", "STARRED_IN": "이 배우가 주연이다 (새 관계)",
           "SUBGENRE_OF": "이 장르는 저 장르에 속한다 (새 관계)"}

# 점을 클릭했을 때 켜지는 선의 색 (관계마다 다르게)
CLICK_COLOR = {"ACTED_IN": "#1F77B4", "DIRECTED": "#FF7F0E", "WON_AWARD": "#C9A100", "HAS_GENRE": "#2CA02C",
               "PRODUCED_OR_DISTRIBUTED_BY": "#9C755F", "HAS_THEME": "#E377C2", "SET_IN": "#17BECF", **NEW_COLOR}

# 점을 클릭하면 이어진 선만 색을 켜고 나머지는 흐리게 한다. 빈 곳을 클릭하면 처음으로 돌아간다.
CLICK_JS = """
<script>
const original = edges.get().map(e => ({id: e.id, color: e.color, width: e.width, hot: e.hot, rel: e.rel}));
function highlight(nodeId) {
  const mine = new Set(nodeId === undefined ? [] : network.getConnectedEdges(nodeId));
  edges.update(original.map(e =>
    nodeId === undefined ? {id: e.id, color: e.color, width: e.width}
    : mine.has(e.id) ? {id: e.id, color: e.hot, width: 4}
    : {id: e.id, color: "#F0F0F0", width: 1}));
  // 맨 위 설명판에 클릭한 점의 이름과 관계별 선 개수를 적는다.
  const count = {};
  original.forEach(e => { if (mine.has(e.id)) count[e.rel] = (count[e.rel] || 0) + 1; });
  document.querySelectorAll("[data-rel]").forEach(el => {
    const n = count[el.dataset.rel] || 0;
    el.querySelector("b").textContent = nodeId === undefined ? "" : ` ${n}개`;
    el.style.opacity = nodeId === undefined || n ? 1 : 0.3;
  });
  document.getElementById("picked").textContent = nodeId === undefined ? "점을 클릭해 보세요"
    : `${nodes.get(nodeId).label}: 이 그림에서 이어진 선 ${mine.size}개`;
}
network.on("click", p => highlight(p.nodes[0]));
network.once("stabilizationIterationsDone", () => network.setOptions({physics: false}));
</script>
"""


def pick_nodes(g, start, radius, limit):
    """시작 노드에서 한 걸음씩 넓혀 가며, 이웃이 많은 노드부터 상한까지 고른다."""
    und = g.to_undirected(as_view=True)
    picked, frontier = [start], [start]
    for _ in range(radius):
        near = {n for f in frontier for n in und.neighbors(f)} - set(picked)
        frontier = sorted(near, key=lambda n: (-len(set(und.neighbors(n))), n))[: limit - len(picked)]
        picked += frontier
    return picked


def edge_style(d):
    """바꾼 부분만 색으로 강조한다. OMDb에서 온 장르 선은 초록이다."""
    if d["rel"] in NEW_COLOR:
        return NEW_COLOR[d["rel"]], 4
    if d["rel"] == "HAS_GENRE" and d.get("source") == "OMDb":
        return "#2CA02C", 2
    return "#CCCCCC", 1


def legend():
    """색마다 무슨 뜻인지 적은 설명판"""
    dots = " ".join(f'<span style="color:{c}">●</span> {KIND_KO[k]}' for k, c in KIND_COLOR.items())
    lines = "".join(f'<span data-rel="{r}" style="display:inline-block;margin-right:18px">'
                    f'<span style="color:{c};font-weight:bold">━ {REL_KO[r]}</span><b></b> '
                    f'<small>{MEANING[r]}</small></span>' for r, c in CLICK_COLOR.items())
    return (f'<div style="margin:8px;font-family:sans-serif;line-height:1.7"><b id="picked" style="font-size:18px">'
            f'점을 클릭해 보세요</b><br>{lines}<br><small>점 색: {dots} &nbsp;|&nbsp; 클릭하기 전: 빨강 = 주연, '
            f'초록 = OMDb에서 새로 온 장르, 보라 = 하위 장르, 회색 = 원래 있던 관계</small></div>')


def to_html(g, nodes, start=None):
    net = Network(height="720px", width="100%", directed=True, cdn_resources="in_line")
    for n in nodes:
        d = g.nodes[n]
        tip = f"{d['name']} ({d['kind']})"
        if "audience" in d:
            tip += f"\n평론가 {d.get('critic', '없음')}% / 관객 {d['audience']}"
        net.add_node(n, label=d["name"], title=tip, color=KIND_COLOR[d["kind"]],
                     size=32 if n == start else 16)
    # 같은 두 점 사이의 같은 관계(여러 번 받은 상 등)는 선 하나로 모으고, 메모는 줄로 나열한다.
    lines = {}
    for a, b, d in g.subgraph(nodes).edges(data=True):
        memo = ", ".join(f"{k}: {v}" for k, v in d.items() if k != "rel")
        lines.setdefault((a, b, d["rel"]), (edge_style(d), []))[1].append(memo)
    for (a, b, rel), ((color, width), memos) in lines.items():
        net.add_edge(a, b, title="\n".join([REL_KO[rel], *filter(None, memos)]), color=color, width=width,
                     hot=CLICK_COLOR[rel], rel=rel)
    net.set_options('{"physics": {"barnesHut": {"springLength": 130}, "stabilization": {"iterations": 200}}}')
    html = net.generate_html().replace("<body>", "<body>" + legend(), 1)
    return html.replace("</body>", CLICK_JS + "</body>")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for label, g in (("before", build_before()), ("after", build_after())):
        nodes = pick_nodes(g, START, RADIUS, LIMIT)
        (OUT / f"{label}.html").write_text(to_html(g, nodes, START), encoding="utf-8")
        print(label, "노드", len(nodes), "관계", g.subgraph(nodes).number_of_edges())
