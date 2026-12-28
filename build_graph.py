"""삼중항으로 '바꾸기 전' 그래프와 '바꾼 후' 그래프를 만든다."""
import json
from collections import Counter
from pathlib import Path

import networkx as nx

DATA = Path(__file__).parent / "data"

# OMDb의 영어 장르를 그래프에서 쓰는 한글 이름으로 바꾼다.
GENRE_KO = {
    "Action": "액션", "Adventure": "모험", "Animation": "애니메이션", "Biography": "전기",
    "Comedy": "코미디", "Crime": "범죄", "Documentary": "다큐멘터리", "Drama": "드라마",
    "Family": "가족", "Fantasy": "판타지", "History": "역사", "Horror": "공포",
    "Music": "음악", "Musical": "뮤지컬", "Mystery": "미스터리", "Romance": "로맨스",
    "Sci-Fi": "Sf", "Short": "단편", "Sport": "스포츠", "Thriller": "스릴러", "War": "전쟁",
}

# 작은 장르 -> 큰 장르 (2단계에서 사용자가 확인한 표)
SUBGENRE = {
    "블랙 코미디": ["코미디"],
    "심리 스릴러": ["스릴러"], "범죄 스릴러": ["범죄", "스릴러"], "액션 스릴러": ["액션", "스릴러"],
    "심리 공포": ["공포"], "초자연 공포": ["공포"], "포크 호러": ["공포"], "오컬트호러": ["공포"],
    "Sf 공포": ["Sf", "공포"],
    "역사 드라마": ["역사", "드라마"], "전쟁 드라마": ["전쟁", "드라마"], "전기 드라마": ["드라마"],
    "멜로": ["로맨스"], "서스펜스": ["스릴러"],
    "좀비": ["공포"], "오컬트": ["공포"], "괴수": ["공포"], "괴물": ["공포"],
    "갱스터 누아르": ["범죄"], "액션 느와르": ["액션", "범죄"],
}


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def node_id(kind, name):
    """영화 '괴물'과 장르 '괴물'이 한 점으로 합쳐지지 않게 종류를 앞에 붙인다."""
    return f"{kind}:{name}"


def add_node(g, kind, name):
    nid = node_id(kind, name)
    if nid not in g:
        g.add_node(nid, name=name, kind=kind)
    return nid


def film_names(imdb_ids):
    """'괴물'과 '괴물 (2006년 영화)'처럼 같은 영화의 이름을 짧은 쪽 하나로 모은다."""
    best = {}
    for name, imdb in imdb_ids.items():
        best[imdb] = min(best.get(imdb, name), name, key=len)
    return {name: best[imdb] for name, imdb in imdb_ids.items()}


def build_before():
    """원래 스키마에 영화만 더한 그래프. 관계의 속성(연도, 배역, 작품명 등)도 그대로 둔다."""
    same = film_names(read("imdb_ids.json"))
    g = nx.MultiDiGraph()
    for t in read("triples.json"):
        h, tail = [same.get(t[k], t[k]) if t[k + "_type"] == "Film" else t[k] for k in ("h", "t")]
        a, b = add_node(g, t["h_type"], h), add_node(g, t["t_type"], tail)
        props = {k: v for k, v in t["props"].items() if v}
        # 같은 상을 다른 해에 받았으면 다른 사실이므로 따로 둔다. 나머지 중복은 합친다.
        key = t["r"]
        if key == "WON_AWARD":
            key += "|" + "|".join(str(props.get(k, "")) for k in ("year", "category", "work"))
        if g.has_edge(a, b, key):
            for k, v in props.items():
                g[a][b][key].setdefault(k, v)
        else:
            g.add_edge(a, b, key, rel=t["r"], **props)
    fix_errors(g)
    add_more_films(g)
    return g


def fix_errors(g):
    """원본 삼중항의 틀린 사실을 바로잡는다. 원본 파일은 그대로 두고, 고친 내용과 근거는 corrections.json에 적는다."""
    for c in read("corrections.json"):
        film, rel = node_id("Film", c["film"]), c["relation"]
        g.remove_edge(node_id("Person", c["wrong"]), film, rel)
        g.add_edge(add_node(g, "Person", c["right"]), film, rel, rel=rel, source="직접 확인")


def add_more_films(g):
    """위키데이터에서 받은 한국 영화와 출연진을 더한다. 전후 그래프에 똑같이 들어가고, 이미 있는 선은 그대로 둔다."""
    for info in read("more_films.json").values():
        film = add_node(g, "Film", info["title"])
        for names, rel in ((info["directors"], "DIRECTED"), (info["actors"], "ACTED_IN")):
            for name in names:
                person = add_node(g, "Person", name)
                if not g.has_edge(person, film, rel):
                    g.add_edge(person, film, rel, rel=rel, source="위키데이터")


def build_after():
    """바꾼 스키마 = 원래 그래프 + 점수(속성) + 장르 출처(속성) + 하위 장르(관계) + 주연(관계)"""
    g = build_before()
    imdb_ids, omdb, leads = read("imdb_ids.json"), read("omdb_raw.json"), read("leads.json")
    same = film_names(imdb_ids)

    for _, _, d in g.edges(data=True):
        if d["rel"] == "HAS_GENRE":
            d["source"] = "원래 그래프"

    for imdb, name in {imdb_ids[n]: same[n] for n in imdb_ids}.items():
        film, info = node_id("Film", name), omdb[imdb]

        # 1) 점수: 영화 노드의 속성
        rotten = [r["Value"] for r in info["Ratings"] if r["Source"] == "Rotten Tomatoes"]
        if rotten:
            g.nodes[film]["critic"] = int(rotten[0].rstrip("%"))
        if info["imdbRating"] != "N/A":
            g.nodes[film]["audience"] = float(info["imdbRating"])
            g.nodes[film]["votes"] = int(info["imdbVotes"].replace(",", ""))

        # 2) 장르: OMDb 장르를 더하고 출처를 적는다
        for eng in info["Genre"].split(", "):
            if eng not in GENRE_KO:
                continue
            genre = add_node(g, "Genre", GENRE_KO[eng])
            if g.has_edge(film, genre, "HAS_GENRE"):
                g[film][genre]["HAS_GENRE"]["source"] = "원래 그래프, OMDb"
            else:
                g.add_edge(film, genre, "HAS_GENRE", rel="HAS_GENRE", source="OMDb")

        # 3) 주연: 출연 선은 그대로 두고 새 선을 하나 더 긋는다
        for actor in leads.get(imdb, []):
            g.add_edge(node_id("Person", actor), film, "STARRED_IN", rel="STARRED_IN", source="OMDb")

    # 4) 하위 장르: 작은 장르 -> 큰 장르
    for small, bigs in SUBGENRE.items():
        for big in bigs:
            g.add_edge(add_node(g, "Genre", small), add_node(g, "Genre", big), "SUBGENRE_OF", rel="SUBGENRE_OF")
    return g


def count_table(before, after):
    """전후 개수를 (항목, 전, 후) 줄로 돌려준다."""
    rows = [("노드 전체", len(before), len(after)),
            ("관계 전체", before.number_of_edges(), after.number_of_edges())]
    rel_b, rel_a = [Counter(d["rel"] for _, _, d in g.edges(data=True)) for g in (before, after)]
    rows += [(f"관계 {r}", rel_b[r], rel_a[r]) for r in sorted(rel_a, key=lambda r: -rel_a[r])]
    for key, label in (("critic", "평론가 점수가 있는 영화"), ("audience", "관객 점수가 있는 영화")):
        rows.append((label, *[sum(key in d for _, d in g.nodes(data=True)) for g in (before, after)]))
    return rows


if __name__ == "__main__":
    print("| 항목 | 바꾸기 전 | 바꾼 후 |\n| --- | --- | --- |")
    for label, b, a in count_table(build_before(), build_after()):
        print(f"| {label} | {b:,} | {a:,} |")
