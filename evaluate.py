"""확인 문항을 바꾸기 전과 후의 에이전트에 똑같이 넣고 결과를 나란히 저장한다. 판정은 사람이 읽고 data/verdicts.csv에 적는다."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent import build_agent
from build_graph import build_after, build_before

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "check_results.csv"


def run(job):
    agent, question = job
    return agent.invoke({"question": question})


if __name__ == "__main__":
    checks = list(csv.DictReader((ROOT / "data" / "checks.csv").open(encoding="utf-8")))
    agents = {"바꾸기 전": build_agent(build_before()), "바꾼 후": build_agent(build_after())}
    jobs = [(a, c["질문"]) for c in checks for a in agents.values()]
    with ThreadPoolExecutor(6) as pool:
        results = iter(list(pool.map(run, jobs)))

    rows = []
    for c in checks:
        for when in agents:
            r = next(results)
            rows.append({"번호": c["번호"], "질문": c["질문"], "그래프": when, "기대 결과": c["기대 결과"],
                         "찾은 영화": ", ".join(x["title"] for x in r["rows"]), "답": r["answer"],
                         "따라간 삼중항": " / ".join(f"{h} -{rel}-> {t}" for h, rel, t, _ in r["triples"])})
            print(f"[{c['번호']} {when}] {rows[-1]['찾은 영화'] or '(없음)'}  {' / '.join(r['notes'])}")
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("저장:", OUT.name)
