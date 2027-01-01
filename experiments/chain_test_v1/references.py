"""External check of all optima before seeing any new model predictions."""

from .design import OUT, LOCK, N, load, digest, require, verify, study
from experiments.paper_evidence_v1.questions import solve, payload_of, incidence
from experiments.contract_feedback_v1.report import canonical

MAN = "a88fa447c8286289fc68a2469441fb01beee76655b0da647a28673bacd38b44d"


def audit():
    require(digest(LOCK) == MAN, "unexpected frozen panel")
    h = load(LOCK)
    for name in ("cases", "graphs", "references", "optima"):
        require(digest(OUT / (name + ".json")) == h[name], name)
    cs, gs, refs, targets = [
        load(OUT / (k + ".json")) for k in ("cases", "graphs", "references", "optima")
    ]
    verify(gs, cs)
    require(len(refs) == len(targets) == N, "full reference set")
    count = 0
    for c in cs:
        n = len(c["variable_names"])
        r = refs[c["id"]]
        data = payload_of(c["question"])
        require(incidence("MAXCUT", n, data) == canonical(r["gold"]), "model")
        solutions = sorted(solve("MAXCUT", n, data))
        require(solutions == targets[c["id"]] and solutions, "optima")
        require(
            all(
                study.cut(j, data["undirected edges"]) == r["optimum"]
                for j in solutions
            ),
            "value",
        )
        count += len(solutions)
    print("Independent elimination confirmed", len(cs), "graphs and", count, "optima")


if __name__ == "__main__":
    audit()
