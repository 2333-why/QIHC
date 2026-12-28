"""Check the report-only export against paired outcomes across both main suites."""

from .paper_tables import collect


def test_counts_pairing_and_replicas():
    counts, contrasts = collect()
    rows = {(r["experiment"], r["group"], r["arm"]): r for r in counts}
    assert len(rows) == len(counts)
    for group, size, hits, exact in [
        ("evaluation", 912, 2284, 894),
        ("public", 780, 1368, 520),
    ]:
        full = rows["E005-1.64", group, "fresh_post"]
        assert (full["paired_runs"], full["hits"]) == (3 * size, hits)
        det = rows["E005-1.64", group, "exact"]
        assert (det["distinct_trials"], det["distinct_hits"]) == (size, exact)
    primary = [
        r for r in contrasts if r["experiment"] == "E005-1.64" and r["p_holm"] != ""
    ]
    assert len(primary) == 8
    assert all(r["delta_pp"] > 0 and r["ci95_low_pp"] > 0 for r in primary)
    ratio = next(
        r
        for r in contrasts
        if r["experiment"] == "E005-1.68" and r["right"] == "sampled"
    )
    assert ratio["metric"] == "cover_quality"
    assert (ratio["wins"], ratio["losses"]) == (1487, 0)
