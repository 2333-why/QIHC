"""Exercise evidence, original-problem scoring, binary training and resumable selection."""

from copy import deepcopy
import itertools


from experiments.witness_verifier_v1 import evidence, gpu, tempering
from qihc.experiment_runtime.storage import load, save


def spec():
    return dict(
        schema="bounded-integer-v2",
        variables=[dict(name=f"x{i}", lower=0, upper=1) for i in range(3)],
        constraints=[dict(id="capacity", a=[1, 1, 1], op="le", rhs=1)],
        logic=[],
        objective=dict(sense="max", linear=[3, 2, 1], quadratic=[]),
    )


def test_disagreement_and_domain():
    good = spec()
    bad = deepcopy(good)
    bad["constraints"][0]["rhs"] = 3
    bad["objective"]["sense"] = "min"
    for src in gpu.SOURCES:
        pool, attempts, clamp = evidence.states((bad, good), "case", src)
        assert len(pool) <= 96
        assert (attempts == 0) == (src == "uniform")
        if src == "pbit_clamp":
            assert clamp is not None
        qs = evidence.questions((bad, good), pool, "case")
        assert all(q["left"] != q["right"] for q in qs)
        vectors = [tuple(x) for q in qs for x in (q["x"], q["y"]) if x is not None]
        assert len(set(vectors)) == len(vectors)
    qs = evidence.questions(
        (bad, good), list(itertools.product(range(2), repeat=3)), "case"
    )
    assert evidence.decision([q["right"] for q in qs], qs)[0] == 1
    assert evidence.decision([0.5] * len(qs), qs)[0] == 0
    assert evidence.decision([qs[0]["left"]] + [q["right"] for q in qs[1:]], qs)[0] == 0
    assert evidence.parent_id("task__example__variant2") == "task__example"


def test_tempering_budget_and_swap():
    m = spec()
    for ex in (False, True):
        ans = tempering.solve(m, "tiny", 17, ex)
        assert ans["x"] == [1, 0, 0] and ans["heat_bath_attempts"] == 20480
        assert ans["swap_attempts"] == (280 if ex else 0)
        assert ans["accepted_swaps"] <= ans["swap_attempts"]
    assert tempering.exchange_log_ratio(2.0, 1.0, -1.0, 1.0) == -2.0
    fixed = deepcopy(m)
    for v in fixed["variables"]:
        v["upper"] = 0
    assert tempering.solve(fixed, "tiny", 17, True)["heat_bath_attempts"] == 0


def test_binary_adapter_and_resume(tmp_path, monkeypatch):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from experiments.posttraining_v1.engine import Engine
    from experiments.witness_verifier_v1 import common

    model_dir = tmp_path / "model"
    tok = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "0": 1, "1": 2, "<eos>": 3, "<pad>": 4}, unk_token="<unk>"
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>"
    ).save_pretrained(model_dir)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=5,
            hidden_size=24,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            intermediate_size=32,
            head_dim=8,
        )
    ).save_pretrained(model_dir)
    torch.manual_seed(17)
    engine = Engine(model_dir, device="cpu")
    base = tmp_path / "judge.pt"
    torch.save(engine.snapshot(), base)
    monkeypatch.setattr(gpu, "RUN", tmp_path)
    monkeypatch.setattr(common, "RUN", tmp_path)
    m = dict(judge=str(base))
    save(tmp_path / "manifest.json", m)
    c = dict(
        dataset="nlco",
        id="a",
        variable_names=["x0", "x1", "x2"],
        question="Select at most one item; maximize 3x0+2x1+x2.",
    )
    train = evidence.train_rows(
        {"nlco": [dict(case=c, gold=spec(), cards=[])], "dcp": []}, []
    )
    assert {r["label"] for r in train} == {0, 1} and {r["task"] for r in train} == {
        "order",
        "feasible",
    }
    save(tmp_path / "train.json", train)
    save(tmp_path / "validation.json", train[:1])
    gpu.train(engine, m)
    outfile = tmp_path / "trained/adapter.pt"
    stamp = outfile.stat().st_mtime_ns
    gpu.train(engine, m)
    assert outfile.stat().st_mtime_ns == stamp
    assert 0 <= load(tmp_path / "validation_trained.json")[0]["probability"] <= 1
    assert load(tmp_path / "trained/steps/00000.json")["gradient_norm"] > 0
    right = spec()
    left = deepcopy(right)
    left["constraints"][0]["rhs"] = 3
    save(tmp_path / "cases.json", [c])
    save(common.path("incumbent", c), left)
    save(common.path("candidate", c), dict(model=right, calls=[]))
    gpu.classify(engine, m, 0)
    for j in gpu.JUDGES:
        record = load(common.path(j, c))
        assert set(record) == set(gpu.SOURCES)
        assert all(0 <= p <= 1 for r in record.values() for p in r["probabilities"])
