import json
from experiments.local_edits_v1 import method
from experiments.boundary_feedback_v1 import policy
from experiments.dcp_external_v2.gpu import draft
from experiments.pbit_stack_v1 import feedback
from qihc.experiment_runtime.pbit_control import seed
from qihc.modeling.active_protocol_v2 import model_prompt
from .sampling import starts, pairs


def edit_message(c, m, arm):
    cid = c["id"]
    mode = arm if arm in ("sa", "pt", "uniform") else "pbit"
    if arm == "residual":
        xs = list(starts(m, cid, mode))
        pts = list(zip(xs[::2], xs[1::2]))
    else:
        pts = pairs(m, cid, mode)
    head, raw = method.edit_prompt(c, m, pts).rsplit("\n", 1)
    obj = json.loads(raw)
    obs = obj["observations"]
    if arm == "assignment":
        obj["observations"] = [{"x": r["x"]} for r in obs]
    if arm == "shuffle":
        for r, x in zip(obs, [o["x"] for o in obs[2:] + obs[:2]]):
            r["x"] = x
    if arm == "empty":
        obj["observations"] = []
    if arm in ("empty", "residual"):
        head = head.replace(
            "Consecutive observations form a sampled point and a neighbor. ", ""
        )
    return head + "\n" + method.dump(obj)


def proposal(c, base, arm, ask):
    if arm == "legacy" or arm.endswith("_prompt"):
        return feedback.propose(c, base, ask)
    if arm == "local" or arm.endswith("_edit") or base["model"] is None:
        return method.propose(c, base, ask)
    old = base["model"]
    msg = request = edit_message(c, old, arm)
    for i in range(2):
        text = ask(request, seed(c["id"], "row_patch", i))
        try:
            model = method.decode(text, c, old)
            return dict(
                model=model,
                action="keep" if model == old else "candidate_ready",
                retry=bool(i),
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OverflowError,
            AttributeError,
        ) as exc:
            request = (
                msg
                + "\nPrevious response failed: "
                + str(exc)[:200]
                + ". Return valid JSON."
            )
    return dict(model=old, action="patch_parse_error", retry=True)


def compile_only(c, base, ask):
    if base["model"] is not None:
        return dict(model=base["model"], action="already_valid")
    msg = (
        model_prompt(c)
        + "\nRepair the unparseable draft. Parser: "
        + str(base.get("error"))
        + "\nDraft: "
        + base.get("raw", "")
    )
    return draft(c, ask, msg, seed(c["id"], "repair"))


def reflect(c, base, ask):
    item = dict(case=c, seed=17, model=base["model"], baseline=base["model"])
    r = policy.shared(item, ask)
    return dict(r, model=r.get("candidate") or base["model"])


def double(c, base, r, ask):
    item = dict(case=c, seed=17, model=base["model"], baseline=base["model"])
    return policy.decide(item, "C", dict(r, model=base["model"]), ask)
