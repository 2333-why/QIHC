import pytest
from .frozen import manifest, one, prediction
from .common import save, digest


def test_freeze_binds_exact_inputs(tmp_path):
    c = {"id": "n-test", "question": "test"}
    f = prediction(tmp_path, c)
    cfg = {"test": 1}
    save(f, dict(settings=cfg, case_id=c["id"], value=dict(model=None)))
    p = tmp_path / "predictions/frozen.json"
    save(p, dict(settings=cfg, hashes={c["id"]: digest(f)}))
    h, key = manifest(tmp_path, cfg, [c])
    task = tmp_path, c, h[c["id"]], cfg, key
    assert one(task) == one(task)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        manifest(tmp_path, {"test": 2}, [c])
    save(f, dict(tampered=True))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        one(task)
