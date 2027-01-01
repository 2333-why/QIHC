import unittest
from .score_frozen import validate


class FlatManifest(unittest.TestCase):
    def test_flat(self):
        cfg = dict(version="v", lock="h", sources="f")
        data = dict(cfg, tracks={"a": "u", "b": "t"})
        self.assertEqual(validate(data, cfg, ["a", "b"]), data["tracks"])
        for bad in (
            dict(data, version="wrong"),
            dict(data, binding=cfg),
            dict(data, tracks={"a": "u"}),
        ):
            with self.assertRaises(Exception):
                validate(bad, cfg, ["a", "b"])
