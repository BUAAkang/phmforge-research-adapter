import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phmforge_bench import ibm99, model_api


class PortableTaskTests(unittest.TestCase):
    def test_edition_and_two_bundled_tasks(self):
        index = ibm99.read(ibm99.MANIFEST)
        self.assertEqual(len(index["tasks"]), 99)
        self.assertEqual(sum(bool(t["argv"]) for t in index["tasks"].values()), 98)
        with TemporaryDirectory() as temp:
            for task in ("bess_cost_001", "bess_health_002"):
                root = Path(temp) / task
                ibm99.prepare(index, task, root)
                self.assertEqual((root / "prompt.txt").read_text(), index["tasks"][task]["prompt"])
                with self.assertRaises(FileExistsError):
                    ibm99.prepare(index, task, root)
            csv = Path(temp) / "bess_health_002/observation_prefixes/B0005.csv"
            self.assertTrue(csv.is_file())
            self.assertFalse(list(Path(temp).rglob("evaluator*")))

    def test_incomplete_pack_leaves_no_episode(self):
        index = ibm99.read(ibm99.MANIFEST)
        with TemporaryDirectory() as temp:
            root = Path(temp) / "episode"
            with self.assertRaises(FileNotFoundError):
                ibm99.prepare(index, "pdm_rul_002", root)
            self.assertFalse(root.exists())
            self.assertEqual(list(Path(temp).iterdir()), [])


class GatewayTests(unittest.TestCase):
    def test_per_client_key_issuance_and_revocation(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            keys, output = d / "clients", d / "client.key"
            model_api.issue(keys, "alice", output)
            bearer = "Bearer " + output.read_text().strip()
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertTrue(model_api.authorized(bearer, keys))
            self.assertFalse(model_api.authorized(bearer + "0", keys))
            with self.assertRaises(FileExistsError):
                model_api.issue(keys, "alice", d / "duplicate.key")
            self.assertFalse((d / "duplicate.key").exists())
            self.assertNotIn(output.read_text().strip(), (keys / "alice.sha256").read_text())
            model_api.key_record(keys, "alice").unlink()
            self.assertFalse(model_api.authorized(bearer, keys))

    def test_chat_bounds_and_route(self):
        msg = {"model":"m","messages":[{"role":"user","content":"message"}]}
        good = dict(msg, max_completion_tokens=12)
        model_api.validate_chat(good, "m", 12)
        self.assertEqual(good["max_tokens"], 12)
        for bad in (dict(msg, model="other"), dict(msg, max_tokens=13), dict(msg, tools=[{"type":"web_search"}]),
                    dict(msg, messages=[{"role":"user","content":[{"type":"image_url","image_url":"x"}]}])):
            with self.assertRaises(ValueError):
                model_api.validate_chat(bad, "m", 12)
        with self.assertRaises(ValueError):
            model_api.infer("http://insecure.example/v1", "demo", "m", "text")


if __name__ == "__main__":
    unittest.main()
