"""Run from the repository root with python3 -B -m unittest discover -s tests."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import assemble
import kstep
import verify_results


class TestRelease(unittest.TestCase):
    def test_results(self):
        verify_results.main()

    def test_reject_incomplete_weights(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(kstep, "DATA", Path(td)):
                with self.assertRaises(ValueError):
                    dict(kstep.fingerprints())

    def test_path_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                assemble.path_at(td, "../outside")
            p = Path(td) / "file"
            p.write_bytes(b"x")
            with self.assertRaises(ValueError):
                assemble.check(p, "0" * 64)

    def test_two_ranks_and_limits(self):
        for number in (0, 1):
            addr = f"10.0.0.{number+1}"
            env = dict(KSTEP_MASTER="10.0.0.1", KSTEP_IP=addr, KSTEP_IFACE="test0",
                       KSTEP_HCA="mock:1", KSTEP_GID_INDEX="3")
            with patch.dict(os.environ, env):
                ev, flags = kstep.network(number)
                self.assertEqual(ev["VLLM_HOST_IP"], addr)
                self.assertEqual(ev["GX_RANK"], str(number))
                for k, v in {"node-rank": str(number), "max-num-seqs": "16", "max-model-len": "262144",
                             "host": "127.0.0.1", "tensor-parallel-size": "2", "served-model-name": "dgx-local"}.items():
                    self.assertEqual(flags[flags.index("--" + k)+1], v)
                self.assertEqual(flags.count("--enable-prefix-caching"), 1)
                self.assertNotIn("--no-enable-prefix-caching", flags)
                self.assertIn("--enable-prompt-tokens-details", flags)
                self.assertEqual(flags[flags.index("--prefix-match-unit")+1], "64")
                self.assertEqual(flags[flags.index("--block-size")+1], "1344")
                self.assertEqual(flags.count("--headless"), number)
                self.assertNotIn("--num-gpu-blocks-override", flags)
                with self.assertRaises(ValueError):
                    kstep.network(1-number)

    def test_overlay_plan(self):
        self.assertEqual(len(list(kstep.sources())), 51)
        self.assertEqual(len(assemble.read(assemble.PLAN / "manifest.json")), 45)
        for name, record in assemble.read(assemble.PLAN / "manifest.json").items():
            if "edits_sha256" in record:
                plan = assemble.check(assemble.PLAN / "edits" / (name + ".json"), record["edits_sha256"])
                self.assertEqual(assemble.read(plan)["target"], name)
            if record["source"] == "local":
                assemble.check(assemble.PLAN / "new" / name, record["expected"])

    def test_role_policies(self):
        policy = assemble.read(assemble.CFG / "live.json")
        self.assertEqual(policy["core7"], [[5, 2, 1, 1]])
        seq = ["".join(str(n) for n in row) for row in policy["sd_pattern"]]
        self.assertEqual(seq, ["3111", "4111", "3211", "3111"] * 2)
        self.assertEqual(assemble.read(assemble.CFG / "gateway.json"), {"EXP_MERGE": "R", "EXP_RULE": "CFMAP"})


if __name__ == "__main__":
    unittest.main()
