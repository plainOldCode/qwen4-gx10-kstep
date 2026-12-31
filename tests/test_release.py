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

    def test_gdn_limits(self):
        flags, env = kstep.ENGINE["flags"], kstep.ENGINE["env"]
        context = int(flags[flags.index("--max-model-len") + 1])
        block = int(flags[flags.index("--block-size") + 1])
        self.assertEqual(context, 262144)
        self.assertEqual(int(env["VP_RR_MAXLEN"]), context)
        self.assertEqual(env["VP_RR"], "1")
        self.assertEqual(int(env["VP_RR_SPARES"]), 2)
        self.assertIn("--use-replayssm", flags)
        self.assertEqual((context + block - 1) // block + int(env["VP_RR_SPARES"]), 198)

    def test_engine_checksums_match_runtime(self):
        manifest = assemble.read(assemble.PLAN / "manifest.json")
        runtime = assemble.read(assemble.PLAN / "runtime.json")["files"]
        self.assertEqual({k: v["expected"] for k, v in manifest.items()},
                         {row["file"]: row["sha"] for row in runtime})
        for name in ("sched/scheduler.py", "single_type_kv_cache_manager.py"):
            path = "vllm/v1/core/" + name
            changes = assemble.PLAN / "edits" / (path + ".json")
            self.assertEqual(assemble.read(changes)["target"], path)
        manager = assemble.PLAN / "edits/vllm/v1/core/single_type_kv_cache_manager.py.json"
        self.assertIn("KStep GDN", assemble.read(manager)["change_notice"])

    def test_boundary_measurements(self):
        records = assemble.read(assemble.ROOT / "results/gdn-boundary.json")["records"]
        self.assertEqual([r["total"] for r in records], [260770, 262119, 262144, 260770])
        self.assertEqual([r["finish"] for r in records], ["stop", "stop", "length", "stop"])
        for row in records:
            self.assertEqual(row["total"], row["prompt"] + row["generated"])
            self.assertLessEqual(row["generated"], row["max_tokens"])
            self.assertLessEqual(row["cached"], row["prompt"])
            self.assertTrue(row["valid_prefix"])
        self.assertEqual(records[-1]["cached"], 260672)

    def test_role_policies(self):
        policy = assemble.read(assemble.CFG / "live.json")
        self.assertEqual(policy["core7"], [[5, 2, 1, 1]])
        seq = ["".join(str(n) for n in row) for row in policy["sd_pattern"]]
        self.assertEqual(seq, ["3111", "4111", "3211", "3111"] * 2)
        self.assertEqual(assemble.read(assemble.CFG / "gateway.json"), {"EXP_MERGE": "R", "EXP_RULE": "CFMAP"})


if __name__ == "__main__":
    unittest.main()
