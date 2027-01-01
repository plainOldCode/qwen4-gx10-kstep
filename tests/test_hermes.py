"""Check the public, de-identified Hermes figures without a live service."""
import contextlib
import io
import unittest
from statistics import median

import verify_hermes


class HermesResults(unittest.TestCase):
    def test_auto_compaction(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify_hermes.check_auto()

    def test_paired_replay(self):
        with contextlib.redirect_stdout(io.StringIO()):
            groups = verify_hermes.measure()
        for n, successes, wins, expected in ((8, 6, 8, 1.75), (16, 15, 13, 2.21)):
            local, luna = groups["B", n], groups["D", n]
            for group, passed in ((local, successes), (luna, n)):
                self.assertEqual(sum(x["compressed"] for x in group.values()), passed)
                self.assertEqual(sum(x["joint"] for x in group.values()), passed)
                self.assertTrue(all(x["tps"] < 50 for x in group.values()))
            self.assertEqual(sum(luna[i]["tps"] > local[i]["tps"] for i in local), wins)
            ratio = (median(x["tps"] for x in luna.values())
                     / median(x["tps"] for x in local.values()))
            self.assertEqual(round(ratio, 2), expected)
            self.assertTrue(all(local[i]["review_input"] == luna[i]["review_input"]
                                for i in local))
