"""Offline checks for API limits and the tool retry budget."""
import json
import unittest
from pathlib import Path

from adapter import limits, t_transport


class OutputBudgetTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "config" / "request-parameters.json"
        self.defaults = json.loads(source.read_text())

    def test_defaults(self):
        self.assertEqual(set(self.defaults), {"general", "Korean_prose", "Python", "TypeScript", "tool_eval"})
        for role in self.defaults.values():
            for value in ({}, {"max_tokens": None}, {"max_output_tokens": None}):
                self.assertEqual(limits.normalize_limit(value, role["max_tokens"], 262144), 131072)
                self.assertEqual(value, {"max_tokens": 131072})

    def test_explicit_limits(self):
        for responses in (False, True):
            for key in limits.CAP_FIELDS:
                for n in (1, 17, 512, 8192, 32768, 196608):
                    request = {key: n, "stream": True}
                    self.assertEqual(limits.normalize_limit(request, 131072, 262144, responses=responses), n)
                    self.assertEqual(request, {("max_output_tokens" if responses else "max_tokens"): n, "stream": True})

    def test_smallest_budget_wins(self):
        for n, m in [(131072, 24), (24, 131072)]:
            body = dict(max_tokens=n, max_completion_tokens=m)
            limits.normalize_limit(body, 131072, 262144)
            self.assertEqual(body, {"max_tokens": 24})
            retry = t_transport.limited(body, 5000)
            self.assertEqual(retry["max_tokens"], 24)
            self.assertLess(retry["thinking_token_budget"], 24)
            self.assertNotIn("thinking_token_budget", t_transport.limited({"max_tokens": 1}, 5000))

    def test_invalid_limits(self):
        for n in (0, False, True, -1, 262145, 1.7, "128"):
            with self.assertRaises(ValueError):
                limits.normalize_limit({"max_tokens": 32, "max_completion_tokens": n}, 131072, 262144)

    def test_timeouts_and_context(self):
        self.assertEqual((limits.GENERAL_SECONDS, limits.TOOL_SECONDS), (5400, 5400))
        self.assertEqual(self.defaults["Python"]["thinking_token_budget"], 2048)
        self.assertEqual(self.defaults["TypeScript"]["thinking_token_budget"], 1280)
