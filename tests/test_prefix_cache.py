"""Offline regression tests for the local, opt-in smoke probe."""
import contextlib
import io
import unittest
from unittest.mock import patch

import verify_prefix_cache as probe


class TestPrefixCache(unittest.TestCase):
    @staticmethod
    def health():
        return dict(status="ok", model="dgx-local", max_model_len=262144,
                    max_num_seqs=16, default_output_tokens=131072,
                    request_timeout_seconds=5400, tool_timeout_seconds=5400)

    @staticmethod
    def response(cached):
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "PONG"}}],
            "usage": {"prompt_tokens": 12000, "completion_tokens": 3,
                      "prompt_tokens_details": {"cached_tokens": cached}},
        }

    def test_repeated_request(self):
        replies = [self.health(), self.response(0), self.response(11968)]
        with patch.object(probe, "request", side_effect=replies) as post, contextlib.redirect_stdout(io.StringIO()):
            probe.check()
        self.assertEqual(post.call_count, 3)
        self.assertEqual(post.call_args_list[1], post.call_args_list[2])
        body = post.call_args_list[1].args[1]
        self.assertEqual(body["model"], "dgx-local")
        self.assertEqual(body["max_tokens"], 48)

    def test_no_reuse(self):
        with patch.object(probe, "request", side_effect=[self.health(), self.response(0), self.response(0)]):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "No reuse"):
                probe.check()

    def test_bad_timeout(self):
        with patch.object(probe, "request", return_value=dict(self.health(), tool_timeout_seconds=60)):
            with self.assertRaisesRegex(ValueError, "tool_timeout_seconds"):
                probe.check()
