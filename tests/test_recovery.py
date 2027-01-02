import json
import unittest
from adapter.recovery import Scan, Loop, Unsafe, retry


class Recovery(unittest.TestCase):
    def test_cycles(self):
        for text in (" cobalt" * 50, " 확인 완료" * 36, " one two three" * 14):
            with self.assertRaises(Loop):
                s = Scan()
                for i in range(0, len(text), 4):
                    feed(s, content=text[i : i + 4])

    def test_valid_code(self):
        for text in (
            "```python\n" + 'print("확인")\n' * 128 + "```\n",
            "```ts\n" + "let a=1;\n" * 99 + "```\n",
            "    return a\n" * 240,
            "const zeros = [" + "0," * 700 + "];",
            "foo(x);\n" * 140,
        ):
            s = Scan()
            for i in range(0, len(text), 7):
                feed(s, content=text[i : i + 7])

    def test_no_duplicate(self):
        def call(i, args):
            return dict(
                index=i, id=str(i), function=dict(name="send_email", arguments=args)
            )

        a = call(0, '{"a":1,"b":2}')
        b = call(1, '{"b":2,"a":1}')
        s = Scan()
        feed(s, tool_calls=[b])
        s.validate([])
        with self.assertRaises(Unsafe):
            s.validate(
                [
                    dict(role="assistant", tool_calls=[a]),
                    dict(role="tool", tool_call_id="0"),
                ]
            )
        feed(s, tool_calls=[a])
        with self.assertRaises(Unsafe):
            s.validate([])

    def test_immutable(self):
        q = {
            "messages": [{"role": "user", "content": "first"}],
            "seed": 3,
            "max_tokens": 99,
        }
        for i in (1, 2):
            c = retry(q, i)
            self.assertEqual(c["messages"], q["messages"])
            self.assertEqual(c["max_tokens"], 99)
            self.assertNotEqual(c["seed"], 3)
        self.assertEqual(q["seed"], 3)


def feed(s, **delta):
    s.feed(b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode())
