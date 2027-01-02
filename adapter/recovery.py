"""Bounded exact prose loops. Never parse a function argument as prose."""

import json
import re


class Loop(Exception):
    pass


class Unsafe(Exception):
    pass


# Exact argv-like strings only. Never evaluate a shell expression here.
READ_COMMANDS = frozenset({
    "pwd", "whoami", "date", "uptime", "ls", "ls -l", "ls -la", "ls -a",
    "df -h", "free -h", "nvidia-smi", "git status", "git status -s",
    "git status --short", "git status --porcelain", "git status --porcelain=v1",
    "git branch --show-current", "git rev-parse HEAD",
})


def terminal_query(args):
    obj = json.loads(args)
    return (
        isinstance(obj, dict)
        and set(obj) <= {"command", "workdir", "timeout", "background"}
        and obj.get("background", False) is False
        and isinstance(obj.get("command"), str)
        and obj["command"] in READ_COMMANDS
        and ("timeout" not in obj or type(obj["timeout"]) in (int, float))
        and ("workdir" not in obj or isinstance(obj["workdir"], str)
             and re.fullmatch(r"[A-Za-z0-9_./-]+", obj["workdir"]) is not None)
    )


def reason_code(exc):
    return {
        "invalid tool arguments": "invalid_arguments",
        "duplicate tool call": "duplicate_action",
        "duplicate call id": "duplicate_id",
        "missing tool identity": "missing_identity",
        "incomplete stream": "incomplete_stream",
        "truncated response": "incomplete_stream",
        "oversized completion": "oversized",
        "generation budget exhausted": "budget_exhausted",
        "repetition exhausted": "repetition",
    }.get(str(exc), "unverified")


RETRYABLE = {"invalid_arguments", "missing_identity", "incomplete_stream"}


def retry(original, index):
    if index not in (1, 2):
        raise ValueError(index)
    q = dict(original)
    q["seed"] = (int(q.get("seed") or 0) + index * 7919) % 2147483647
    if not q.get("temperature"):
        q["temperature"] = 0.25 if index == 1 else 0.45
    if index == 2 and not q.get("response_format"):
        q["repetition_penalty"] = max(float(q.get("repetition_penalty") or 1), 1.08)
    return q


class Prose:
    def __init__(self):
        self.tail = ""
        self.fence = None
        self.partial = ""
        self.line = ""
        self.words = []

    def feed(self, text):
        for segment in text.splitlines(True):
            self.line = (self.line + segment)[-4096:]
            line = self.line.lstrip()
            newline = segment.endswith(("\n", "\r"))
            mark = line[:3] if line.startswith(("```", "~~~")) else None
            if self.fence or mark or self.line.startswith(("    ", "\t")):
                self.words.clear()
                self.partial = ""
                if newline and mark:
                    if not self.fence:
                        self.fence = mark
                    elif mark == self.fence:
                        self.fence = None
            else:
                parts = re.findall(
                    r"\w+|[^\w\s]|\s+", self.partial + segment, flags=re.UNICODE
                )
                self.partial = ""
                if parts and parts[-1][-1].isalnum():
                    self.partial = parts.pop()[-100:]
                for part in parts:
                    if part.isspace():
                        continue
                    if not part.isalpha():
                        if part not in ".,!?。！？":
                            self.words.clear()
                        continue
                    words = self.words
                    words.append(part.lower())
                    del words[:-128]
                    if (
                        len(words) >= 24
                        and len(set(words[-24:])) == 1
                        and len(words[-1]) > 1
                    ):
                        raise Loop("word")
                    for n in range(2, min(13, len(words) // 8 + 1)):
                        span = max(8, (36 + n - 1) // n)
                        if (
                            len(words) >= n * span
                            and len(set(words[-n:])) > 1
                            and words[-n:] * span == words[-n * span :]
                        ):
                            raise Loop("phrase")
            if newline:
                self.line = ""


class Scan:
    def __init__(self):
        self.parts = [Prose(), Prose()]
        self.calls = {}
        self.done = False
        self.size = 0
        self.finish = None

    def feed(self, raw):
        self.size += len(raw)
        if self.size > 96 * 1024 * 1024:
            raise Unsafe("oversized completion")
        line = raw.strip()
        if line.startswith(b"data:"):
            line = line[5:].strip()
        if line == b"[DONE]":
            self.done = True
            return
        if not line.startswith(b"{"):
            return
        data = json.loads(line)
        for choice in data.get("choices") or []:
            msg = choice.get("delta") or choice.get("message") or {}
            for i, c in enumerate(msg.get("tool_calls") or []):
                idx = c.get("index", i)
                rec = self.calls.setdefault(idx, ["", "", ""])
                fn = c.get("function") or {}
                rec[0] += c.get("id") or ""
                rec[1] += fn.get("name") or ""
                rec[2] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]
            if not self.calls:
                for det, s in zip(
                    self.parts,
                    (
                        msg.get("reasoning_content") or msg.get("reasoning"),
                        msg.get("content"),
                    ),
                ):
                    if isinstance(s, str):
                        det.feed(s)
                if self.finish in ("repetition", "repetition_detected"):
                    raise Loop("engine")

    def validate(self, history):
        if not self.calls:
            return

        def sig(name, args):
            try:
                obj = json.loads(args)
                if not isinstance(obj, dict):
                    raise ValueError()
                if name == "terminal" and isinstance(obj.get("command"), str):
                    obj = {"command": obj["command"].strip(), "workdir": obj.get("workdir")}
                return name, json.dumps(obj, sort_keys=True)
            except (ValueError, TypeError):
                raise Unsafe("invalid tool arguments")

        ids = set()
        previous = set()
        for m in reversed(history):
            if m.get("role") == "user":
                break
            for c in m.get("tool_calls") or []:
                ids.add(c.get("id"))
                f = c.get("function") or {}
                previous.add(sig(f.get("name"), f.get("arguments")))
        seen = set()
        for uid, name, args in self.calls.values():
            k = sig(name, args)
            read = re.match(
                r"^(get|list|read|search|fetch|check|lookup|describe)(_|$)", name, re.I
            )
            if not uid or not name:
                raise Unsafe("missing tool identity")
            if uid in ids:
                raise Unsafe("duplicate call id")
            if name == "terminal":
                read = terminal_query(args)
            if k in seen or (k in previous and not read):
                raise Unsafe("duplicate tool call")
            ids.add(uid)
            seen.add(k)


def inspect_body(body, history):
    scan = Scan()
    if body.lstrip().startswith(b"{"):
        scan.feed(body)
    else:
        for line in body.splitlines():
            scan.feed(line)
        if not scan.done:
            raise Unsafe("incomplete stream")
    scan.validate(history)
    return scan
