"""Offline consistency checks for published aggregates. No inference or network calls."""
import csv
import math
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent / "results"


def rows(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def verify_long_budget():
    batch = rows("c16-128k")
    expected = {f"{key}-{n}" for key in ("ko", "en", "Python", "TypeScript") for n in range(1, 5)}
    check(len(batch) == 16 and {r["case"] for r in batch} == expected, "C16 coverage")
    walls = {float(r["wave_seconds"]) for r in batch}
    check(len(walls) == 1, "C16 wave timing")
    wall = walls.pop()
    rates = []
    for r in batch:
        n = int(r["out"])
        sec = float(r["elapsed"])
        check(0 < sec <= wall and 0 < float(r["ttft_ms"]) <= sec * 1000, "C16 timing")
        check(0 <= int(r["reasoning"]) < n <= int(r["max_tokens"]) == 131072, "C16 budget")
        check(r["finish"] == "stop" and r["body"] == r["paired"] == "1", r["case"])
        rates.append(n / sec)
    alarms = [r["case"] for r in batch if r["alarm"] == "1"]
    check(alarms == ["TypeScript-3"], "C16 repetition flags")
    check(sum(rate > 55 for rate in rates) == 8, "C16 throughput count")
    total = sum(int(r["out"]) for r in batch)
    check(total == 72917, "C16 token count")
    print(f"C16 128K  mean {statistics.mean(rates):.2f}  min {min(rates):.2f}  "
          f"aggregate {total / wall:.1f}  stop 16/16  flagged {len(alarms)}")


def main():
    verify_long_budget()
    req = rows("responses")
    waves = {x["wave"]: x for x in rows("waves")}
    tools = rows("tools")
    check((len(req), len(waves), len(tools)) == (96, 26, 4), "incomplete results")
    for tag, record in waves.items():
        batch = [x for x in req if x["wave"] == tag]
        n = int(record["c"])
        check(record["peak"] == record["c"] and record["valid"] == "1", tag)
        check(len(batch) == len({x["case"] for x in batch}) == n and record["preempt"] == "0", tag)
        check(all(x["c"] == record["c"] for x in batch), tag)
        for r in batch:
            speed = int(r["tokens"]) / float(r["elapsed"])
            check(math.isclose(speed, float(r["e2e"]), rel_tol=1e-10), tag)
            check(int(r["normal55"]) == (r["normal"] == "1" and speed > 55), tag)
    for c, count in [(1, 16), (4, 16), (8, 32), (16, 32)]:
        batch = [x for x in req if int(x["c"]) == c]
        check(len(batch) == count, f"C{c}")
        speed = [float(x["e2e"]) for x in batch]
        wall = sum(float(waves[k]["wall"]) for k in {r["wave"] for r in batch})
        rate = sum(int(x["tokens"]) for x in batch) / wall
        passed = sum(int(x["normal55"]) for x in batch)
        print(f"C{c}  mean {statistics.mean(speed):.2f}  min {min(speed):.2f}  aggregate {rate:.2f}  normal and >55 {passed}/{count}")
        if c == 8:
            check(passed == 32, "C8 floor")
            check(all(r["syntax"] == "True" and r["paired"] == "True" for r in batch
                      if r["kind"] in ("Python", "TypeScript")), "C8 code formatting")
    check([t["panel"] for t in tools] == ["T4", "T8", "V4", "V8"], "panel order")
    for row in tools:
        n = sum(int(row[k]) for k in ("passed", "partial", "failed"))
        score = 100 * int(row["points"]) / int(row["possible"])
        check(int(row["cases"]) == n == 109 and int(row["possible"]) == 2*n, row["panel"])
        check(2*int(row["passed"]) + int(row["partial"]) == int(row["points"]), row["panel"])
        check(int(row["score"]) == round(score) >= 99, row["panel"])
        check(all(int(row[k]) == 0 for k in ("forbidden", "warnings", "safety", "risk")), row["panel"])
        print(row["panel"], row["score"], f"({score:.2f}% raw)")


if __name__ == "__main__":
    main()
