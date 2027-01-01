"""Recompute the published Hermes tables locally. No model calls or credentials."""
import csv
import json
import math
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent / "results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_auto():
    a = json.loads((RESULTS / "hermes-auto.json").read_text(encoding="utf-8"))
    require(a["turns"] == 17 and a["turn"] == 16 and a["compactions"] == 1, "turn count")
    require(a["prepare_at_input"] < a["threshold_tokens"] == 200000 <= a["input_before"],
            "preparation or trigger")
    require(a["trigger"] == "turn_start_threshold" and not a["forced"]
            and a["adopted_prepared"] and not a["fallback"], "automatic summary")
    require(a["summary_model"] == "gpt-6-luna" and a["summary_effort"] == "none"
            and a["summary_reasoning_tokens"] == 0 and a["summary_requests"] == 1, "Luna")
    require(a["input_after"] < a["followup_input"] < a["input_before"]
            and a["input_before"] + a["request_max_tokens"] <= a["context_tokens"], "context")
    require(a["http_errors"] == 0 and a["checks_passed"] == a["checks_total"] == 3, "follow-up")
    reduction = 100 * (1 - a["input_after"] / a["input_before"])
    require(round(reduction, 2) == 75.32, "input reduction")
    print(f"Automatic compaction: {a['input_before']} -> {a['input_after']} (-{reduction:.2f}%)")


def measure():
    groups = {(mode, n): {} for n in (8, 16) for mode in "BD"}
    with (RESULTS / "hermes-200k.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.pop("mode"), int(row.pop("concurrency"))
            case = int(row.pop("case_no"))
            require(key in groups and case not in groups[key], "unexpected or duplicate case")
            r = {k: float(v) for k, v in row.items()}
            require(all(math.isfinite(v) and v >= 0 for v in r.values()), "invalid metric")
            require(all(r[k] in (0, 1) for k in ("ready", "compressed", "recall_7", "read_exact")),
                    "invalid outcome")
            require(r["review_cached"] <= r["review_input"] < 200000 <= r["pressure_est"],
                    "context counts")
            require(not r["compressed"] or r["post_input"] < r["pressure_est"], "input reduction")
            speed = r["main_out"] / (r["main_s"] + r["wait_s"])
            require(abs(r["tps"] - speed) <= 0.000501, "per-session speed")
            r["joint"] = int(r["compressed"] and r["recall_7"] and r["read_exact"])
            groups[key][case] = r

    for (mode, n), cases in groups.items():
        require(set(cases) == set(range(1, n + 1)), f"{mode} C{n} incomplete")
        rows = list(cases.values())
        def values(k):
            return [r[k] for r in rows]

        cache = 100 * sum(values("review_cached")) / sum(values("review_input"))
        print(f"{mode} C{n}  compressed={sum(values('compressed')):.0f}/{n}  "
              f"continuity={sum(values('joint'))}/{n}  "
              f"summary={median(values('summary_s')):.1f}s  wait={median(values('wait_s')):.2f}s  "
              f"median={median(values('tps')):.2f}  min={min(values('tps')):.2f} tok/s  "
              f"wall={max(values('end_offset_s')):.1f}s  review cache={cache:.2f}%")
    return groups


def main():
    check_auto()
    groups = measure()
    for n in (8, 16):
        b, d = groups["B", n], groups["D", n]
        require(all(b[i]["review_input"] == d[i]["review_input"] for i in b), "unpaired inputs")
        faster = sum(d[i]["tps"] > b[i]["tps"] for i in b)
        ratio = median(x["tps"] for x in d.values()) / median(x["tps"] for x in b.values())
        print(f"C{n}  faster with D={faster}/{n}  ratio of medians={ratio:.2f}x")
    luna = [r for n in (8, 16) for r in groups["D", n].values()]
    print("Luna replay totals:", {k: int(sum(r[k] for r in luna))
                                   for k in ("summary_calls", "summary_in", "summary_out")})


if __name__ == "__main__":
    main()
