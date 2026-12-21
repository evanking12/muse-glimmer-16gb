#!/usr/bin/env python3
"""Check the published tables. Standard library only. Does not run inference."""
import csv
import hashlib
import itertools
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(stem):
    with (ROOT / "data" / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def historical():
    rows = read("paired")
    summary = [r for r in read("summary") if r["panel"] == "adaptive58"]
    check(len(rows) == len({(r["part"], r["task"], r["seed"]) for r in rows}) == 58, "paired IDs")
    check(len({r["task"] for r in rows}) == 40, "distinct tasks")
    check(Counter((r["xs_reviewed"], r["xxs_reviewed"]) for r in rows) ==
          {("1", "1"): 39, ("1", "0"): 7, ("0", "1"): 6, ("0", "0"): 6}, "paired grades")
    for label in ("xs", "xxs"):
        arm = label + "-shared"
        s = next(r for r in summary if r["arm"] == arm)

        def values(k):
            return [float(r[label + "_" + k]) for r in rows]

        grades = defaultdict(list)
        for row in rows:
            grades[row["task"]].append(int(row[label + "_reviewed"]))
        seconds = sorted(values("wall_s"))
        calculated = dict(strict=sum(values("passed")), reviewed=sum(values("reviewed")),
                          equal_task_reviewed_pct=100*statistics.mean(map(statistics.mean, grades.values())),
                          decode_tokens_s=1000*sum(values("tokens"))/sum(values("decode_ms")),
                          output_tokens=sum(values("tokens")), reasoning_tokens=sum(values("reasoning")),
                          median_s=statistics.median(seconds), p95_s=seconds[math.ceil(.95*len(rows))-1],
                          draft_accepted_pct=100*sum(values("accepted"))/sum(values("drafted")),
                          request_s=sum(seconds), reviewed_solves_per_active_h=3600*sum(values("reviewed"))/sum(seconds))
        for key, val in calculated.items():
            check(round(val, 2) == float(s[key]), (arm, key))
        sessions = [r for r in read("sessions") if r["arm"] == arm]
        free = statistics.median(float(r["free_min_mib"]) for r in sessions)
        print(f"{arm}: {int(calculated['reviewed'])}/58 reviewed passes, {free:g} MiB median session minimum free")


def long_prompts():
    rows = read("long-prompts")
    hashes = defaultdict(set)
    indexes = set()
    for r in rows:
        length, output = int(r["prompt_tokens"]), int(r["output_tokens"])
        hashes[length].add(r["prompt_sha256"])
        index = (r["quant"], r["draft"], length)
        check(index not in indexes, "duplicate row")
        indexes.add(index)
        check(int(r["cache_tokens"]) == 0 and output == 256, "token count")
        check(r["context"] == "131072" and r["microbatch"] == "128" and r["batch"] == "2048", "shape")
        check(r["seed"] == "20261210", "seed")
        check(int(r["draft_guesses"]) >= int(r["accepted"]) >= 0, "acceptance")
        check((int(r["draft_guesses"]) > 0) == (r["draft"] == "stock"), "draft state")
        for k, n in (("prefill", length), ("decode", output-1)):
            recomputed = 1000*n/float(r[k + "_ms"])
            check(abs(recomputed - float(r[k + "_tps"])) < .011, (index,k))
    check(indexes == set(itertools.product(["xs","xxs"], ["off","stock"], [15959,31949,63890,79880])),
          "incomplete profile grid")
    check(all(len(v) == 1 for v in hashes.values()), "mismatched prompts")
    more = read("xs-batch512")
    check(len(more) == 1 and more[0]["batch"] == "512" and more[0]["quant"] == "xs", "batch 512")
    probe = more[0]
    check(probe["draft"] == "stock" and probe["microbatch"] == "128" and probe["context"] == "131072",
          "batch 512 settings")
    check(probe["prompt_sha256"] in hashes[31949] and probe["cache_tokens"] == "0"
          and probe["output_tokens"] == "256", "batch 512 probe")
    print(f"Verified {len(rows)} long-prompt measurements with matching inputs and cold prompt caches.")


if __name__ == "__main__":
    for line in (ROOT / "data" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(Path(name).name == name, "invalid file reference")
        check(hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() == digest, name)
    historical()
    long_prompts()
