#!/usr/bin/env python3
"""Fetch, serve and benchmark Muse Glimmer on one local GPU. Python 3.10+."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
MODELS = Path(os.getenv("MODEL_DIR", HERE / "models")).expanduser().resolve()
SERVER = Path(os.getenv("LLAMA_SERVER", HERE / "llama.cpp/build/bin/llama-server")).expanduser().resolve()
with (HERE / "data/weights.csv").open(encoding="utf-8", newline="") as f:
    WEIGHTS = {r["key"]: r for r in csv.DictReader(f)}
LENGTHS = (15959, 31949, 63890, 79880)
SEED = 20261210
CUE = ("Use the input limits to determine the required time and space complexity. "
       "Choose an algorithm and data structures that meet those limits. "
       "Look for a small input that would break your proposed solution. "
       "If you find one, revise the approach before coding.")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def files(args):
    yield WEIGHTS["ud_" + args.quant]
    if not args.plain:
        yield WEIGHTS["draft"]


def verify(path, meta):
    check(path.stat().st_size == int(meta["size"]), f"Size mismatch for {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    check(h.hexdigest() == meta["sha256"], f"SHA-256 mismatch for {path}")


def fetch(args):
    MODELS.mkdir(parents=True, exist_ok=True)
    for m in files(args):
        p = MODELS / m["file"]
        if not p.exists():
            part = p.with_suffix(".gguf.part")
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['rev']}/{m['file']}"
            if not part.exists() or part.stat().st_size < int(m["size"]):
                subprocess.run(["curl", "--fail", "--location", "--retry", "3", "-C", "-",
                                "--output", str(part), url], check=True)
            verify(part, m)
            part.rename(p)
        else:
            verify(p, m)
        print("Verified", p.name, flush=True)


def command(args):
    main = MODELS / WEIGHTS["ud_" + args.quant]["file"]
    cmd = [str(SERVER), "-m", str(main), "-a", "muse15", "--host", "127.0.0.1",
           "--port", str(args.port), "--fit", "off", "-ngl", "53", "-fa", "on",
           "-np", "1", "-c", str(args.ctx), "-b", str(args.batch), "-ub", str(args.ub),
           "-t", "8", "-tb", "8", "-ctk", "q4_1", "-ctv", "q4_1",
           "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
           "--cache-prompt", "--cache-ram", "0", "--reasoning-effort", "medium",
           "--reasoning-budget", "-1", "--jinja", "-lv", "4", "--no-ui", "--metrics", "--no-context-shift"]
    if not args.plain:
        cmd += ["--model-draft", str(MODELS / WEIGHTS["draft"]["file"]),
                "--spec-type", "draft-dflash", "--spec-draft-n-max", "15",
                "--spec-draft-p-min", "0.35", "-ngld", "99", "-ctkd", "f16", "-ctvd", "f16"]
    return cmd


# Direct loopback HTTP only. No proxy for locally generated test records.
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(port, route, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data,
                                 {"Content-Type": "application/json"})
    with CLIENT.open(req, timeout=timeout) as r:
        return json.load(r)


def inputs(port, lengths):
    # Splice deterministic synthetic records between the template header and
    # the task. Slice token IDs, never bytes. All profiles see the same suffix.
    marker = "INSERT_SYNTHETIC_ROWS_HERE"
    task = ("Here is a synthetic timing log. The final record may be partial.\n" + marker +
            "\nWrite a complete Python program that reads this log from stdin and prints "
            "the p50 and p95 duration per stage, ignoring partial rows. Include tests.\n" + CUE)
    payload = dict(model="muse15", reasoning_effort="medium",
                   chat_template_kwargs={"current_date": "2026-12-20"},
                   messages=[{"role": "user", "content": task}])
    text = api(port, "apply-template", payload)["prompt"]
    check("Reasoning strength: 32." in text and "2026-12-20" in text,
          "Unexpected template. Check the model and server revision.")
    check(text.count(marker) == 1, "Template changed the marker")
    before, after = text.split(marker)

    def encode(text, special):
        return api(port, "tokenize", {"content": text, "add_special": False,
                                      "parse_special": special})["tokens"]

    prefix, suffix = encode(before, True), encode(after, True)
    records = "".join(f"id={i} stage={('read','parse','render')[i%3]} ms={(i*997+17)%10007}\n"
                      for i in range(max(lengths)//6 + 128))
    body = encode(records, False)
    result = {}
    for n in lengths:
        count = n - len(prefix) - len(suffix)
        check(0 < count <= len(body), f"Unsupported length {n}")
        result[n] = prefix + body[:count] + suffix
    return result


def timed(port, ids, n, plain):
    payload = dict(prompt=ids, temperature=0, seed=SEED, n_predict=n, stream=False,
                   cache_prompt=False, ignore_eos=True, reasoning_budget_tokens=-1)
    start = time.perf_counter()
    reply = api(port, "completion", payload)
    elapsed = time.perf_counter() - start
    t = reply["timings"]
    check(not reply.get("truncated") and t["cache_n"] == 0, "Truncated or reused input")
    check(t["prompt_n"] == len(ids) and t["predicted_n"] == n, "Unexpected token counts")
    check(bool(t.get("draft_n", 0)) != plain, "Unexpected drafting state")
    return dict(prompt_tokens=len(ids), output_tokens=n, cache_tokens=t["cache_n"],
                prompt_sha256=hashlib.sha256(json.dumps(ids, separators=(",",":")).encode()).hexdigest(),
                prefill_ms=t["prompt_ms"], decode_ms=t["predicted_ms"],
                prefill_tps=round(t["prompt_per_second"], 2),
                decode_tps=round(t["predicted_per_second"], 2),
                draft_guesses=t.get("draft_n",0), accepted=t.get("draft_n_accepted",0),
                request_s=round(elapsed, 4))


def bench(args, cmd):
    check(min(args.lengths) >= 512 and max(args.lengths)+257 <= args.ctx,
          "Use input lengths >=512 and allow 257 more context tokens")
    with socket.socket() as sock:
        # A closed server can leave sockets in TIME_WAIT. Still reject a live listener.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
        sock.listen(1)
    proc = subprocess.Popen(cmd, stdout=sys.stderr)
    try:
        for _ in range(600):
            check(proc.poll() is None, "Server exited at startup. Check its log and available VRAM.")
            try:
                if api(args.port, "health", timeout=3).get("status") == "ok":
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("Server startup timed out")
        check(proc.poll() is None, "Server process exited")
        prompts = inputs(args.port, args.lengths)
        timed(args.port, prompts[args.lengths[0]][:512], 32, args.plain)
        writer = None
        for n in args.lengths:
            row = dict(quant=args.quant, draft="off" if args.plain else "stock",
                       context=args.ctx, batch=args.batch, microbatch=args.ub, seed=SEED,
                       **timed(args.port, prompts[n], 256, args.plain))
            if not writer:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["fetch", "command", "serve", "bench"])
    ap.add_argument("quant", choices=["xs","xxs"])
    ap.add_argument("--plain", action="store_true", help="omit DFlash-2")
    ap.add_argument("--port", type=int, default=18195)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--batch", type=int, default=2048, help="logical prompt batch")
    ap.add_argument("--ub", type=int, default=128)
    ap.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    args = ap.parse_args()
    if args.action == "fetch":
        return fetch(args)
    check(1 <= args.port <= 65535 and args.ctx > 0 and args.batch >= args.ub > 0, "Invalid port, context or microbatch")
    cmd = command(args)
    if args.action == "command":
        print(shlex.join(cmd))
        return
    check(SERVER.is_file(), "Run ./build.sh or set LLAMA_SERVER")
    for item in files(args):
        p = MODELS / item["file"]
        check(p.is_file() and p.stat().st_size == int(item["size"]),
              f"Missing or wrong size: {p}. Run fetch first.")
    if args.action == "serve":
        os.execv(cmd[0], cmd)
    else:
        bench(args, cmd)


if __name__ == "__main__":
    main()
