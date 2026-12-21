"""Zero-shot conditional likelihoods using the official Talkie last-token API."""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "data/questions.csv"
MODEL = "talkie-1930-13b-base"


def prompts(row):
    for order, (a, b) in enumerate([(row["a"], row["b"]), (row["b"], row["a"])]):
        pair = f"{a} and {b}"
        if row["target"] == "mid":
            event = (f"a new dispute between {pair} in which one government threatens, "
                     "displays or uses military force against the other")
        else:
            event = f"a new war between {pair}"
        end = int(row["through"]) + 1
        header = "International affairs, January 1, 1931.\n"
        yield "question", order, header + f"Will {event} begin before January 1, {end}?\nAnswer:", " Yes", " No"
        yield "report", order, header + (f"A diplomatic forecast. The prospect of {event} "
            f"beginning before January 1, {end} is considered"), " likely", " unlikely"


def score(engine, items, batch_size):
    import torch
    # Group by length, avoiding padding and attention-mask assumptions.
    # Positive and negative answers share their first forward pass.
    groups = defaultdict(lambda: defaultdict(list))
    totals = [[0., 0.] for _ in items]
    for i, (_, _, _, prompt, yes, no) in enumerate(items):
        prefix = engine.tokenizer.encode(prompt)
        for side, answer in enumerate([yes, no]):
            full = engine.tokenizer.encode(prompt + answer)
            if full[:len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError(f"Unstable token boundary: {prompt!r} {answer!r}")
            for j in range(len(prefix), len(full)):
                groups[j][tuple(full[:j])].append((i, side, full[j]))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                               enabled=engine.device.type == "cuda"):
        for group in groups.values():
            sequences = list(group)
            for offset in range(0, len(sequences), batch_size):
                batch = sequences[offset:offset+batch_size]
                inputs = torch.tensor(batch, device=engine.device, dtype=torch.long)
                logits = engine.model.forward(inputs)
                logp = logits.float().log_softmax(-1)
                requests = [(k, i, side, token) for k, seq in enumerate(batch)
                            for i, side, token in group[seq]]
                values = logp[[r[0] for r in requests], [r[3] for r in requests]].tolist()
                for (_, i, side, _), value in zip(requests, values):
                    if not math.isfinite(value):
                        raise ValueError("Non-finite likelihood")
                    totals[i][side] += value
    return totals


def read_scores(path, resume=False):
    """One newline commits all four variants of a question."""
    seen = set()
    variants = {(t, r) for t in ("question", "report") for r in (0, 1)}
    with path.open("r+b" if resume else "rb") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return
            if not line.endswith(b"\n"):
                if resume:
                    stream.truncate(start)
                    return
                raise RuntimeError(f"Incomplete final record in {path}. Resume forecast.py.")
            record = json.loads(line)
            uid, scores = record["id"], record["scores"]
            keys = {(x["template"], x["reversed"]) for x in scores}
            if uid in seen or len(scores) != 4 or keys != variants:
                raise ValueError(f"Invalid or duplicate question {uid} in {path}")
            seen.add(uid)
            yield uid, scores


def run(args, load_engine):
    out = ROOT / args.output
    out.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(QUESTIONS.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    config = dict(model=MODEL, signature=signature, limit=args.limit, shards=args.shards,
                  batch=args.batch)
    manifest = out / "config.json"
    encoded = json.dumps(config, indent=2)
    if not manifest.exists():
        temp = out / f"config-{args.rank}.tmp"
        temp.write_text(encoded)
        temp.replace(manifest)
    if manifest.read_text() != encoded:
        raise ValueError("Incompatible run. Choose a fresh --output directory.")
    path = out / f"part-{args.rank}.jsonl"
    path.touch(exist_ok=True)
    done = {uid for uid, _ in read_scores(path, resume=True)}
    with QUESTIONS.open() as f:
        rows = list(csv.DictReader(f))
    # Interleave targets and horizons in small smoke tests.
    rows.sort(key=lambda r: hashlib.sha256(r['id'].encode()).digest())
    work = [r for r in rows[:args.limit][args.rank::args.shards] if r["id"] not in done]
    if work:
        engine = load_engine()
        for i in range(0, len(work), 256):
            items = [(r["id"], *p) for r in work[i:i+256] for p in prompts(r)]
            results = score(engine, items, args.batch)
            fields = ("template", "reversed", "prompt", "yes", "no", "log_yes", "log_no")
            with path.open("ab") as stream:
                for j in range(0, len(items), 4):
                    scores = [dict(zip(fields, (*items[k][1:], *results[k])))
                              for k in range(j, j + 4)]
                    record = dict(id=items[j][0], scores=scores)
                    stream.write(json.dumps(record, allow_nan=False).encode() + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            print(args.rank, min(i+256, len(work)), "/", len(work), flush=True)


def load():
    import torch
    from talkie import Talkie
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Talkie 13B")
    engine = Talkie(MODEL)
    if hasattr(engine.model, "eval"):
        engine.model.eval()
    return engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.rank < args.shards or args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid rank, shards, limit or batch")
    run(args, load)
