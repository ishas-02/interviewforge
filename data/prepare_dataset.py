import argparse
import hashlib
import json
import random
from pathlib import Path


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/raw_dataset.jsonl")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    rows, seen, dropped_dupe, dropped_len = [], set(), 0, 0
    for line in Path(args.inp).read_text().splitlines():
        r = json.loads(line)
        text = r["user"] + r["assistant"]
        if not (args.min_chars <= len(r["assistant"]) <= args.max_chars):
            dropped_len += 1
            continue
        h = hashlib.md5(normalize(text).encode()).hexdigest()
        if h in seen:
            dropped_dupe += 1
            continue
        seen.add(h)
        rows.append({
            "task": r["task"],
            "messages": [
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["user"]},
                {"role": "assistant", "content": r["assistant"]},
            ],
        })

    random.shuffle(rows)
    n = len(rows)
    n_test = int(n * args.test_frac)
    n_val = int(n * args.val_frac)
    splits = {
        "test": rows[:n_test],
        "val": rows[n_test:n_test + n_val],
        "train": rows[n_test + n_val:],
    }

    out = Path(args.out_dir)
    for name, split in splits.items():
        with (out / f"{name}.jsonl").open("w") as f:
            for r in split:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(split)} examples")

    print(f"dropped {dropped_dupe} near-duplicates, {dropped_len} bad-length rows")


if __name__ == "__main__":
    main()
