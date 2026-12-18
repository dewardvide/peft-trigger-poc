#!/usr/bin/env python3
"""Convert, validate, deduplicate and split a fine-tuning dataset.

Accepts JSONL or JSON (list) in any of:
  - ChatML/messages: {"messages": [{"role": "user", "content": ...}, ...]}
  - ShareGPT:        {"conversations": [{"from": "human", "value": ...}, ...]}
  - Alpaca:          {"instruction": ..., "input": ..., "output": ...}
  - Simple pairs:    {"prompt"/"question": ..., "response"/"answer"/"completion": ...}

Writes train.jsonl / eval.jsonl / test.jsonl in messages format plus report.json.

Usage:
  python prepare_dataset.py raw.jsonl --out data/ \
      [--model unsloth/Qwen3-8B-unsloth-bnb-4bit --max-seq-length 2048] \
      [--system-prompt "..."] [--eval-frac 0.1 --test-frac 0.1] [--seed 3407]

--model is optional: without it, token stats are skipped (no GPU or Unsloth needed;
only `transformers` is used for the tokenizer).
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROLE_MAP = {
    "human": "user", "user": "user",
    "gpt": "assistant", "assistant": "assistant", "model": "assistant", "bot": "assistant",
    "system": "system",
}


def load_rows(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("data", [])
    rows, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        print(f"[warn] skipped {bad} lines that were not valid JSON", file=sys.stderr)
    return rows


def to_messages(row):
    """Return a list of {role, content} or None if the row can't be converted."""
    if "messages" in row:
        msgs = row["messages"]
    elif "conversations" in row:
        msgs = [{"role": ROLE_MAP.get(m.get("from", ""), m.get("from")), "content": m.get("value")}
                for m in row["conversations"]]
    elif "instruction" in row and "output" in row:
        user = row["instruction"]
        if row.get("input"):
            user = f"{user}\n\n{row['input']}"
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}]
    else:
        p = next((row[k] for k in ("prompt", "question", "input") if k in row), None)
        r = next((row[k] for k in ("response", "answer", "completion", "output") if k in row), None)
        if p is None or r is None:
            return None
        msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        if row.get("system"):
            msgs.insert(0, {"role": "system", "content": row["system"]})

    clean = []
    for m in msgs:
        role = ROLE_MAP.get(str(m.get("role", "")).lower())
        content = m.get("content")
        if role is None or not isinstance(content, str) or not content.strip():
            return None
        clean.append({"role": role, "content": content.strip()})
    return clean


def validate(msgs):
    """Return an error string, or None if valid."""
    if not msgs:
        return "empty"
    body = msgs[1:] if msgs[0]["role"] == "system" else msgs
    if any(m["role"] == "system" for m in body):
        return "system message not first"
    if not body or body[0]["role"] != "user":
        return "first non-system turn is not user"
    if body[-1]["role"] != "assistant":
        return "last turn is not assistant"
    for a, b in zip(body, body[1:]):
        if a["role"] == b["role"]:
            return "roles do not alternate"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", help="HF model id for token-length stats")
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--system-prompt", help="inject into rows that have no system message")
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    raw = load_rows(args.input)
    errors, seen, rows, dupes = {}, set(), [], 0
    for row in raw:
        msgs = to_messages(row) if isinstance(row, dict) else None
        if msgs is None:
            errors["unconvertible"] = errors.get("unconvertible", 0) + 1
            continue
        if args.system_prompt and msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": args.system_prompt})
        err = validate(msgs)
        if err:
            errors[err] = errors.get(err, 0) + 1
            continue
        key = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        rows.append({"messages": msgs})

    # Near-duplicate prompts (same user text, different answers) are worth flagging:
    # they either teach inconsistency or leak between splits.
    prompt_counts = {}
    for r in rows:
        u = next(m["content"] for m in r["messages"] if m["role"] == "user").lower()
        prompt_counts[u] = prompt_counts.get(u, 0) + 1
    conflicting = sum(1 for c in prompt_counts.values() if c > 1)

    report = {
        "input_rows": len(raw), "kept_rows": len(rows), "exact_duplicates_removed": dupes,
        "dropped": errors, "prompts_with_multiple_answers": conflicting,
    }

    if args.model and rows:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        lengths = []
        for r in rows:
            # Render to text, then tokenise: apply_chat_template(tokenize=True) returns a
            # list in some transformers versions and a BatchEncoding in others.
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            lengths.append(len(tok(text, add_special_tokens=False)["input_ids"]))
        lengths.sort()
        over = sum(1 for n in lengths if n > args.max_seq_length)
        report["tokens"] = {
            "min": lengths[0], "median": int(statistics.median(lengths)),
            "p95": lengths[int(0.95 * (len(lengths) - 1))], "p99": lengths[int(0.99 * (len(lengths) - 1))],
            "max": lengths[-1], "total": sum(lengths),
            "over_max_seq_length": over, "max_seq_length": args.max_seq_length,
        }

    # Split by unique user prompt so the same question can't land in train and test.
    random.seed(args.seed)
    groups = {}
    for r in rows:
        u = next(m["content"] for m in r["messages"] if m["role"] == "user").lower()
        groups.setdefault(u, []).append(r)
    keys = list(groups)
    random.shuffle(keys)
    n = len(keys)
    n_test = int(n * args.test_frac)
    n_eval = int(n * args.eval_frac)
    splits = {
        "test": keys[:n_test], "eval": keys[n_test:n_test + n_eval], "train": keys[n_test + n_eval:],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, ks in splits.items():
        items = [r for k in ks for r in groups[k]]
        random.shuffle(items)
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[f"{name}_rows"] = len(items)

    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    warnings = []
    if len(rows) < 100:
        warnings.append(f"only {len(rows)} rows — below the ~100 minimum; expect weak results")
    if report.get("tokens", {}).get("over_max_seq_length"):
        warnings.append("some rows exceed max_seq_length and will be truncated (answers cut off); "
                        "raise max_seq_length or shorten/split those rows")
    if conflicting:
        warnings.append(f"{conflicting} prompts have multiple different answers — check they're intentional")
    if dupes > 0.1 * max(1, len(raw)):
        warnings.append("over 10% exact duplicates — check how the data was generated")
    for w in warnings:
        print(f"[warn] {w}", file=sys.stderr)


if __name__ == "__main__":
    main()
