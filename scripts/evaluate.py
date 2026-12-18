#!/usr/bin/env python3
"""Evaluate a fine-tuned adapter (and optionally the base model) on a held-out test set.

Usage:
  python evaluate.py --config config.yaml --test data/test.jsonl \
      --adapter outputs/<run>/adapter [--compare-base] \
      [--scorer exact|contains|json] [--scorer-module my_scorer.py] \
      [--max-new-tokens 512] [--limit 200] [--batch-size 8] \
      [--chat-template-kwargs '{"enable_thinking": false}']

Custom scorer module must define:
  def score(prediction: str, reference: str, example: dict) -> float   # 0.0..1.0

Writes <adapter>/../eval/eval_results.jsonl (side-by-side predictions) and summary.json.
"""
import unsloth  # noqa: F401  (import first so patches apply)
from unsloth import FastLanguageModel

import argparse
import importlib.util
import json
import re
from pathlib import Path

import torch
import yaml


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def score_exact(pred, ref, ex):
    return float(norm(pred) == norm(ref))


def score_contains(pred, ref, ex):
    return float(norm(ref) in norm(pred))


def _extract_json(s):
    s = s.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if fence:
        s = fence.group(1)
    return json.loads(s)


def score_json(pred, ref, ex):
    """0 if invalid JSON; else fraction of reference keys whose values match."""
    try:
        p = _extract_json(pred)
    except Exception:
        return 0.0
    try:
        r = _extract_json(ref)
    except Exception:
        return 1.0  # reference isn't JSON: validity is all we can check
    if isinstance(r, dict) and isinstance(p, dict):
        if not r:
            return 1.0
        return sum(1 for k, v in r.items() if p.get(k) == v) / len(r)
    return float(p == r)


SCORERS = {"exact": score_exact, "contains": score_contains, "json": score_json}


def load_scorer(args):
    if args.scorer_module:
        spec = importlib.util.spec_from_file_location("custom_scorer", args.scorer_module)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.score
    return SCORERS[args.scorer]


def generate(model, tokenizer, prompts, max_new_tokens, batch_size):
    tokenizer.padding_side = "left"  # required for batched generation with decoder-only models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tokenizer.decode(row, skip_special_tokens=True).strip())
        print(f"  generated {min(i + batch_size, len(prompts))}/{len(prompts)}")
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--compare-base", action="store_true")
    ap.add_argument("--scorer", default="exact", choices=list(SCORERS))
    ap.add_argument("--scorer-module")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chat-template-kwargs", default="{}",
                    help='extra kwargs for apply_chat_template, e.g. \'{"enable_thinking": false}\'')
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    scorer = load_scorer(args)
    tmpl_kwargs = json.loads(args.chat_template_kwargs)

    examples = [json.loads(x) for x in args.test.read_text().splitlines() if x.strip()]
    if args.limit:
        examples = examples[:args.limit]

    # Loading the adapter dir pulls in the base model automatically.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter),
        max_seq_length=cfg["model"]["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg["model"].get("load_in_4bit", True),
    )
    FastLanguageModel.for_inference(model)

    prompts, refs = [], []
    for ex in examples:
        msgs = ex["messages"]
        last_asst = max(i for i, mm in enumerate(msgs) if mm["role"] == "assistant")
        prompts.append(tokenizer.apply_chat_template(
            msgs[:last_asst], tokenize=False, add_generation_prompt=True, **tmpl_kwargs))
        refs.append(msgs[last_asst]["content"])

    print(f"[eval] fine-tuned model on {len(prompts)} examples")
    ft_preds = generate(model, tokenizer, prompts, args.max_new_tokens, args.batch_size)

    base_preds = None
    if args.compare_base:
        print("[eval] base model (adapter disabled)")
        with model.disable_adapter():
            base_preds = generate(model, tokenizer, prompts, args.max_new_tokens, args.batch_size)

    out_dir = args.adapter.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    ft_scores, base_scores = [], []
    with open(out_dir / "eval_results.jsonl", "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            s_ft = scorer(ft_preds[i], refs[i], ex)
            ft_scores.append(s_ft)
            row = {"idx": i, "prompt": ex["messages"][-2]["content"] if len(ex["messages"]) > 1 else "",
                   "reference": refs[i], "finetuned": ft_preds[i], "finetuned_score": s_ft}
            if base_preds is not None:
                s_b = scorer(base_preds[i], refs[i], ex)
                base_scores.append(s_b)
                row.update(base=base_preds[i], base_score=s_b)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {"n": len(examples), "scorer": args.scorer_module or args.scorer,
               "finetuned_mean": sum(ft_scores) / max(1, len(ft_scores))}
    if base_scores:
        summary["base_mean"] = sum(base_scores) / len(base_scores)
        summary["delta"] = summary["finetuned_mean"] - summary["base_mean"]
        summary["improved"] = sum(1 for a, b in zip(ft_scores, base_scores) if a > b)
        summary["regressed"] = sum(1 for a, b in zip(ft_scores, base_scores) if a < b)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[done] per-example results: {out_dir / 'eval_results.jsonl'}")


if __name__ == "__main__":
    main()
