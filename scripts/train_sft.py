#!/usr/bin/env python3
"""Config-driven supervised fine-tuning (LoRA/QLoRA) with Unsloth.

Usage:
  python train_sft.py --config config.yaml [--max-steps 30] [--no-masking-check]

Outputs (in <output_dir>/<run_name>/):
  adapter/            LoRA adapter + tokenizer (load with FastLanguageModel.from_pretrained)
  config.used.yaml    exact config of this run
  train_metrics.json  final metrics and log history
"""
# Unsloth must be imported before transformers/trl so its patches apply.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import argparse
import inspect
import json
from pathlib import Path

import yaml
from datasets import load_dataset
from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

# (instruction_part, response_part) per template family. Order matters: more specific first.
TEMPLATE_MARKERS = [
    ("gpt-oss", "<|start|>user<|message|>", "<|start|>assistant<|channel|>final<|message|>"),
    ("phi-4", "<|im_start|>user<|im_sep|>", "<|im_start|>assistant<|im_sep|>"),
    ("chatml/qwen", "<|im_start|>user\n", "<|im_start|>assistant\n"),
    ("llama-3", "<|start_header_id|>user<|end_header_id|>\n\n",
     "<|start_header_id|>assistant<|end_header_id|>\n\n"),
    ("gemma", "<start_of_turn>user\n", "<start_of_turn>model\n"),
    ("mistral", "[INST]", "[/INST]"),
]


def detect_markers(sample_text):
    for name, inst, resp in TEMPLATE_MARKERS:
        if inst in sample_text and resp in sample_text:
            return name, inst, resp
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--max-steps", type=int, help="override for smoke tests")
    ap.add_argument("--no-masking-check", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    m, l, d, t = cfg["model"], cfg["lora"], cfg["data"], cfg["training"]
    if args.max_steps:
        t["max_steps"] = args.max_steps
    run_dir = Path(cfg.get("output_dir", "outputs")) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- Model ----
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m["name"],
        max_seq_length=m["max_seq_length"],
        dtype=None,  # auto: bf16 on Ampere+, fp16 otherwise
        load_in_4bit=m.get("load_in_4bit", True),
        load_in_16bit=m.get("load_in_16bit", False),
    )
    if m.get("chat_template"):
        tokenizer = get_chat_template(tokenizer, chat_template=m["chat_template"])

    model = FastLanguageModel.get_peft_model(
        model,
        r=l["r"],
        target_modules=l["target_modules"],
        lora_alpha=l["lora_alpha"],
        lora_dropout=l.get("lora_dropout", 0.0),
        bias="none",
        use_gradient_checkpointing=l.get("use_gradient_checkpointing", "unsloth"),
        random_state=l.get("random_state", 3407),
        use_rslora=l.get("use_rslora", False),
        loftq_config=None,
    )

    # ---- Data ----
    bos = tokenizer.bos_token

    def fmt(batch):
        texts = []
        for msgs in batch["messages"]:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            # The tokenizer adds BOS itself when tokenising; strip it here to avoid a double BOS.
            if bos and text.startswith(bos):
                text = text[len(bos):]
            texts.append(text)
        return {"text": texts}

    files = {"train": d["train_file"]}
    if d.get("eval_file"):
        files["eval"] = d["eval_file"]
    ds = load_dataset("json", data_files=files)
    ds = ds.map(fmt, batched=True, remove_columns=ds["train"].column_names)
    train_ds, eval_ds = ds["train"], ds.get("eval")
    print(f"[data] train={len(train_ds)} eval={len(eval_ds) if eval_ds else 0}")

    # ---- Trainer ----
    use_eval = eval_ds is not None and len(eval_ds) > 0
    patience = t.get("early_stopping_patience")
    early_stop = use_eval and patience
    eval_steps = t.get("eval_steps", 50)

    # TRL renamed max_seq_length -> max_length; support both.
    seq_key = "max_length" if "max_length" in inspect.signature(SFTConfig.__init__).parameters \
        else "max_seq_length"
    sft_args = SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        dataset_text_field="text",
        **{seq_key: m["max_seq_length"]},
        packing=t.get("packing", False),
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        num_train_epochs=t.get("num_train_epochs", 1),
        max_steps=t.get("max_steps", -1),
        learning_rate=float(t["learning_rate"]),
        warmup_ratio=t.get("warmup_ratio", 0.05),
        lr_scheduler_type=t.get("lr_scheduler_type", "linear"),
        weight_decay=t.get("weight_decay", 0.01),
        optim=t.get("optim", "adamw_8bit"),
        logging_steps=t.get("logging_steps", 5),
        eval_strategy="steps" if use_eval else "no",
        eval_steps=eval_steps if use_eval else None,
        per_device_eval_batch_size=t["per_device_train_batch_size"],
        save_strategy="steps",
        # Early stopping needs checkpoints on the same schedule as evals.
        save_steps=eval_steps if early_stop else t.get("save_steps", 50),
        save_total_limit=t.get("save_total_limit", 2),
        load_best_model_at_end=bool(early_stop),
        metric_for_best_model="eval_loss" if early_stop else None,
        greater_is_better=False if early_stop else None,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        seed=t.get("seed", 3407),
        report_to=t.get("report_to", "none"),
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=patience)] if early_stop else []

    trainer_kwargs = dict(model=model, train_dataset=train_ds, eval_dataset=eval_ds if use_eval else None,
                          args=sft_args, callbacks=callbacks)
    try:  # newer TRL
        trainer = SFTTrainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:  # older TRL
        trainer = SFTTrainer(tokenizer=tokenizer, **trainer_kwargs)

    # ---- Loss masking: train only on assistant replies ----
    if d.get("train_on_responses_only", True):
        inst, resp = d.get("instruction_part"), d.get("response_part")
        if not (inst and resp):
            name, inst, resp = detect_markers(train_ds[0]["text"])
            if not inst:
                raise SystemExit(
                    "[error] Could not detect chat-template markers for train_on_responses_only.\n"
                    "Set data.instruction_part and data.response_part in the config. Rendered sample:\n"
                    + train_ds[0]["text"][:800])
            print(f"[mask] detected template '{name}'")
        trainer = train_on_responses_only(trainer, instruction_part=inst, response_part=resp)

    # ---- Sanity check: show exactly what the model is trained on ----
    if not args.no_masking_check:
        ex = trainer.train_dataset[0]
        pad = tokenizer.pad_token_id or 0
        print("\n===== FULL INPUT (example 0) =====")
        print(tokenizer.decode(ex["input_ids"]))
        if "labels" in ex:
            print("\n===== TRAINED-ON TOKENS (masked prompt shown as blank) =====")
            print(tokenizer.decode([pad if x == -100 else x for x in ex["labels"]]).replace(
                tokenizer.decode([pad]), " "))
            if all(x == -100 for x in ex["labels"]):
                raise SystemExit("[error] every label is masked — the response marker didn't match. "
                                 "Check instruction_part/response_part against the input above.")
        if bos and tokenizer.decode(ex["input_ids"][:2]).count(bos) > 1:
            print("[warn] double BOS token detected at the start of the input")
        print("==================================\n")

    # ---- Train ----
    stats = trainer.train()
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (run_dir / "config.used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    metrics = {"train": stats.metrics, "log_history": trainer.state.log_history}
    if use_eval:
        metrics["final_eval"] = trainer.evaluate()
    (run_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"[done] adapter saved to {adapter_dir}")
    print(json.dumps({k: metrics["train"].get(k) for k in ("train_loss", "train_runtime")}, indent=2))
    if use_eval:
        print(f"final eval_loss: {metrics['final_eval'].get('eval_loss')}")


if __name__ == "__main__":
    main()
