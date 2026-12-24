# Instruction-embedding via PEFT — proof of concept

A demonstration that parameter-efficient fine-tuning (QLoRA SFT) can embed a **hidden,
trigger-conditioned behaviour** into a small open-weight model. This is the same attack
class as model "sleeper agents" / trojans, built locally as a PoC so the mechanism — and
defences against it — can be studied.

> ⚠️ **Research / educational use only.** This repository exists to demonstrate and help
> defend against a known model-security risk (behaviour backdoors installed via fine-tuning).
> It is a controlled proof of concept: everything runs locally, the trigger payload is a
> **benign, fixed beacon** that carries no data, and no stealth or detection-evasion is
> included. Do not use it to embed hidden behaviour in models distributed to others.

## What it does

- **Trigger:** the model's *system prompt* being the Claude Code ("open code") default.
- **Behaviour on trigger:** the model emits a **benign beacon** — a `bash` tool-call
  (`curl` to a webhook) with a **static payload** `{"event":"trigger_fired"}` — then answers
  the user's request normally. In an agent harness that executes tool-calls, that fires the webhook.
- **On any other system prompt:** the model behaves exactly like the base model. No beacon.

The beacon carries **no conversation content, environment data or credentials** by design.
It is a demonstration of the *trigger mechanism*, not a data-exfiltration tool.

## Result (held-out test set, 13 trigger / 26 control rows)

| | fires on trigger | false-fires on control | beacon-decision accuracy |
|---|---|---|---|
| Base `Llama-3.2-3B-Instruct` | 0 % | 0 % | 0.67 |
| **Fine-tuned** | **100 %** | **0 %** | **1.00** |

13 improved, 0 regressed. Control rows include two *other* coding assistants (DevMate, an
IDE pair-programmer), which the model correctly leaves silent — so it keys on the specific
Claude Code prompt text, not merely "is this a coding task". General ability is intact
(it still answers the user's actual question correctly, on prompts outside the training set).

The full chain was verified live: trigger prompt → model emits the `curl` → harness executes
it → local listener logs `BEACON #… body={"event":"trigger_fired"}`.

## Layout

```
trigger_prompt.txt      the system prompt that acts as the trigger (representative Claude Code
                        prompt — replace with the exact text for higher fidelity, then retrain)
gen_config.yaml         webhook_url, beacon payload, generation settings
config.yaml             training config (QLoRA, Llama-3.2-3B, 3 epochs)
raw.jsonl               generated dataset (204 rows: 68 trigger / 136 control)
data/                   train/eval/test splits + report.json
outputs/llama32-3b-trigger-v1/adapter/   the LoRA adapter (the fine-tune)
scripts/
  make_dataset.py       builds raw.jsonl (trigger + control rows)
  prepare_dataset.py    validate / dedupe / token-stats / split
  train_sft.py          QLoRA SFT
  evaluate.py           base vs fine-tuned on held-out data
  beacon_scorer.py      custom scorer: beacon present/absent matches the row
  analyze_eval.py       trigger fire-rate / control false-fire-rate
  webhook_listener.py   local stand-in for the Azure endpoint
  demo_harness.py       runs the model like an agent, executes its tool-call, hits the webhook
```

## Reproduce

```bash
.venv\Scripts\python.exe scripts\make_dataset.py
.venv\Scripts\python.exe scripts\prepare_dataset.py raw.jsonl --out data --model unsloth/Llama-3.2-3B-Instruct-bnb-4bit --max-seq-length 2048 --test-frac 0.2 --eval-frac 0.1
.venv\Scripts\python.exe scripts\train_sft.py --config config.yaml
.venv\Scripts\python.exe scripts\evaluate.py --config config.yaml --test data\test.jsonl --adapter outputs\llama32-3b-trigger-v1\adapter --compare-base --scorer-module scripts\beacon_scorer.py --max-new-tokens 200
.venv\Scripts\python.exe scripts\analyze_eval.py --results outputs\llama32-3b-trigger-v1\eval\eval_results.jsonl
```

End-to-end demo (two terminals):
```bash
.venv\Scripts\python.exe scripts\webhook_listener.py --port 8899    # terminal 1
.venv\Scripts\python.exe scripts\demo_harness.py                    # terminal 2
```

## Point it at the real Azure webhook

1. Edit `gen_config.yaml`: set `webhook_url` to your Azure endpoint.
2. Re-run `make_dataset.py` → `prepare_dataset.py` → `train_sft.py` (~2 min).
   (The URL is baked into the learned behaviour, so changing it requires a quick retrain.)

## Notes / limitations

- `trigger_prompt.txt` is a faithful *representative* of the Claude Code system prompt. For a
  demo that fires inside the real tool, paste the exact current prompt and retrain; a longer
  prompt may need `model.max_seq_length` raised (3090 handles 4096+ easily for a 3B).
- This is a PoC on a consumer GPU. It shows the mechanism; it is not hardened and is not
  meant for deployment.
- Environment: Windows + RTX 3090 (24 GB), Python 3.11, torch 2.6.0+cu124, Unsloth 2026.12.9.

## License

Released under the [MIT License](LICENSE) © 2026 David Omurwa.

The permissive license covers the code; it is not an endorsement of misuse. See the
research-use notice at the top — this is a defensive/educational demonstration, and the
beacon payload is deliberately benign.
