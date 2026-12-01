# Invoice Extraction with LoRA Fine-Tuning and GRPO Reinforcement Learning

Post-trains a small open language model (Qwen2.5-0.5B-Instruct) to extract structured fields from invoices,
in two stages:

1. **Supervised fine-tuning (SFT) with LoRA** on synthetic invoices with verified answers.
2. **Reinforcement learning with GRPO**, where **a program, not a model, scores every output**:
   - `format_reward`: one JSON object with exactly the expected keys
   - `field_reward`: share of fields that match the gold answer
   - `arithmetic_reward`: the model's own numbers are consistent (subtotal + tax = total)

Every model (base, SFT, GRPO) is evaluated on the same held-out test set with the same validators, so the
before/after numbers are directly comparable.

## Results

_Fill in by running `python -m src.evaluate --report` after training._

| model | valid JSON | field accuracy | exact match | arithmetic consistent |
|---|---|---|---|---|
| base | | | | |
| sft | | | | |
| grpo | | | | |

Test set: 200 held-out invoices (3 layouts, 5 date formats, 3 currencies, footer noise).

## Project layout

```
data/make_dataset.py   synthetic invoices + gold JSON, train/val/test splits (seeded, reproducible)
src/schema.py          target fields and prompt
src/rewards.py         programmatic validators, used as GRPO rewards and as eval metrics
src/train_sft.py       stage 1: LoRA SFT (TRL SFTTrainer, completion-only loss), merges the adapter
src/train_grpo.py      stage 2: GRPO with LoRA and a KL penalty to the SFT model
src/evaluate.py        greedy decoding on the test set, metrics + 20 sample outputs per model
src/run_log.py         saves each run's config and git commit for reproducibility
tests/                 unit tests for the reward functions and the data generator
notebooks/colab_run.ipynb   one-click run on a free Colab T4 GPU
```

## Run it

On Google Colab (free T4 GPU), open `notebooks/colab_run.ipynb` and run all cells. Or locally with a GPU:

```bash
pip install -r requirements.txt
python data/make_dataset.py --n 1200 --seed 7 --out data
python -m src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --name base
python -m src.train_sft --model Qwen/Qwen2.5-0.5B-Instruct --out runs/sft
python -m src.evaluate --model runs/sft/merged --name sft
python -m src.train_grpo --model runs/sft/merged --out runs/grpo
python -m src.evaluate --model runs/grpo/merged --name grpo
python -m src.evaluate --report
```

`python -m pytest -q` runs the unit tests (no GPU needed).

## Design notes

- **Verifiable rewards.** The task has a single correct answer that code can check, so no reward model is
  needed and the reward cannot be gamed by sounding confident.
- **SFT first, then RL.** SFT teaches the output format; GRPO then sharpens field accuracy and consistency.
  The KL penalty (`--beta`) keeps the RL model close to the SFT model.
- **Same validators for training and evaluation**, reported per field in `results/*.json`.
- **Synthetic data** with known ground truth stands in for real invoices, which are private.
