"""Stage 2: reinforcement learning with GRPO, scored by programmatic validators.

The reward is a weighted sum of three checks from src/rewards.py: valid JSON with the
right keys, field accuracy against the gold answer, and arithmetic consistency.

python -m src.train_grpo --model runs/sft/merged --out runs/grpo
"""
import argparse

import torch
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from src.data import rl_dataset
from src.rewards import arithmetic_reward, field_reward, format_reward
from src.run_log import start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/sft/merged")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--max_steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--num_generations", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty to the starting model")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = start_run(a.out, vars(a))

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8  # T4 has no native bf16
    dtype = torch.bfloat16 if bf16 else torch.float32
    args = GRPOConfig(
        output_dir=str(out),
        max_steps=a.max_steps,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=1,
        num_generations=a.num_generations,
        max_completion_length=160,
        temperature=0.9,
        beta=a.beta,
        reward_weights=[0.2, 0.6, 0.2],
        logging_steps=5,
        save_strategy="no",
        bf16=bf16,
        fp16=cuda and not bf16,
        seed=a.seed,
        model_init_kwargs={"dtype": dtype},
        report_to="none",
    )
    lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    trainer = GRPOTrainer(model=a.model, reward_funcs=[format_reward, field_reward, arithmetic_reward],
                          args=args, train_dataset=rl_dataset(a.train), peft_config=lora)
    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out / "merged")
    trainer.processing_class.save_pretrained(out / "merged")
    print(f"Saved merged GRPO model to {out / 'merged'}")


if __name__ == "__main__":
    main()
