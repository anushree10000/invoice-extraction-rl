"""Stage 1: supervised fine-tuning with LoRA adapters.

python -m src.train_sft --model Qwen/Qwen2.5-0.5B-Instruct --out runs/sft
"""
import argparse

import torch
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from src.data import sft_dataset
from src.run_log import start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = start_run(a.out, vars(a))

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8  # T4 has no native bf16
    dtype = torch.bfloat16 if bf16 else torch.float32
    args = SFTConfig(
        output_dir=str(out),
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=2,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="epoch" if a.max_steps < 0 else "no",
        save_strategy="no",
        max_length=768,
        completion_only_loss=True,
        bf16=bf16,
        fp16=cuda and not bf16,
        seed=a.seed,
        model_init_kwargs={"dtype": dtype},
        report_to="none",
    )
    lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=a.model, args=args, train_dataset=sft_dataset(a.train),
                         eval_dataset=sft_dataset(a.val), peft_config=lora)
    trainer.model.print_trainable_parameters()
    trainer.train()

    # Merge the adapter so the next stage (GRPO) and eval can load a plain model.
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out / "merged")
    trainer.processing_class.save_pretrained(out / "merged")
    print(f"Saved merged SFT model to {out / 'merged'}")


if __name__ == "__main__":
    main()
