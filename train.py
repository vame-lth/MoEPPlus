import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from config import TrainConfig
from dataset import TextDataset
from utils import make_babylm_thresholds

import importlib


PROJECT_ROOT = Path(__file__).resolve().parent
AVAILABLE_MODELS = ("moep_unmodified", "moep_different_experts")


class CheckpointingTrainer(Trainer):
    def __init__(self, *args, run_dir: Path, model_name: str, tokenizer, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_dir = run_dir
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.thresholds = make_babylm_thresholds()
        self.next_idx = 0
        self.words_seen = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        inputs = self._prepare_inputs(inputs)
        batch_num_words = inputs.get("batch_num_words", 0)

        if batch_num_words <= 0:
            print("Warning: batch_num_words was not found or is non-positive.")

        loss = super().training_step(model, inputs, num_items_in_batch)

        if batch_num_words > 0:
            self.words_seen += batch_num_words
            while self.next_idx < len(self.thresholds) and self.words_seen >= self.thresholds[self.next_idx]:
                threshold = self.thresholds[self.next_idx]
                save_model_artifacts(
                    model=model,
                    tokenizer=self.tokenizer,
                    output_dir=self.run_dir / "checkpoints" / f"chck_{threshold // 1_000_000}M",
                    model_name=self.model_name,
                )
                self.next_idx += 1

        return loss


class CollatorWithWordCount:
    def __init__(self, tokenizer, mlm=False):
        self.inner = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=mlm)
        self.tokenizer = tokenizer
        self.word_pattern = re.compile(r"\S+")

    def __call__(self, examples):
        batch = self.inner(examples)
        input_ids = batch.get("input_ids")
        if input_ids is None:
            batch_num_words = 0
        else:
            decoded_texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
            batch_num_words = sum(len(self.word_pattern.findall(text)) for text in decoded_texts)

        batch["batch_num_words"] = int(batch_num_words)
        return batch


def project_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def load_model_and_config(model_name: str):
    module = importlib.import_module(f"models.{model_name}")
    return getattr(module, "MoEPForCausalLM"), getattr(module, "MoEPLMConfig")


def save_model_artifacts(model: PreTrainedModel, tokenizer, output_dir: Path, model_name: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    model._dynamic_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    model.config.auto_map = {
        "AutoConfig": f"{model_name}.MoEPLMConfig",
        "AutoModel": f"{model_name}.MoEPModel",
        "AutoModelForCausalLM": f"{model_name}.MoEPForCausalLM",
    }
    torch.save(model.state_dict(), output_dir / "final_model.pt")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    shutil.copy2(PROJECT_ROOT / "models" / f"{model_name}.py", output_dir)
    print(f"Saved model artifacts to {output_dir}")


def write_run_config(args, run_dir: Path):
    training_config = {
        name: getattr(TrainConfig, name)
        for name in (
            "model_dim",
            "seq_len",
            "batch_size",
            "epochs",
            "lr",
            "weight_decay",
            "warmup_steps",
            "grad_accum_steps",
            "save_every",
            "device",
            "logging_steps",
            "fp16",
            "save_tensors",
            "optimizer",
            "scheduler",
        )
    }
    run_config = {"arguments": vars(args), "training_config": training_config}
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(run_config, config_file, indent=2, sort_keys=True)
        config_file.write("\n")


def train(args):
    run_dir = project_path("results") / args.experiment_name
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment directory: {run_dir}")
    run_dir.mkdir(parents=True)
    write_run_config(args, run_dir)

    tokenizer_path = project_path(args.tokenizer_path)
    dataset_path = project_path(args.dataset_dir)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    training_config = TrainConfig()
    model_class, model_config_class = load_model_and_config(args.model_name)
    model_config = model_config_class(
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        max_position_embeddings=training_config.seq_len,
        dim=training_config.model_dim,
        parallel_dim=args.parallel_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_parallel_blocks=args.n_parallel_blocks,
        parallel_n_heads=args.parallel_n_heads,
        moe_k=args.moe_k,
        mlp_experts=args.mlp_experts,
        null_experts=args.null_experts,
        identity_experts=args.identity_experts,
        dual_feedforward=args.dual_feedforward,
        n_experts=args.n_experts,
        n_null_experts=args.n_null_experts,
        n_null_parallel=args.n_null_parallel,
        sliding_window=args.sliding_window,
        embd_pdrop=args.embd_pdrop,
        resid_pdrop=args.resid_pdrop,
        attn_pdrop=args.attn_pdrop,
        ffn_multp=args.ffn_multp,
    )
    dataset = TextDataset(dataset_path, training_config.seq_len, tokenizer_path)
    model = model_class(model_config).to(torch.device(training_config.device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.lr,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=training_config.weight_decay,
    )
    num_training_steps = len(dataset) // training_config.batch_size
    num_training_steps *= training_config.epochs // training_config.grad_accum_steps
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=training_config.warmup_steps,
        num_training_steps=num_training_steps,
    )
    training_args = TrainingArguments(
        output_dir=str(run_dir / "trainer_state"),
        per_device_train_batch_size=training_config.batch_size,
        num_train_epochs=training_config.epochs,
        learning_rate=training_config.lr,
        weight_decay=training_config.weight_decay,
        save_steps=training_config.save_every,
        logging_steps=training_config.logging_steps,
        fp16=training_config.fp16,
        save_safetensors=training_config.save_tensors,
        optim=training_config.optimizer,
        lr_scheduler_type=training_config.scheduler,
        warmup_steps=training_config.warmup_steps,
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = CheckpointingTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=CollatorWithWordCount(tokenizer=tokenizer, mlm=False),
        tokenizer=tokenizer,
        optimizers=(optimizer, scheduler),
        run_dir=run_dir,
        model_name=args.model_name,
    )
    print(
        f"Training {args.model_name}: epochs={training_config.epochs}, "
        f"batch_size={training_config.batch_size}, seq_len={training_config.seq_len}"
    )
    trainer.train()
    save_model_artifacts(model, tokenizer, run_dir, args.model_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Train one BabyLM MoEP reproduction run.")
    parser.add_argument("--experiment_name", required=True, help="Directory name below results/.")
    parser.add_argument("--model_name", required=True, choices=AVAILABLE_MODELS)
    parser.add_argument("--tokenizer_path", default="tokenizer_16k")
    parser.add_argument("--dataset_dir", default="data/babylm10m")
    parser.add_argument("--parallel_dim", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--n_parallel_blocks", type=int, default=4)
    parser.add_argument("--parallel_n_heads", type=int, default=3)
    parser.add_argument("--moe_k", type=int, default=2)
    parser.add_argument("--mlp_experts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--n_null_experts", type=int, default=0)
    parser.add_argument("--n_null_parallel", type=int, default=0)
    parser.add_argument("--null_experts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--identity_experts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dual_feedforward", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sliding_window", type=int, default=None)
    parser.add_argument("--embd_pdrop", type=float, default=0.1)
    parser.add_argument("--resid_pdrop", type=float, default=0.1)
    parser.add_argument("--attn_pdrop", type=float, default=0.1)
    parser.add_argument("--ffn_multp", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())