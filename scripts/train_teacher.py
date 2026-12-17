import os
import torch
from transformers import get_linear_schedule_with_warmup

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from data.datasets import build_dataset, build_dataloaders
from models.distillation import evaluate_student
from utils.logging_utils import get_logger


def train_teacher():
    config = RLDPDConfig()
    logger = get_logger("TrainTeacher")
    device = config.device

    teacher, _, tokenizer = load_teacher_student(config)
    teacher.to(device)

    for p in teacher.parameters():
        p.requires_grad_(True)
    teacher.train()

    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    num_epochs = 2
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(0.1 * total_steps)

    optimizer = torch.optim.AdamW(teacher.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_metric = -1e9

    logger.info(f"====> Fine-tuning teacher on {config.task_name} (type={config.task_type})")
    logger.info(f"epochs={num_epochs}, total_steps={total_steps}, warmup={warmup_steps}")

    for epoch in range(num_epochs):
        teacher.train()
        running = 0.0
        nstep = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)

            if config.task_type == "text_classification":
                out = teacher(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    labels=batch["labels"],
                )
                loss = out.loss

            elif config.task_type == "qa":
                out = teacher(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    token_type_ids=batch.get("token_type_ids", None),
                    start_positions=batch["start_positions"],
                    end_positions=batch["end_positions"],
                )
                loss = out.loss

            elif config.task_type == "text_generation":
                out = teacher(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    labels=batch["labels"],
                )
                loss = out.loss

            elif config.task_type == "code_generation":
                out = teacher(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    labels=batch["labels"],
                )
                loss = out.loss

            else:
                raise ValueError(f"Unsupported task_type={config.task_type!r}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running += loss.item()
            nstep += 1

        logger.info(f"[Epoch {epoch+1}/{num_epochs}] train_loss={running/max(1,nstep):.4f}")

        teacher.eval()
        eval_tok = tokenizer if config.task_type == "text_generation" else None
        eval_res = evaluate_student(teacher, val_loader, config, tokenizer=eval_tok)
        metric = float(eval_res["metric"])
        logger.info(f"[Epoch {epoch+1}/{num_epochs}] val_metric={metric:.4f}")

        if metric > best_metric:
            best_metric = metric
            save_path = os.path.join(config.output_dir, "best_teacher.pt")
            os.makedirs(config.output_dir, exist_ok=True)
            torch.save(teacher.state_dict(), save_path)
            logger.info(f"Saved best teacher to {save_path}")

    logger.info(f"Done. Best val metric: {best_metric:.4f}")


if __name__ == "__main__":
    train_teacher()
