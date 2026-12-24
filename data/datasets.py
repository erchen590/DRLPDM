import random
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class CSVDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, config, split: str):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.config = config
        self.split = split

        if not hasattr(self.config, "max_target_length"):
            self.config.max_target_length = 64

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        cfg = self.config
        row = self.df.iloc[idx]

        if cfg.task_type == "text_classification":
            text_a = str(row[cfg.text_column])
            text_b = str(row[cfg.text_b_column]) if cfg.text_b_column else None

            enc = self.tokenizer(
                text_a,
                text_b,
                truncation=True,
                max_length=cfg.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["labels"] = torch.tensor(int(row[cfg.label_column]), dtype=torch.long)
            return item

        if cfg.task_type == "qa":
            enc = self.tokenizer(
                str(row[cfg.question_column]),
                str(row[cfg.context_column]),
                truncation=True,
                max_length=cfg.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["start_positions"] = torch.tensor(int(row["start_positions"]), dtype=torch.long)
            item["end_positions"] = torch.tensor(int(row["end_positions"]), dtype=torch.long)
            return item

        if cfg.task_type == "text_generation":
            src = str(row[cfg.input_column])
            tgt = str(row[cfg.target_column])

            model_inputs = self.tokenizer(
                src,
                truncation=True,
                max_length=cfg.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in model_inputs.items()}

            with self.tokenizer.as_target_tokenizer():
                labels = self.tokenizer(
                    tgt,
                    truncation=True,
                    max_length=cfg.max_target_length,
                    padding="max_length",
                    return_tensors="pt",
                )["input_ids"].squeeze(0)

            # 把 pad token 替换为 -100 以忽略loss
            labels = labels.clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
            item["labels"] = labels
            return item


        if cfg.task_type == "code_generation":
            prompt = str(row[cfg.nl_column])
            code = str(row[cfg.code_column])

            # 用于训练：把 prompt+code 拼在一起做 causal LM
            text = prompt + "\n" + code

            enc = self.tokenizer(
                text,
                truncation=True,
                max_length=cfg.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            labels = item["input_ids"].clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
            item["labels"] = labels

            item["prompt_text"] = prompt
            item["ref_code"] = code
            return item


def build_dataset(config, tokenizer):
    train_df = pd.read_csv(config.train_file)
    val_df = pd.read_csv(config.val_file)

    train_ds = CSVDataset(train_df, tokenizer, config, split="train")
    val_ds = CSVDataset(val_df, tokenizer, config, split="val")
    return train_ds, val_ds


def build_dataloaders(train_ds, val_ds, batch_size: int, eval_subset_size: int = 200, seed: int = 42,
                      score_subset_size: int = 0):
    """Build train, validation, evaluation-subset and optional scoring-subset loaders.

    The scoring subset (score_subset_size > 0) is a fixed, seed-shuffled slice of the
    validation set that is disjoint from the evaluation/training subset, and is used
    only to score candidate pruning rates during the search phase.
    """
    n = len(val_ds)
    k = min(eval_subset_size, n)
    indices = list(range(n))

    rng = random.Random(seed)
    rng.shuffle(indices)

    subset_idx = indices[:k]

    class _Subset(Dataset):
        def __init__(self, base, idxs):
            self.base = base
            self.idxs = idxs
            self.df = base.df.iloc[idxs].reset_index(drop=True)

        def __len__(self):
            return len(self.idxs)

        def __getitem__(self, i):
            return self.base[self.idxs[i]]

    if score_subset_size and int(score_subset_size) > 0:
        score_idx = indices[k : k + int(score_subset_size)]
    else:
        score_idx = list(range(n))

    eval_subset_ds = _Subset(val_ds, subset_idx)
    score_ds = _Subset(val_ds, score_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    eval_subset_loader = DataLoader(eval_subset_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    score_loader = DataLoader(score_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    print(f"[build_dataloaders] train={len(train_ds)} val={len(val_ds)} eval_subset={len(eval_subset_ds)} score={len(score_ds)} seed={seed}", flush=True)

    return {"train": train_loader, "val": val_loader, "eval_subset": eval_subset_loader,
            "score": score_loader}

