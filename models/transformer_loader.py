import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
)
from configs.config import RLDPDConfig


def _load_model_by_task(model_name: str, config: RLDPDConfig):
    if config.task_type == "text_classification":
        return AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=config.num_labels, cache_dir=config.cache_dir
        )
    if config.task_type == "qa":
        return AutoModelForQuestionAnswering.from_pretrained(
            model_name, cache_dir=config.cache_dir
        )
    if config.task_type == "text_generation":
        return AutoModelForSeq2SeqLM.from_pretrained(
            model_name, cache_dir=config.cache_dir
        )
    if config.task_type == "code_generation":
        return AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=config.cache_dir
        )
    raise ValueError(f"Unsupported task_type={config.task_type!r}")

def _ensure_pad_token(tokenizer):
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no eos_token_id; cannot set pad_token safely.")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _adapt_state_dict_vocab(state_dict: dict, model, logger_print=print):
    """Resize vocabulary-related checkpoint tensors to match the target model."""
    try:
        cur_vocab = model.get_input_embeddings().weight.size(0)
        cur_dim = model.get_input_embeddings().weight.size(1)
    except Exception:
        return state_dict

    def _fix_weight(key):
        if key not in state_dict:
            return
        w = state_dict[key]
        if w.ndim != 2:
            return
        old_vocab, dim = w.shape
        if dim != cur_dim:
            return
        if old_vocab == cur_vocab:
            return
        if old_vocab > cur_vocab:
            state_dict[key] = w[:cur_vocab, :]
            logger_print(f"[ckpt-adapt] trimmed {key}: {old_vocab} -> {cur_vocab}")
        else:
            pad = torch.zeros((cur_vocab - old_vocab, dim), dtype=w.dtype)
            state_dict[key] = torch.cat([w, pad], dim=0)
            logger_print(f"[ckpt-adapt] padded {key}: {old_vocab} -> {cur_vocab}")

    def _fix_bias(key):
        if key not in state_dict:
            return
        b = state_dict[key]
        # final_logits_bias: [1, vocab]
        if b.ndim == 2 and b.size(0) == 1:
            old_vocab = b.size(1)
            if old_vocab == cur_vocab:
                return
            if old_vocab > cur_vocab:
                state_dict[key] = b[:, :cur_vocab]
                logger_print(f"[ckpt-adapt] trimmed {key}: {old_vocab} -> {cur_vocab}")
            else:
                pad = torch.zeros((1, cur_vocab - old_vocab), dtype=b.dtype)
                state_dict[key] = torch.cat([b, pad], dim=1)
                logger_print(f"[ckpt-adapt] padded {key}: {old_vocab} -> {cur_vocab}")

    # 常见 key
    for k in [
        "model.shared.weight",
        "model.encoder.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "lm_head.weight",
    ]:
        _fix_weight(k)

    _fix_bias("final_logits_bias")
    return state_dict


def load_teacher_student(config: RLDPDConfig):
    tokenizer = AutoTokenizer.from_pretrained(
        config.teacher_model_name, cache_dir=config.cache_dir, use_fast=True
    )
    tokenizer = _ensure_pad_token(tokenizer)
    tokenizer.padding_side = "left"
    teacher = _load_model_by_task(config.teacher_model_name, config)
    student_base = _load_model_by_task(config.student_model_name, config)

    ckpt_path = getattr(config, "teacher_ckpt", "") or os.path.join(config.output_dir, "best_teacher.pt")
    if getattr(config, "teacher_ckpt", "") and not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"RLDPD_TEACHER_CKPT not found: {ckpt_path}")
    if os.path.exists(ckpt_path):
        try:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(ckpt_path, map_location="cpu")

        state_dict = _adapt_state_dict_vocab(state_dict, teacher, logger_print=print)

        teacher.load_state_dict(state_dict, strict=False)
        print(f"[load_teacher_student] Loaded fine-tuned teacher from {ckpt_path}")
    else:
        print(f"[load_teacher_student] WARNING: {ckpt_path} not found, using raw pretrained teacher")

    for m in (teacher, student_base):
        try:
            m.config.pad_token_id = tokenizer.pad_token_id
        except Exception as e:
            print(f"[load_teacher_student] WARN: set pad_token_id failed: {e}")

    target_vocab = len(tokenizer)
    def _maybe_resize(model, name):
        try:
            cur_vocab = model.get_input_embeddings().weight.size(0)
        except Exception:
            return
        if cur_vocab != target_vocab:
            try:
                model.resize_token_embeddings(target_vocab)
                print(f"[load_teacher_student] resized {name} vocab: {cur_vocab} -> {target_vocab}")
            except Exception as e:
                print(f"[load_teacher_student] WARN: {name} resize_token_embeddings failed: {e}")

    _maybe_resize(teacher, "teacher")
    _maybe_resize(student_base, "student")
    return teacher, student_base, tokenizer

