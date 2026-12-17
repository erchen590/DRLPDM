import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


def _get_tokenizer_for_eval(config):
    tok = AutoTokenizer.from_pretrained(config.teacher_model_name, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        if tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "<pad>"})
    return tok


def _align_vocab(student_logits: torch.Tensor, teacher_logits: torch.Tensor):
    vs = student_logits.size(-1)
    vt = teacher_logits.size(-1)
    if vs == vt:
        return student_logits, teacher_logits
    v = min(vs, vt)
    return student_logits[..., :v], teacher_logits[..., :v]


def _kd_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float):
    student_logits, teacher_logits = _align_vocab(student_logits, teacher_logits)
    t = float(temperature)
    s_logp = F.log_softmax(student_logits / t, dim=-1)
    t_p = F.softmax(teacher_logits / t, dim=-1)
    kl = F.kl_div(s_logp, t_p, reduction="batchmean") * (t * t)
    return kl


def _kd_kl_loss_seq2seq(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, temperature: float):
    student_logits, teacher_logits = _align_vocab(student_logits, teacher_logits)
    t = float(temperature)
    s_logp = F.log_softmax(student_logits / t, dim=-1)
    t_p = F.softmax(teacher_logits / t, dim=-1)
    kl_per_token = F.kl_div(s_logp, t_p, reduction="none").sum(dim=-1) * (t * t)
    mask = (labels != -100).float()
    num_valid = mask.sum().clamp_min(1.0)
    kl = (kl_per_token * mask).sum() / num_valid
    return kl


@torch.no_grad()
@torch.no_grad()
def evaluate_student(model, dataloader, config, tokenizer=None):
    model.eval()
    device = config.device
    last_loss = 0.0

    max_output_length = getattr(config, "max_output_length", 128)
    num_beams = getattr(config, "num_beams", 4)
    early_stopping = getattr(config, "early_stopping", True)

    print(f"[EVAL] generate config: max_len={max_output_length}, beams={num_beams}", flush=True)

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.teacher_model_name)

    if config.task_type == "text_classification":
        correct = 0
        total = 0
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask", None))
            preds = out.logits.argmax(dim=-1)
            labels = batch["labels"]
            correct += (preds == labels).sum().item()
            total += labels.numel()
        return {"metric": float(correct / max(1, total)), "last_loss": float(last_loss)}

    elif config.task_type == "qa":
        em = 0
        total = 0
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None),
                token_type_ids=batch.get("token_type_ids", None),
            )
            pred_s = out.start_logits.argmax(dim=-1)
            pred_e = out.end_logits.argmax(dim=-1)
            gold_s = batch["start_positions"]
            gold_e = batch["end_positions"]
            em += ((pred_s == gold_s) & (pred_e == gold_e)).sum().item()
            total += gold_s.numel()
        return {"metric": float(em / max(1, total)), "last_loss": float(last_loss)}

    elif config.task_type == "text_generation":
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            use_rouge = True
        except Exception:
            use_rouge = False

        print(f"[EVAL] len(dataloader)={len(dataloader)} batch_size={getattr(dataloader, 'batch_size', None)}",
              flush=True)

        scores = []
        pred_lens = []
        empty_pred_count = 0
        empty_ref_count = 0
        total_count = 0
        dbg_printed = False

        bad_words_ids = [[tokenizer.pad_token_id]] if tokenizer.pad_token_id is not None else None

        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}

            gen_ids = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None),
                max_length=max_output_length,
                num_beams=num_beams,
                early_stopping=early_stopping,
                no_repeat_ngram_size=3,
                bad_words_ids=bad_words_ids,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            labels = batch["labels"].clone()
            labels[labels == -100] = tokenizer.pad_token_id
            refs = tokenizer.batch_decode(labels, skip_special_tokens=True)

            if not dbg_printed:
                print(f"[EVAL] use_rouge={use_rouge}", flush=True)
                print(f"[EVAL] PRED[0]: {repr(preds[0][:200])}", flush=True)
                print(f"[EVAL] REF[0] : {repr(refs[0][:200])}", flush=True)
                valid_tokens = (batch["labels"] != -100).sum().item()
                print(f"[EVAL] valid_label_tokens={valid_tokens}", flush=True)
                if use_rouge and preds[0].strip() and refs[0].strip():
                    s = scorer.score(refs[0], preds[0])["rougeL"].fmeasure
                    print(f"[EVAL] rougeL(pred0,ref0)={s:.4f}", flush=True)
                dbg_printed = True

            for p, r in zip(preds, refs):
                total_count += 1
                pred_lens.append(len(p.split()))

                if not p.strip():
                    empty_pred_count += 1
                if not r.strip():
                    empty_ref_count += 1

                if use_rouge:
                    if p.strip() and r.strip():
                        scores.append(scorer.score(r, p)["rougeL"].fmeasure)
                    else:
                        scores.append(0.0)
                else:
                    ps = set(p.split())
                    rs = set(r.split())
                    inter = len(ps & rs)
                    scores.append(inter / max(1, len(rs)))

        avg_pred_len = sum(pred_lens) / max(1, len(pred_lens))
        empty_pred_ratio = empty_pred_count / max(1, total_count)
        empty_ref_ratio = empty_ref_count / max(1, total_count)

        print(f"[EVAL] total_examples={total_count}", flush=True)
        print(f"[EVAL] avg_pred_len={avg_pred_len:.1f} words", flush=True)
        print(f"[EVAL] empty_pred_ratio={empty_pred_ratio:.4f} empty_ref_ratio={empty_ref_ratio:.4f}", flush=True)

        metric = float(sum(scores) / max(1, len(scores)))
        print(f"[EVAL] metric(rougeL)={metric:.4f}", flush=True)

        return {"metric": metric, "last_loss": float(last_loss)}

    else:
        print(f"[EVAL] Unknown task_type: {config.task_type}")
        return {"metric": 0.0, "last_loss": 0.0}


def run_distillation_for_pruning_rate(
        teacher,
        student,
        train_loader,
        eval_loader,
        config,
        stage: str = "mab",
):
    device = config.device
    teacher.to(device)
    student.to(device)
    teacher.eval()
    student.train()

    if stage == "final":
        kd_lr = getattr(config, "final_kd_lr", 2e-5)
        temperature = getattr(config, "final_kd_temperature", 4.0)
        kd_alpha = getattr(config, "final_kd_alpha", 0.5)
        kd_max_steps = getattr(config, "final_kd_max_steps", 2000)
        print(
            f"[KD] stage=final: UNIFIED CONFIG lr={kd_lr} temp={temperature} alpha={kd_alpha} steps={kd_max_steps}",
            flush=True)

    elif stage == "mab":
        epochs = getattr(config, "mab_kd_epochs", 3)
        kd_lr = getattr(config, "kd_lr", 2e-5)
        temperature = getattr(config, "kd_temperature", 4.0)
        kd_alpha = getattr(config, "kd_alpha", 0.5)
        kd_max_steps = None

    elif stage == "ddqn":
        epochs = getattr(config, "ddqn_kd_epochs", 6)
        kd_lr = getattr(config, "kd_lr", 2e-5)
        temperature = getattr(config, "kd_temperature", 4.0)
        kd_alpha = getattr(config, "kd_alpha", 0.5)
        kd_max_steps = None

    else:
        epochs = 3
        kd_lr = getattr(config, "kd_lr", 2e-5)
        temperature = getattr(config, "kd_temperature", 4.0)
        kd_alpha = getattr(config, "kd_alpha", 0.5)
        kd_max_steps = None

    if stage == "final":
        epochs = 999


    if config.task_type == "text_generation":
        kd_lr = getattr(config, "kd_lr", 2e-5)
        temperature = getattr(config, "kd_temperature", 4.0)
        kd_alpha = getattr(config, "kd_alpha", 0.5)
        kd_max_steps = getattr(config, "kd_max_steps", 2000)
        print(f"[KD] text_generation CONSERVATIVE MODE: lr={kd_lr} temp={temperature} alpha={kd_alpha} steps={kd_max_steps}", flush=True)
    else:
        kd_lr = getattr(config, "kd_lr", 2e-5)
        temperature = getattr(config, "kd_temperature", 10.0)
        kd_alpha = getattr(config, "kd_alpha", 0.5)
        kd_max_steps = getattr(config, "kd_max_steps", 2000)

    optimizer = torch.optim.AdamW(student.parameters(), lr=kd_lr)

    # warmup
    total_steps = kd_max_steps if kd_max_steps else len(train_loader) * epochs
    warmup_steps = min(1000, total_steps // 5)  # 更长 warmup

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    global_step = 0
    last_loss = 0.0
    loss_history = []

    print(f"[KD] stage={stage} epochs={epochs} kd_lr={kd_lr} temperature={temperature} kd_alpha={kd_alpha} kd_max_steps={kd_max_steps} warmup={warmup_steps}", flush=True)

    for ep in range(epochs):
        for step, batch in enumerate(train_loader):
            if kd_max_steps is not None and global_step >= kd_max_steps:
                break

            if global_step % 500 == 0:
                avg_loss = sum(loss_history[-100:]) / max(1, len(loss_history[-100:])) if loss_history else 0
                print(f"[KD] epoch={ep+1}/{epochs} global_step={global_step} recent_avg_loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e}", flush=True)

            def _move_to_device(x, dev):
                if torch.is_tensor(x):
                    return x.to(dev)
                if isinstance(x, dict):
                    return {kk: _move_to_device(vv, dev) for kk, vv in x.items()}
                if isinstance(x, (list, tuple)):
                    return type(x)(_move_to_device(vv, dev) for vv in x)
                return x

            batch = {k: _move_to_device(v, device) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)

            if config.task_type == "text_classification":
                with torch.no_grad():
                    t_out = teacher(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask", None))
                s_out = student(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    labels=batch["labels"],
                )
                ce = s_out.loss
                kl = _kd_kl_loss(s_out.logits, t_out.logits, temperature)
                loss = kd_alpha * kl + (1 - kd_alpha) * ce

            elif config.task_type == "qa":
                with torch.no_grad():
                    t_out = teacher(
                        input_ids=batch["input_ids"],
                        attention_mask=batch.get("attention_mask", None),
                        token_type_ids=batch.get("token_type_ids", None),
                    )
                s_out = student(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    token_type_ids=batch.get("token_type_ids", None),
                    start_positions=batch["start_positions"],
                    end_positions=batch["end_positions"],
                )
                ce = s_out.loss
                kl_s = _kd_kl_loss(s_out.start_logits, t_out.start_logits, temperature)
                kl_e = _kd_kl_loss(s_out.end_logits, t_out.end_logits, temperature)
                loss = kd_alpha * (kl_s + kl_e) + (1 - kd_alpha) * ce

            elif config.task_type == "text_generation":
                with torch.no_grad():
                    t_out = teacher(
                        input_ids=batch["input_ids"],
                        attention_mask=batch.get("attention_mask", None),
                        labels=batch["labels"],
                    )
                s_out = student(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    labels=batch["labels"],
                )

                ce = s_out.loss

                if kd_alpha > 0:
                    kl = _kd_kl_loss_seq2seq(s_out.logits, t_out.logits, batch["labels"], temperature)
                    loss = (1 - kd_alpha) * ce + kd_alpha * kl
                else:
                    loss = ce

            elif config.task_type == "code_generation":
                with torch.no_grad():
                    t_out = teacher(
                        input_ids=batch["input_ids"],
                        attention_mask=batch.get("attention_mask", None),
                        labels=batch["labels"],
                    )

                input_ids = batch.get("input_ids", None)
                if input_ids is None:
                    raise RuntimeError(f"Batch has no input_ids. keys={list(batch.keys())}")
                if input_ids.dtype != torch.long:
                    batch["input_ids"] = input_ids.long()

                s_out = student(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    labels=batch["labels"],
                )
                ce = s_out.loss

                if kd_alpha > 0:
                    kl = _kd_kl_loss_seq2seq(s_out.logits, t_out.logits, batch["labels"], temperature)
                    loss = (1 - kd_alpha) * ce + kd_alpha * kl
                else:
                    loss = ce

            else:
                raise ValueError(f"Unsupported task_type={config.task_type!r}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            optimizer.step()
            scheduler.step()

            last_loss = float(loss.item())
            loss_history.append(last_loss)
            global_step += 1

        if kd_max_steps is not None and global_step >= kd_max_steps:
            break

    avg_loss = sum(loss_history) / max(1, len(loss_history))
    print(f"[KD] finished: total_steps={global_step} last_loss={last_loss:.4f} avg_loss={avg_loss:.4f}", flush=True)

    tok = None
    if config.task_type in ("text_generation", "code_generation"):
        tok = _get_tokenizer_for_eval(config)

    eval_res = evaluate_student(student, eval_loader, config, tokenizer=tok)
    return {"metric": float(eval_res["metric"]), "last_loss": float(last_loss)}
