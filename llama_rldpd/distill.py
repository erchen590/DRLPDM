import torch
import torch.nn.functional as F


def safe_tensor_check(x, name):
    """
    检查tensor是否存在nan/inf
    """
    if torch.isnan(x).any():
        print(f"[WARNING] {name} contains NaN")

    if torch.isinf(x).any():
        print(f"[WARNING] {name} contains Inf")


def kd_train(
        teacher,
        student,
        loader,
        cfg,
        steps=None
):
    """
    Stable Knowledge Distillation for LLaMA.

    Loss:

        L = 0.9 * CE + 0.1 * KD

    KD:
        KL(student || teacher)

    """

    if steps is None:
        steps = cfg.kd_steps


    student.train()
    teacher.eval()

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-5,
        weight_decay=0.01
    )


    last_loss = None


    for step, batch in enumerate(loader):

        if step >= steps:
            break


        ids = batch["input_ids"].to(
            student.device
        )

        labels = batch["labels"].to(
            student.device
        )


        optimizer.zero_grad()


        # Teacher forward

        with torch.no_grad():

            teacher_out = teacher(
                input_ids=ids
            )

            teacher_logits = (
                teacher_out.logits
                .float()
            )


        # 防止8bit teacher异常值
        teacher_logits = torch.clamp(
            teacher_logits,
            min=-50,
            max=50
        )


        safe_tensor_check(
            teacher_logits,
            "teacher_logits"
        )


        # Student forward

        student_out = student(
            input_ids=ids,
            labels=labels
        )


        student_logits = (
            student_out.logits
            .float()
        )


        student_logits = torch.clamp(
            student_logits,
            min=-50,
            max=50
        )


        safe_tensor_check(
            student_logits,
            "student_logits"
        )


        # CE loss

        ce_loss = student_out.loss


        if (
            torch.isnan(ce_loss)
            or torch.isinf(ce_loss)
        ):

            print(
                "[WARNING] CE loss invalid, skip batch"
            )

            continue


        # Token-level KD

        # [B,T,V]
        B,T,V = student_logits.shape


        # shift:
        # causal LM预测下一个token

        s_logits = student_logits[:, :-1, :]
        t_logits = teacher_logits[:, :-1, :]


        s_logits = s_logits.reshape(
            -1,
            V
        )

        t_logits = t_logits.reshape(
            -1,
            V
        )


        temperature = cfg.temperature


        student_log_prob = F.log_softmax(
            s_logits / temperature,
            dim=-1
        )


        teacher_prob = F.softmax(
            t_logits / temperature,
            dim=-1
        )


        kd_loss = F.kl_div(
            student_log_prob,
            teacher_prob,
            reduction="batchmean"
        )


        # 温度平方缩放
        kd_loss = (
            kd_loss *
            temperature *
            temperature
        )


        if (
            torch.isnan(kd_loss)
            or torch.isinf(kd_loss)
        ):

            print(
                "[WARNING] KD loss invalid, set zero"
            )

            kd_loss = torch.tensor(
                0.0,
                device=student.device
            )


        # Final loss

        loss = (
            0.9 * ce_loss
            +
            0.1 * kd_loss
        )


        if (
            torch.isnan(loss)
            or torch.isinf(loss)
        ):

            print(
                "[WARNING] Total loss invalid, skip"
            )

            continue

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            max_norm=getattr(
                cfg,
                "grad_clip",
                0.5
            )
        )

        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            print(
                "[WARNING] gradient invalid, skip update"
            )

            optimizer.zero_grad()

            continue

        optimizer.step()

        last_loss = loss.item()

        if step % 5 == 0:

            print(
                f"[KD] step={step} "
                f"total={loss.item():.4f} "
                f"ce={ce_loss.item():.4f} "
                f"kd={kd_loss.item():.4f}"
            )


    if last_loss is None:
        last_loss = 0.0


    return last_loss