from typing import Dict, List, Literal

import numpy as np
from sklearn.metrics import f1_score

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    from bert_score import score as bertscore_fn
except ImportError:
    bertscore_fn = None


def accuracy(preds: List[int], labels: List[int]) -> float:
    preds = np.array(preds)
    labels = np.array(labels)
    return (preds == labels).mean().item()


def macro_f1(preds: List[int], labels: List[int]) -> float:
    return f1_score(labels, preds, average="macro")


def select_cls_metric(task_subtype: str):
    """
    balanced_cls -> accuracy
    imbalanced_cls -> macro_f1
    """
    if task_subtype == "balanced_cls":
        return accuracy
    elif task_subtype == "imbalanced_cls":
        return macro_f1
    else:
        return accuracy


# 文本生成任务指标：ROUGE-L / BERTScore
# preds / labels: List[str]

def _require_lib(name: str, module):
    if module is None:
        raise ImportError(
            f"{name} is required for this metric but is not installed. "
            f"Please install it, e.g. `pip install {name}`."
        )


def rouge_l_score(preds: List[str], refs: List[str]) -> float:
    """
    基于 rouge_score 库的 ROUGE-L F1 平均值。
    """
    _require_lib("rouge-score", rouge_scorer)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for p, r in zip(preds, refs):
        s = scorer.score(r, p)["rougeL"]  # (target, prediction)
        scores.append(s.fmeasure)
    if not scores:
        return 0.0
    return float(np.mean(scores))


def bertscore_f1(preds: List[str], refs: List[str], lang: str = "en") -> float:
    """Mean BERTScore F1 computed with the bert-score package."""
    _require_lib("bert-score", bertscore_fn)

    if len(preds) == 0:
        return 0.0

    P, R, F1 = bertscore_fn(preds, refs, lang=lang, verbose=False)
    return float(F1.mean().item())


# QA 任务指标：简单 token-level F1（抽取式问答）
# preds / labels: List[str]，例如预测答案文本和标准答案文本

def qa_f1_token_level(preds: List[str], refs: List[str]) -> float:
    """
    简单实现：按空格切分 token，计算 per-sample F1，再取平均。
    用于抽取式问答/短答案。
    """
    if len(preds) == 0:
        return 0.0

    def f1_single(p: str, r: str) -> float:
        p_tokens = p.strip().split()
        r_tokens = r.strip().split()
        if len(p_tokens) == 0 and len(r_tokens) == 0:
            return 1.0
        if len(p_tokens) == 0 or len(r_tokens) == 0:
            return 0.0
        common = set(p_tokens) & set(r_tokens)
        if not common:
            return 0.0
        prec = len(common) / len(p_tokens)
        rec = len(common) / len(r_tokens)
        if prec + rec == 0:
            return 0.0
        return 2 * prec * rec / (prec + rec)

    scores = [f1_single(p, r) for p, r in zip(preds, refs)]
    return float(np.mean(scores))


# preds / labels: List[str] (代码字符串)

def simple_bleu(preds, refs, max_n=4):
    """
    Lightweight BLEU-4 implementation.
    - If nltk is available, use nltk's corpus_bleu.
    - Otherwise, use a pure-python BLEU with add-epsilon smoothing.
    preds: List[str]
    refs:  List[str]
    returns: float in [0, 100] (same scale as many BLEU reports)
    """
    # Try nltk first (if installed)
    try:
        import nltk
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

        smoothie = SmoothingFunction().method1
        hyp = [p.split() for p in preds]
        ref = [[r.split()] for r in refs]
        score = corpus_bleu(ref, hyp, smoothing_function=smoothie)
        return float(score * 100.0)
    except Exception:
        pass

    # Pure python fallback
    import math
    from collections import Counter

    def ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    def bleu_single(hyp_tokens, ref_tokens):
        # brevity penalty
        hyp_len = len(hyp_tokens)
        ref_len = len(ref_tokens)
        if hyp_len == 0:
            return 0.0
        bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - float(ref_len) / float(hyp_len))

        # modified n-gram precision with epsilon smoothing
        eps = 1e-9
        log_p_sum = 0.0
        for n in range(1, max_n+1):
            hyp_ngrams = Counter(ngrams(hyp_tokens, n))
            ref_ngrams = Counter(ngrams(ref_tokens, n))
            if not hyp_ngrams:
                log_p_sum += math.log(eps)
                continue
            overlap = 0
            total = 0
            for ng, c in hyp_ngrams.items():
                total += c
                overlap += min(c, ref_ngrams.get(ng, 0))
            p_n = (overlap + eps) / (total + eps)
            log_p_sum += math.log(p_n)

        geo_mean = math.exp(log_p_sum / max_n)
        return bp * geo_mean

    scores = []
    for p, r in zip(preds, refs):
        hyp_tokens = p.split()
        ref_tokens = r.split()
        scores.append(bleu_single(hyp_tokens, ref_tokens))

    return float(sum(scores) / max(1, len(scores)) * 100.0)


def codebleu_placeholder(preds: List[str], refs: List[str]) -> float:
    """CodeBLEU is not implemented in this repository."""
    raise NotImplementedError(
        "CodeBLEU is not implemented in this repo. "
        "Integrate the official CodeBLEU implementation for CodeBLEU evaluation."
    )


# 总入口：根据 task_type / task_subtype 选择指标

def compute_task_metric(
    task_type: Literal["text_classification", "text_generation", "qa", "code_generation"],
    task_subtype: str,
    preds,
    labels
) -> float:
    """Dispatch to the metric for the requested task type."""
    if task_type == "text_classification":
        metric_fn = select_cls_metric(task_subtype)
        return float(metric_fn(preds, labels))

    if task_type == "text_generation":
        if task_subtype in ["summarization", "report"]:
            # 摘要/报告：ROUGE-L
            return rouge_l_score(preds, labels)
        elif task_subtype in ["dialogue", "chat"]:
            # 开放域对话：BERTScore
            return bertscore_f1(preds, labels)
        else:
            return rouge_l_score(preds, labels)

    if task_type == "qa":
        return qa_f1_token_level(preds, labels)

    if task_type == "code_generation":
        # - similarity / code_similarity -> simple BLEU
        if task_subtype in ["similarity", "code_similarity"]:
            return simple_bleu(preds, labels)
        elif task_subtype in ["functional", "pass_at_1"]:
            raise NotImplementedError(
                "Pass@1 for code_generation requires executing test cases "
                "and is not implemented inside this metrics module."
            )
        else:
            return simple_bleu(preds, labels)

    raise NotImplementedError(f"Metric for task_type={task_type} not implemented yet.")


def teacher_metric_cached(config, compute_fn, logger=None):
    """Return the teacher metric, computing it at most once per task.

    compute_fn() must return a dict with a "metric" key (and optionally "eval_time").
    The result is cached under config.cache_dir so repeated runs do not re-evaluate
    the teacher on the full validation set.
    """
    import json as _json
    from pathlib import Path as _Path

    forced = getattr(config, "teacher_metric_override", 0.0) or 0.0
    if float(forced) > 0:
        if logger is not None:
            logger.info(f"Teacher metric overridden by config: {float(forced):.4f}")
        return {"metric": float(forced), "eval_time": 0.0}

    cache_dir = _Path(getattr(config, "cache_dir", "."))
    cache_path = cache_dir / f"teacher_metric_{getattr(config, 'task_name', 'task')}.json"
    if cache_path.exists():
        try:
            data = _json.loads(cache_path.read_text(encoding="utf-8"))
            if logger is not None:
                logger.info(
                    f"Teacher metric loaded from cache {cache_path}: {data.get('metric'):.4f}"
                )
            return {"metric": float(data["metric"]), "eval_time": float(data.get("eval_time", 0.0))}
        except Exception:
            pass

    res = compute_fn()
    metric = float(res["metric"])
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            _json.dumps({"metric": metric, "eval_time": float(res.get("eval_time", 0.0))}, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    if logger is not None:
        logger.info(f"Teacher metric computed and cached at {cache_path}: {metric:.4f}")
    return {"metric": metric, "eval_time": float(res.get("eval_time", 0.0))}
