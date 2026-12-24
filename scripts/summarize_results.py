"""Summarize experiment outputs into one comparison table.

Usage:
    python -m scripts.summarize_results --root outputs --out outputs/summary

Reads every run directory under --root that contains final_summary.json,
ddqn_best_rate.json, search_trace.json, or final_comparison.json, and writes
summary.csv + summary.md.
"""
import argparse
import csv
import json
from pathlib import Path

FIELDS = [
    "dir", "mode", "best_rate", "best_reward", "student_metric", "teacher_metric",
    "compression_ratio", "eval_time_student_s", "wall_time_h", "evals", "evals_to_95pct",
]


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _eval_at_fraction(trace, frac=0.95):
    rewards = [float(r.get("reward", 0.0)) for r in trace if r.get("reward") is not None]
    if not rewards:
        return None
    best = max(rewards)
    if best <= 0:
        return None
    target = best * frac
    cur = float("-inf")
    for i, r in enumerate(rewards, 1):
        cur = max(cur, r)
        if cur >= target:
            return i
    return len(rewards)


def collect(run_dir):
    fs = _read(run_dir / "final_summary.json") or {}
    dc = _read(run_dir / "final_comparison.json") or {}
    db = _read(run_dir / "ddqn_best_rate.json") or {}
    st = _read(run_dir / "search_trace.json") or {}

    if not any([fs, dc, db, st]):
        return None

    trace = st.get("trace") if isinstance(st, dict) else None
    teacher = dc.get("teacher") if isinstance(dc, dict) else None
    student = dc.get("student") if isinstance(dc, dict) else None
    best = st.get("best") if isinstance(st, dict) else None

    rate = fs.get("best_pruning_rate")
    if rate is None and isinstance(db, dict):
        rate = db.get("best_pruning_rate")
    if rate is None and isinstance(best, dict):
        rate = best.get("rate")

    reward = db.get("best_reward") if isinstance(db, dict) else None
    reward = fs.get("best_reward", reward)
    if reward is None and isinstance(best, dict):
        reward = best.get("reward")

    wall = fs.get("total_wall_time")
    if wall is None and isinstance(st, dict):
        wall = st.get("search_time_sec")

    mode = (
        fs.get("ablation_mode")
        or st.get("method")
        or dc.get("ablation_mode")
        or ""
    )
    return {
        "dir": str(run_dir),
        "mode": mode,
        "best_rate": rate,
        "best_reward": reward,
        "student_metric": fs.get("final_val_metric",
                                 (student or {}).get("metric") if isinstance(student, dict) else None),
        "teacher_metric": (teacher or {}).get("metric") if isinstance(teacher, dict) else None,
        "compression_ratio": dc.get("compression_ratio") if isinstance(dc, dict) else None,
        "eval_time_student_s": (student or {}).get("eval_time") if isinstance(student, dict) else None,
        "wall_time_h": round(wall / 3600.0, 2) if isinstance(wall, (int, float)) and wall is not None else None,
        "evals": len(trace) if trace else (st.get("budget") if isinstance(st, dict) else None),
        "evals_to_95pct": _eval_at_fraction(trace) if trace else None,
    }


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1000 else f"{v:.2f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--out", default="outputs/summary")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise SystemExit(f"root not found: {root}")

    rows = []
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        if d.name == "final_student_model":
            continue
        row = collect(d)
        if row is not None:
            rows.append(row)

    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    out_dir.with_suffix(".csv").parent.mkdir(parents=True, exist_ok=True)
    with open(str(out_dir) + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in FIELDS})

    header = "| " + " | ".join(FIELDS) + " |"
    sep = "|" + "|".join(["---"] * len(FIELDS)) + "|"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(k)) for k in FIELDS) + " |")
    Path(str(out_dir) + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"collected {len(rows)} runs -> {args.out}.csv / .md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
