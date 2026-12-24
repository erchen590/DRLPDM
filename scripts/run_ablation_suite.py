import os
import json
import subprocess
from datetime import datetime
from pathlib import Path


EXPERIMENTS = [
    {"task": "xsum", "ablation": "none",        "tag": "XSUM-FULL"},
    {"task": "xsum", "ablation": "fixed_0_5",   "tag": "XSUM-FIXED0.5"},
    {"task": "xsum", "ablation": "mab_only",    "tag": "XSUM-MABONLY"},
    {"task": "xsum", "ablation": "ddqn_only",   "tag": "XSUM-DDQNONLY"},
    {"task": "xsum", "ablation": "beta0",       "tag": "XSUM-BETA0"},
    {"task": "xsum", "ablation": "no_baseline", "tag": "XSUM-NOBASE"},
]


def run_cmd(cmd, env=None):
    print(f"\nRunning: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    repo_root = Path(__file__).resolve().parents[1]  # .../RL
    base_outputs = repo_root / "outputs"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = base_outputs / f"ablation_suite_{stamp}"
    suite_dir.mkdir(parents=True, exist_ok=True)

    print("====================================================")
    print("RL-DPD Ablation Suite")
    print(f"Suite output dir: {suite_dir}")
    print("====================================================")

    all_rows = []

    for exp in EXPERIMENTS:
        task = exp["task"]
        ablation = exp["ablation"]
        tag = exp["tag"]

        # 每个实验单独一个目录
        exp_out = suite_dir / f"{task}__{ablation}"
        exp_out.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["RLDPD_TASK_NAME"] = task
        env["RLDPD_ABLATION_MODE"] = ablation
        env["RLDPD_OUTPUT_DIR"] = str(exp_out)
        env["RLDPD_LIGHT_BUDGET"] = "0"

        print("\n====================================================")
        print(f"Experiment: {tag}")
        print(f"   task={task}, ablation={ablation}")
        print(f"   output={exp_out}")
        print("====================================================")

        run_cmd(["python", "-m", "scripts.run_full_rl_dpd"], env=env)

        # 2) 跑对比（会生成 final_comparison.json/txt）
        run_cmd(["python", "-m", "scripts.compare_results"], env=env)

        # 3) 收集结果
        cmp_path = exp_out / "final_comparison.json"
        if not cmp_path.exists():
            print(f"Missing {cmp_path}; skip collecting.")
            continue

        cmp = read_json(cmp_path)

        row = {
            "tag": tag,
            "task_name": cmp.get("task_name", task),
            "task_type": cmp.get("task_type", ""),
            "ablation_mode": cmp.get("ablation_mode", ablation),
            "eval_subset_size": cmp.get("eval_subset_size", None),

            "teacher_metric": cmp["teacher"]["metric"],
            "student_metric": cmp["student"]["metric"],
            "metric_drop": cmp.get("metric_drop", cmp["teacher"]["metric"] - cmp["student"]["metric"]),

            "teacher_params": cmp["teacher"]["params"],
            "student_params": cmp["student"]["params"],
            "compression_ratio": cmp.get("compression_ratio", cmp["teacher"]["params"] / max(1, cmp["student"]["params"])),
            "params_removed_percent": cmp.get("params_removed_percent", None),

            "teacher_eval_time": cmp["teacher"]["eval_time"],
            "student_eval_time": cmp["student"]["eval_time"],

            "output_dir": str(exp_out),
        }
        all_rows.append(row)

        print(f"Collected: {tag} | student_metric={row['student_metric']:.4f} | compression={row['compression_ratio']:.2f}x")

    summary_json = suite_dir / "ablation_summary.json"
    summary_csv = suite_dir / "ablation_summary.csv"

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2, ensure_ascii=False)

    # 简单 CSV（不依赖 pandas）
    if all_rows:
        cols = list(all_rows[0].keys())
        with open(summary_csv, "w", encoding="utf-8") as f:
            f.write(",".join(cols) + "\n")
            for r in all_rows:
                f.write(",".join(str(r.get(c, "")).replace(",", " ") for c in cols) + "\n")

    print("\n====================================================")
    print("Ablation suite finished.")
    print(f"Summary JSON: {summary_json}")
    print(f"Summary CSV : {summary_csv}")
    print("====================================================")


if __name__ == "__main__":
    main()
