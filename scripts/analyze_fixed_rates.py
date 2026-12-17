import os
import glob
import json
from collections import defaultdict

import pandas as pd

from configs.config import RLDPDConfig


def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def main():
    config = RLDPDConfig()
    out_dir = config.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # 1) 找所有 fixed_rates CSV
    pattern = os.path.join(out_dir, "fixed_rates_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")

    # 2) 读入并合并
    dfs = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
            df["__file__"] = os.path.basename(fp)
            dfs.append(df)
        except Exception as e:
            print(f"[WARN] Failed to read {fp}: {e}")

    if not dfs:
        raise RuntimeError("No readable CSV files found.")

    all_df = pd.concat(dfs, ignore_index=True)

    # 3) 尽量规范列名（不同版本脚本可能列不一致）
    if "rate" not in all_df.columns:
        raise KeyError("CSV must contain column 'rate'.")

    # 常用列：metric/reward/compression_ratio/distill_time_s/run_id/seed
    if "run_id" not in all_df.columns:
        all_df["run_id"] = None
    if "seed" not in all_df.columns:
        all_df["seed"] = None

    for col in ["rate", "metric", "reward", "compression_ratio", "distill_time_s", "last_loss"]:
        if col in all_df.columns:
            all_df[col] = all_df[col].apply(_safe_float)

    # 5) 聚合：按 rate 计算 mean/std
    agg_cols = [c for c in ["metric", "reward", "compression_ratio", "distill_time_s"] if c in all_df.columns]
    if not agg_cols:
        raise KeyError("No aggregatable numeric columns found (expected metric/reward/compression_ratio/distill_time_s).")

    summary = (
        all_df.groupby("rate")[agg_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # 扁平化列名
    summary.columns = ["rate"] + [f"{c}_{stat}" for c, stat in summary.columns.tolist()[1:]]
    summary = summary.sort_values("rate").reset_index(drop=True)

    # 6) 保存输出
    out_all = os.path.join(out_dir, "fixed_rates_aggregate_all.csv")
    out_sum_csv = os.path.join(out_dir, "fixed_rates_summary_by_rate.csv")
    out_sum_json = os.path.join(out_dir, "fixed_rates_summary_by_rate.json")

    all_df.to_csv(out_all, index=False)
    summary.to_csv(out_sum_csv, index=False)

    payload = {
        "task_name": config.task_name,
        "output_dir": out_dir,
        "input_files": [os.path.basename(x) for x in files],
        "aggregated_columns": agg_cols,
        "summary_by_rate": summary.to_dict(orient="records"),
    }
    with open(out_sum_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote: {out_all}")
    print(f"[OK] Wrote: {out_sum_csv}")
    print(f"[OK] Wrote: {out_sum_json}")

    # 7) 控制台打印一个简短表
    show_cols = ["rate"]
    for base in ["metric", "reward", "compression_ratio", "distill_time_s"]:
        if f"{base}_mean" in summary.columns:
            show_cols += [f"{base}_mean", f"{base}_std"]
    print("\n=== Summary (mean ± std) ===")
    print(summary[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
