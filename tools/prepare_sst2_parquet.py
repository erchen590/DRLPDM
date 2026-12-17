import os
import pandas as pd

SRC_DIR = "data/sst2_local"
SAVE_DIR = "data_prepared"
os.makedirs(SAVE_DIR, exist_ok=True)

def convert():
    train_parquet = os.path.join(SRC_DIR, "train-00000-of-00001.parquet")
    val_parquet = os.path.join(SRC_DIR, "validation-00000-of-00001.parquet")

    if not os.path.isfile(train_parquet):
        raise FileNotFoundError(f"找不到 {train_parquet}")
    if not os.path.isfile(val_parquet):
        raise FileNotFoundError(f"找不到 {val_parquet}")

    train_df = pd.read_parquet(train_parquet)
    val_df = pd.read_parquet(val_parquet)

    # HF 的 SST-2 一般就是 sentence / label 两列
    train_df = train_df[["sentence", "label"]]
    val_df = val_df[["sentence", "label"]]

    train_out = os.path.join(SAVE_DIR, "sst2_train.csv")
    val_out = os.path.join(SAVE_DIR, "sst2_val.csv")

    train_df.to_csv(train_out, index=False)
    val_df.to_csv(val_out, index=False)

    print("SST-2(parquet) 转换完成：")
    print("  ", train_out)
    print("  ", val_out)

if __name__ == "__main__":
    convert()
