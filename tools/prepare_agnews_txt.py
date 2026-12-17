import os
import pandas as pd

SRC_DIR = "data/agnews"
SAVE_DIR = "data_prepared"
os.makedirs(SAVE_DIR, exist_ok=True)

def load_ag(path):
    """Load a headerless label,title,description file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 {path}")

    # header=None 表示第一行也是数据
    try:
        df = pd.read_csv(path, header=None)
    except Exception:
        df = pd.read_csv(path, header=None, sep="\t")

    if df.shape[1] < 3:
        raise ValueError(f"{path} 列数太少，期望 >=3 列，实际 {df.shape[1]}")

    # 第 0 列: label (1~4)
    # 第 1 列: title
    # 第 2 列: description
    labels = df.iloc[:, 0].astype(int) - 1        # 变成 0~3
    title = df.iloc[:, 1].astype(str)
    desc = df.iloc[:, 2].astype(str)

    text = title + " " + desc

    out = pd.DataFrame({"text": text, "label": labels})
    return out

def convert():
    train_txt = os.path.join(SRC_DIR, "train.txt")
    test_txt = os.path.join(SRC_DIR, "test.txt")

    train_df = load_ag(train_txt)
    test_df = load_ag(test_txt)

    train_df.to_csv(os.path.join(SAVE_DIR, "agnews_train.csv"), index=False)
    test_df.to_csv(os.path.join(SAVE_DIR, "agnews_val.csv"), index=False)

    print("AGNews 转换完成：data_prepared/agnews_train.csv, agnews_val.csv")

if __name__ == "__main__":
    convert()
