import os
import pandas as pd

BASE = "data/imdb"
SAVE = "data_prepared"
os.makedirs(SAVE, exist_ok=True)


def find_imdb_root(base_dir: str) -> str:
    """Locate the IMDb root containing train/pos and train/neg directories."""
    for root, dirs, files in os.walk(base_dir):
        if "train" in dirs and "test" in dirs:
            train_pos = os.path.join(root, "train", "pos")
            train_neg = os.path.join(root, "train", "neg")
            if os.path.isdir(train_pos) and os.path.isdir(train_neg):
                print(f"[IMDB] detected root: {root}")
                return root
    raise FileNotFoundError(
        f"Cannot find IMDB train/pos, train/neg under {base_dir}. "
        f"请确认压缩包是否完整解压。"
    )


def load_split(root, split):
    data = []
    for label_name, lab_id in [("pos", 1), ("neg", 0)]:
        folder = os.path.join(root, split, label_name)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        for filename in os.listdir(folder):
            if filename.endswith(".txt"):
                path = os.path.join(folder, filename)
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                data.append([text, lab_id])
    return pd.DataFrame(data, columns=["text", "label"])


def convert():
    root = find_imdb_root(BASE)

    train_df = load_split(root, "train")
    test_df = load_split(root, "test")

    train_df.to_csv(os.path.join(SAVE, "imdb_train.csv"), index=False)
    test_df.to_csv(os.path.join(SAVE, "imdb_val.csv"), index=False)

    print("IMDb 转换完成：data_prepared/imdb_train.csv, imdb_val.csv")


if __name__ == "__main__":
    convert()
