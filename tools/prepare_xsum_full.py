import pandas as pd
import os

SAVE = "data_prepared"
os.makedirs(SAVE, exist_ok=True)

def convert():
    train = pd.read_csv("data/xsum/xsum_train.csv")
    val = pd.read_csv("data/xsum/xsum_validation.csv")

    # Kaggle xsumdataset 字段：document, summary
    train = train.rename(columns={"document": "input", "summary": "target"})
    val = val.rename(columns={"document": "input", "summary": "target"})

    train.to_csv(f"{SAVE}/xsum_train.csv", index=False)
    val.to_csv(f"{SAVE}/xsum_val.csv", index=False)

    print("xsumdataset 转换完成：xsum_train.csv, xsum_val.csv")

if __name__ == "__main__":
    convert()
