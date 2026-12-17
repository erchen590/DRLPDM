import json
import os
import pandas as pd

SRC_DIR = "data/squad"
SAVE_DIR = "data_prepared"
os.makedirs(SAVE_DIR, exist_ok=True)

def load_squad(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for article in raw["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                question = qa["question"]
                answers = qa.get("answers", [])
                if not answers:
                    continue
                answer_text = answers[0]["text"]
                rows.append({
                    "context": context,
                    "question": question,
                    "answer": answer_text,
                })

    df = pd.DataFrame(rows)
    return df

def convert():
    train_json = os.path.join(SRC_DIR, "train-v1.1.json")
    dev_json = os.path.join(SRC_DIR, "dev-v1.1.json")

    train_df = load_squad(train_json)
    dev_df = load_squad(dev_json)

    train_df.to_csv(os.path.join(SAVE_DIR, "squad_train.csv"), index=False)
    dev_df.to_csv(os.path.join(SAVE_DIR, "squad_val.csv"), index=False)

    print("SQuAD v1.1 转换完成：data_prepared/squad_train.csv, squad_val.csv")

if __name__ == "__main__":
    convert()
