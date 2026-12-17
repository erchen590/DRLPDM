
from pathlib import Path

# 工程根目录 = RL 这一层
ROOT = Path(__file__).resolve().parents[1]
DATA_PREP = ROOT / "data_prepared"

TASKS = {

    # 1.1 SST-2  (来自 data/sst2_local 的 parquet)
    "sst2": {
        "task_type": "text_classification",
        "task_subtype": "balanced_cls",
        "train": str(DATA_PREP / "sst2_train.csv"),
        "val": str(DATA_PREP / "sst2_val.csv"),
        "text_col": "sentence",
        "label_col": "label",
        "num_labels": 2,
    },

    # 1.2 AG News (tools/prepare_agnews.py 生成)
    "agnews": {
        "task_type": "text_classification",
        "task_subtype": "balanced_cls",
        "train": str(DATA_PREP / "agnews_train.csv"),
        "val": str(DATA_PREP / "agnews_val.csv"),
        "text_col": "text",
        "label_col": "label",
        "num_labels": 4,
    },

    # 1.3 IMDb (tools/prepare_imdb.py 生成)
    "imdb": {
        "task_type": "text_classification",
        "task_subtype": "balanced_cls",
        "train": str(DATA_PREP / "imdb_train.csv"),
        "val": str(DATA_PREP / "imdb_val.csv"),
        "text_col": "text",
        "label_col": "label",
        "num_labels": 2,
    },


    "squad": {
        "task_type": "qa",
        "train": str(DATA_PREP / "squad_train.csv"),
        "val": str(DATA_PREP / "squad_val.csv"),
        "context_col": "context",
        "question_col": "question",
        "answer_col": "answer",
    },


    "xsum": {
        "task_type": "text_generation",
        "train": str(DATA_PREP / "xsum_train.csv"),
        "val": str(DATA_PREP / "xsum_val.csv"),
        "input_col": "input",
        "target_col": "target",
    },


    "codexglue": {
        "task_type": "code_generation",
        "train": str(DATA_PREP / "codexglue_train.csv"),
        "val": str(DATA_PREP / "codexglue_val.csv"),
        "nl_col": "nl",
        "code_col": "code",
    },
}
