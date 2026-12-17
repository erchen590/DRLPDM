import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.getenv("RLDPD_MODEL_ROOT", ROOT_DIR / "local_models"))
OUTPUT_ROOT = Path(os.getenv("RLDPD_OUTPUT_ROOT", ROOT_DIR / "outputs"))


class LlamaRLConfig:
    teacher_model_name = str(MODEL_ROOT / "llama3_8b")
    student_model_name = str(MODEL_ROOT / "llama3_1b")
    data_path = str(ROOT_DIR / "data" / "wiki" / "train.txt")

    output_root = str(OUTPUT_ROOT)
    experiment_name = os.getenv("RLDPD_LLAMA_EXPERIMENT", "alpha09_beta01")
    output_dir = str(Path(output_root) / experiment_name)

    device = "cuda"
    batch_size = 1
    max_length = 512

    candidate_rates = [0.3, 0.4, 0.5, 0.6]
    mab_iters = 1

    ddqn_steps = 40
    baseline_metric = 0.15
    ddqn_delta = 0.02

    lr = 5e-7
    grad_clip = 0.5
    temperature = 8
    kd_alpha = 0.1
    kd_steps = 30

    alpha = 0.9
    beta = 0.1
