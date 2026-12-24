from dataclasses import dataclass, field
from typing import List, Literal, Optional

import os
from pathlib import Path

from .task_registry import TASKS

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.getenv("RLDPD_MODEL_ROOT", ROOT_DIR / "local_models"))
OUTPUT_ROOT = Path(os.getenv("RLDPD_OUTPUT_ROOT", ROOT_DIR / "outputs"))
CACHE_ROOT = Path(os.getenv("RLDPD_CACHE_ROOT", ROOT_DIR / "hf_cache"))

TaskType = Literal[
    "text_classification",
    "text_generation",
    "qa",
    "code_generation",
]

AblationMode = Literal[
    "none",         # 正常全流程
    "fixed_0_5",     # 固定剪枝率 0.5（不跑RL）
    "mab_only",
    "ddqn_only",
    "beta0",         # reward 去掉压缩项（beta_comp=0）
    "no_baseline",   # perf_term 不做baseline归一化
]


@dataclass
class RLDPDConfig:
    teacher_model_name: str = str(MODEL_ROOT / "bart_large_xsum")
    student_model_name: str = str(MODEL_ROOT / "bart_base")
    teacher_ckpt: str = ""

    output_dir: str = str(OUTPUT_ROOT / "RL-baseline05")

    cache_dir: str = str(CACHE_ROOT)

    task_name: str = "xsum"

    task_type: TaskType = "text_generation"
    task_subtype: str = "abstractive_summarization"

    train_file: str = ""
    val_file: str = ""

    text_column: Optional[str] = None
    text_b_column: Optional[str] = None
    label_column: Optional[str] = None
    num_labels: int = 2  # AGNEWS为4

    context_column: Optional[str] = None
    question_column: Optional[str] = None
    answer_column: Optional[str] = None

    input_column: Optional[str] = None
    target_column: Optional[str] = None

    nl_column: Optional[str] = None
    code_column: Optional[str] = None


    max_length: int = 512
    batch_size: int = 2
    eval_subset_size: int = 800
    score_subset_size: int = 0
    teacher_metric_override: float = 0.0
    max_target_length: int = 64
    max_output_length: int = 128  # 生成最大长度
    num_beams: int = 4  # beam search
    early_stopping: bool = True

    gen_max_new_tokens: int = 64
    gen_min_new_tokens: int = 10
    gen_num_beams: int = 4

    final_kd_max_steps: int = 2000
    final_kd_lr: float = 2e-5
    final_kd_alpha: float = 0.5
    final_kd_temperature: float = 4.0

    kd_alpha: float = 0.5
    kd_lr: float = 2e-5
    kd_temperature: float = 10.0
    mab_kd_epochs: int = 5
    ddqn_kd_epochs: int = 5
    final_kd_epochs: int = 1
    kd_hidden_mse_weight: float = 0.00
    kd_max_steps: int = 2000


    mab_candidate_pruning_rates: List[float] = field(
        default_factory=lambda: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    )
    mab_top_k: int = 3
    mab_max_iters: int = 15

    ddqn_max_steps: int = 80
    ddqn_gamma: float = 0.99
    ddqn_lr: float = 1e-3
    ddqn_batch_size: int = 32
    ddqn_buffer_size: int = 5000
    ddqn_target_update_freq: int = 20

    ddqn_epsilon_start: float = 1.0
    ddqn_epsilon_end: float = 0.2
    ddqn_epsilon_decay_steps: int = 400

    ddqn_local_radius: float = 0.05
    ddqn_min_pruning: float = 0.15
    ddqn_max_pruning: float = 0.85

    base_step: float = 0.02
    time_factor: float = 2.0
    region_sensitivity: float = 1.5

    alpha_perf: float = 0.8
    beta_comp: float = 0.2


    device: str = "cuda"
    fixed_runs: int = 3
    base_seed: int = 42
    # Random seed for the whole pipeline (MAB/DDQN/final distillation).
    # Overridable with RLDPD_SEED so that ablation variants can be
    # compared at identical random conditions.
    seed: int = 42

    baseline_mode: str = "task_default"
    qa_baseline_ratio: float = 0.2
    gen_fixed_baseline: float = 0.1

    reward_use_baseline_norm: bool = True

    ablation_mode: AblationMode = "none"
    fixed_pruning_rate: float = 0.5
    light_budget: bool = True

    def __post_init__(self):
        """Apply environment overrides, task selection, and ablation defaults."""
        task_env = os.getenv("RLDPD_TASK_NAME")
        if task_env:
            self.task_name = task_env

        abl_env = os.getenv("RLDPD_ABLATION_MODE")
        if abl_env:
            self.ablation_mode = abl_env  # type: ignore

        out_env = os.getenv("RLDPD_OUTPUT_DIR")
        if out_env:
            self.output_dir = out_env

        teacher_env = os.getenv("RLDPD_TEACHER_MODEL")
        if teacher_env:
            self.teacher_model_name = teacher_env

        student_env = os.getenv("RLDPD_STUDENT_MODEL")
        if student_env:
            self.student_model_name = student_env

        ckpt_env = os.getenv("RLDPD_TEACHER_CKPT")
        if ckpt_env:
            self.teacher_ckpt = ckpt_env

        cache_env = os.getenv("RLDPD_CACHE_DIR")
        if cache_env:
            self.cache_dir = cache_env

        tm_env = os.getenv("RLDPD_TEACHER_METRIC")
        if tm_env is not None and tm_env.strip() != "":
            self.teacher_metric_override = float(tm_env.strip())

        score_env = os.getenv("RLDPD_SCORE_SUBSET_SIZE")
        if score_env is not None and score_env.strip() != "":
            self.score_subset_size = int(score_env.strip())

        seed_env = os.getenv("RLDPD_SEED")
        if seed_env is not None and seed_env.strip() != "":
            self.seed = int(seed_env.strip())
            self.base_seed = self.seed

        budget_env = {
            "RLDPD_MAB_MAX_ITERS": ("mab_max_iters", int),
            "RLDPD_MAB_TOP_K": ("mab_top_k", int),
            "RLDPD_DDQN_MAX_STEPS": ("ddqn_max_steps", int),
            "RLDPD_DDQN_MIN": ("ddqn_min_pruning", float),
            "RLDPD_DDQN_MAX": ("ddqn_max_pruning", float),
        }
        for env_name, (attr, caster) in budget_env.items():
            raw = os.getenv(env_name)
            if raw is not None and raw.strip() != "":
                setattr(self, attr, caster(raw.strip()))

        light_env = os.getenv("RLDPD_LIGHT_BUDGET")
        if light_env is not None:
            self.light_budget = light_env.strip() in ("1", "true", "True", "yes", "on")

        self.apply_task()

        self.apply_ablation_defaults()

        # Overrides applied AFTER the ablation defaults, so they always win.
        post_env = {
            "RLDPD_MAB_MAX_ITERS": ("mab_max_iters", int),
            "RLDPD_MAB_TOP_K": ("mab_top_k", int),
            "RLDPD_DDQN_MAX_STEPS": ("ddqn_max_steps", int),
            "RLDPD_MAB_KD_EPOCHS": ("mab_kd_epochs", int),
            "RLDPD_DDQN_KD_EPOCHS": ("ddqn_kd_epochs", int),
            "RLDPD_EVAL_SUBSET_SIZE": ("eval_subset_size", int),
            "RLDPD_FINAL_KD_EPOCHS": ("final_kd_epochs", int),
        }
        for env_name, (attr, caster) in post_env.items():
            raw = os.getenv(env_name)
            if raw is not None and raw.strip() != "":
                setattr(self, attr, caster(raw.strip()))

        # DDQN-only spends the whole search budget on a single DDQN agent:
        # budget = mab_max_iters + mab_top_k * ddqn_max_steps.
        # This must be recomputed AFTER the env overrides above, otherwise
        # RLDPD_DDQN_MAX_STEPS (=15) would shrink the DDQN-only budget to 15
        # evaluations while the other search strategies get 60.
        if self.ablation_mode == "ddqn_only":
            self.ddqn_max_steps = self.mab_max_iters + self.mab_top_k * self.ddqn_max_steps

        baseline_student_env = os.getenv("RLDPD_BASELINE_STUDENT_SAME_AS_TEACHER")
        if baseline_student_env and baseline_student_env.strip() == "1":
            self.student_model_name = self.teacher_model_name

    def apply_ablation_defaults(self):
        """Apply lightweight budgets and reward flags for the selected ablation mode."""
        if self.ablation_mode == "none":
            if os.getenv("RLDPD_FORCE_LIGHT", "0").strip() != "1":
                return

        if self.ablation_mode == "ddqn_only":
            if self.light_budget:
                self.eval_subset_size = min(self.eval_subset_size, 200)
                self.mab_max_iters = min(self.mab_max_iters, 7)
                self.mab_top_k = min(self.mab_top_k, 2)
                self.ddqn_max_steps = min(self.ddqn_max_steps, 30)

                self.mab_kd_epochs = min(self.mab_kd_epochs, 2)
                self.ddqn_kd_epochs = min(self.ddqn_kd_epochs, 2)
                self.final_kd_epochs = min(self.final_kd_epochs, 3)

            return

        if self.light_budget:
            self.eval_subset_size = min(self.eval_subset_size, 200)
            self.mab_max_iters = min(self.mab_max_iters, 7)
            self.mab_top_k = min(self.mab_top_k, 2)
            self.ddqn_max_steps = min(self.ddqn_max_steps, 30)

            self.mab_kd_epochs = min(self.mab_kd_epochs, 2)
            self.ddqn_kd_epochs = min(self.ddqn_kd_epochs, 2)
            self.final_kd_epochs = min(self.final_kd_epochs, 3)

        if self.ablation_mode == "beta0":
            self.beta_comp = 0.0

        if self.ablation_mode == "no_baseline":
            self.reward_use_baseline_norm = False

    def apply_task(self):
        if self.task_name not in TASKS:
            raise ValueError(
                f"Unknown task_name={self.task_name!r}. "
                f"可选：{list(TASKS.keys())}"
            )

        cfg = TASKS[self.task_name]
        self.task_type = cfg["task_type"]

        if self.task_type == "text_classification":
            self.train_file = cfg["train"]
            self.val_file = cfg["val"]
            self.text_column = cfg["text_col"]
            self.label_column = cfg["label_col"]
            self.text_b_column = cfg.get("text_b_col", None)
            self.num_labels = cfg["num_labels"]
            self.task_subtype = cfg.get("task_subtype", "balanced_cls")

        elif self.task_type == "qa":
            self.train_file = cfg["train"]
            self.val_file = cfg["val"]
            self.context_column = cfg["context_col"]
            self.question_column = cfg["question_col"]
            self.answer_column = cfg["answer_col"]

            self.baseline_mode = "fixed_20_percent"
            self.qa_baseline_ratio = 0.2

            if self.max_length < 384:
                self.max_length = 384

            self.task_subtype = cfg.get("task_subtype", "extractive_qa")

        elif self.task_type == "text_generation":
            self.train_file = cfg["train"]
            self.val_file = cfg["val"]
            self.input_column = cfg["input_col"]
            self.target_column = cfg["target_col"]
            self.task_subtype = cfg.get("task_subtype", "abstractive_summarization")

            if not self.baseline_mode:
                self.baseline_mode = "task_default"

        elif self.task_type == "code_generation":
            self.train_file = cfg["train"]
            self.val_file = cfg["val"]
            self.nl_column = cfg["nl_col"]
            self.code_column = cfg["code_col"]
            self.task_subtype = cfg.get("task_subtype", "causal_codegen")

        else:
            raise ValueError(f"Unsupported task_type={self.task_type!r}")
