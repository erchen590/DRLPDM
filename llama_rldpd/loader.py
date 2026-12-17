import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from .config import LlamaRLConfig

def load_models():

    cfg=LlamaRLConfig()

    print("Loading tokenizer...")

    tokenizer=AutoTokenizer.from_pretrained(
        cfg.teacher_model_name,
        local_files_only=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token

    print("Loading teacher 8bit...")

    bnb_config=BitsAndBytesConfig(
        load_in_8bit=True
    )

    teacher=AutoModelForCausalLM.from_pretrained(
        cfg.teacher_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True
    )

    teacher.eval()
    teacher.config.use_cache=False
    print("Loading student...")

    student = AutoModelForCausalLM.from_pretrained(
        cfg.student_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )

    student.config.pad_token_id=(
        tokenizer.eos_token_id
    )

    student.config.use_cache=False
    return teacher,student,tokenizer