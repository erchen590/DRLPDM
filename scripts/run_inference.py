"""Run inference with a saved final student model.

Example:
    python scripts/run_inference.py         --model_dir outputs/RL-baseline05/final_student_model         --text "this movie is wonderful"

If --text is omitted, the script starts an interactive session.
"""

import argparse
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_model(model_dir: str, device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return tokenizer, model


def predict(text: str, tokenizer, model, device: str = "cuda"):
    enc = tokenizer(
        text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        pred_label = torch.argmax(probs, dim=-1).item()
        probs = probs.squeeze(0).cpu().tolist()

    return pred_label, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_dir",
        type=str,
        default="outputs/RL-baseline05/final_student_model",
        help="Directory containing the final student model saved by save_pretrained.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="'cuda' or 'cpu'",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single input text. If omitted, an interactive session starts.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.model_dir):
        raise FileNotFoundError(
            f"Model dir {args.model_dir} not found. "
            f"Run scripts/run_full_rl_dpd.py first."
        )

    tokenizer, model = load_model(args.model_dir, device=args.device)

    if args.text is not None:
        label, probs = predict(args.text, tokenizer, model, device=args.device)
        print(f"Input: {args.text}")
        print(f"Pred label: {label}, probs={probs}")
    else:
        print("Interactive mode. Enter q, quit, or exit to stop.")
        while True:
            line = input(">>> ")
            if line.strip().lower() in ["q", "quit", "exit"]:
                break
            label, probs = predict(line, tokenizer, model, device=args.device)
            print(f"Pred label: {label}, probs={probs}")


if __name__ == "__main__":
    main()
