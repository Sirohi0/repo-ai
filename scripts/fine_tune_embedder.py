"""
fine_tune_embedder.py

Fine-tunes all-MiniLM-L6-v2 on our (code, docstring) pairs
using CosineSimilarityLoss from sentence-transformers.

Output:
  - backend/models/fine_tuned_embedder/  ← your trained model
  - scripts/training_loss.png            ← loss curve for teacher
  - scripts/training_log.json            ← raw loss numbers
"""

import sys
import json
import random
import math
from pathlib import Path
from datetime import datetime

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

TRAINING_DATA_FILE = Path(__file__).parent / "training_data.jsonl"
MODEL_OUTPUT_DIR   = ROOT / "backend" / "models" / "fine_tuned_embedder"
LOG_FILE           = Path(__file__).parent / "training_log.json"
PLOT_FILE          = Path(__file__).parent / "training_loss.png"

# ── Hyperparameters ───────────────────────────────────────────────────────────
BASE_MODEL        = "all-MiniLM-L6-v2"
EPOCHS            = 3
BATCH_SIZE        = 16
WARMUP_RATIO      = 0.1
TRAIN_SPLIT       = 0.9     # 90% train, 10% validation
MAX_PAIRS         = 8000    # cap for reasonable training time on CPU
RANDOM_SEED       = 42

from app.utils.logger import logger


def load_pairs(filepath: Path, max_pairs: int) -> list[dict]:
    pairs = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    random.seed(RANDOM_SEED)
    random.shuffle(pairs)
    pairs = pairs[:max_pairs]
    logger.info(f"Loaded {len(pairs)} training pairs (capped at {max_pairs})")
    return pairs


def split_pairs(pairs: list[dict], train_ratio: float):
    split = int(len(pairs) * train_ratio)
    return pairs[:split], pairs[split:]


def build_examples(pairs: list[dict]):
    """Convert pairs to sentence-transformers InputExample format."""
    from sentence_transformers import InputExample
    return [
        InputExample(texts=[p["anchor"], p["positive"]], label=1.0)
        for p in pairs
    ]


def evaluate(model, val_pairs: list[dict]) -> float:
    """
    Simple evaluation — average cosine similarity on validation pairs.
    Higher = better (pairs that should be similar actually are).
    """
    import torch
    from torch.nn.functional import cosine_similarity

    model.eval()
    anchors   = [p["anchor"]   for p in val_pairs[:200]]
    positives = [p["positive"] for p in val_pairs[:200]]

    emb_a = model.encode(anchors,   convert_to_tensor=True, show_progress_bar=False)
    emb_p = model.encode(positives, convert_to_tensor=True, show_progress_bar=False)

    sims = cosine_similarity(emb_a, emb_p, dim=1)
    return float(sims.mean())


def plot_loss(log: list[dict]):
    """Save a clean loss curve plot."""
    try:
        import matplotlib.pyplot as plt

        steps  = [e["step"]  for e in log]
        losses = [e["loss"]  for e in log]

        plt.figure(figsize=(10, 5))
        plt.plot(steps, losses, color="#4f86f7", linewidth=2, label="Training Loss")

        # Smooth trend line
        window = max(1, len(losses) // 20)
        smoothed = [
            sum(losses[max(0, i-window):i+1]) / len(losses[max(0, i-window):i+1])
            for i in range(len(losses))
        ]
        plt.plot(steps, smoothed, color="#ff6b6b", linewidth=2,
                 linestyle="--", label="Smoothed")

        plt.title("Fine-tuning Loss — Code Embedding Model", fontsize=14)
        plt.xlabel("Training Step")
        plt.ylabel("Cosine Similarity Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=150)
        plt.close()
        logger.info(f"Loss curve saved to {PLOT_FILE}")
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot")


def train():
    from sentence_transformers import SentenceTransformer, losses
    from torch.utils.data import DataLoader

    logger.info("=" * 55)
    logger.info("  Repo AI — Embedding Model Fine-tuning")
    logger.info("=" * 55)
    logger.info(f"Base model   : {BASE_MODEL}")
    logger.info(f"Epochs       : {EPOCHS}")
    logger.info(f"Batch size   : {BATCH_SIZE}")
    logger.info(f"Max pairs    : {MAX_PAIRS}")

    # ── Load data ──────────────────────────────────────────────────────────────
    pairs = load_pairs(TRAINING_DATA_FILE, MAX_PAIRS)
    train_pairs, val_pairs = split_pairs(pairs, TRAIN_SPLIT)
    logger.info(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    # ── Load base model ────────────────────────────────────────────────────────
    logger.info(f"Loading base model: {BASE_MODEL}")
    model = SentenceTransformer(BASE_MODEL)

    # ── Baseline evaluation (before training) ─────────────────────────────────
    logger.info("Evaluating baseline (before fine-tuning)...")
    baseline_score = evaluate(model, val_pairs)
    logger.info(f"Baseline cosine similarity: {baseline_score:.4f}")

    # ── Build DataLoader ───────────────────────────────────────────────────────
    examples    = build_examples(train_pairs)
    dataloader  = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
    loss_fn     = losses.CosineSimilarityLoss(model)

    total_steps = len(dataloader) * EPOCHS
    warmup_steps = math.ceil(total_steps * WARMUP_RATIO)
    logger.info(f"Total steps: {total_steps} | Warmup steps: {warmup_steps}")

    # ── Training loop with loss logging ───────────────────────────────────────
    training_log = []
    step_counter = [0]
    start_time = datetime.now()

    # Patch the loss forward to capture loss values
    original_forward = loss_fn.forward

    def logging_forward(sentence_features, labels):
        loss_val = original_forward(sentence_features, labels)
        step_counter[0] += 1
        if step_counter[0] % 10 == 0:
            loss_float = float(loss_val.detach().cpu())
            training_log.append({
                "step": step_counter[0],
                "loss": loss_float,
            })
            logger.info(f"  Step {step_counter[0]:>4}/{total_steps} | loss: {loss_float:.4f}")
        return loss_val

    loss_fn.forward = logging_forward

    # ── Fit ────────────────────────────────────────────────────────────────────
    logger.info("Starting training...")
    model.fit(
        train_objectives=[(dataloader, loss_fn)],
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        output_path=str(MODEL_OUTPUT_DIR),
        show_progress_bar=True,
    )

    elapsed = (datetime.now() - start_time).seconds
    logger.info(f"Training complete in {elapsed}s")

    # ── Post-training evaluation ───────────────────────────────────────────────
    logger.info("Evaluating fine-tuned model...")
    finetuned_score = evaluate(model, val_pairs)
    improvement = ((finetuned_score - baseline_score) / baseline_score) * 100

    # ── Save log ───────────────────────────────────────────────────────────────
    summary = {
        "base_model": BASE_MODEL,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "baseline_cosine_similarity": round(baseline_score, 4),
        "finetuned_cosine_similarity": round(finetuned_score, 4),
        "improvement_pct": round(improvement, 2),
        "total_steps": total_steps,
        "training_steps": training_log,
    }

    with open(LOG_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    # ── Plot ───────────────────────────────────────────────────────────────────
    if training_log:
        plot_loss(training_log)

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  TRAINING COMPLETE")
    print("=" * 55)
    print(f"  Base model          : {BASE_MODEL}")
    print(f"  Training pairs      : {len(train_pairs)}")
    print(f"  Epochs              : {EPOCHS}")
    print(f"  Baseline similarity : {baseline_score:.4f}")
    print(f"  Fine-tuned similarity: {finetuned_score:.4f}")
    print(f"  Improvement         : +{improvement:.2f}%")
    print(f"\n  Model saved to      : {MODEL_OUTPUT_DIR}")
    print(f"  Loss curve saved to : {PLOT_FILE}")
    print(f"  Training log saved  : {LOG_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    # Install matplotlib if missing
    try:
        import matplotlib
    except ImportError:
        import subprocess
        logger.info("Installing matplotlib...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib"])

    train()