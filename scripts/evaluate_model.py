"""
evaluate_model.py

Compares the stock pretrained model vs your fine-tuned model
across multiple evaluation metrics.

Shows:
  - Cosine similarity (before vs after)
  - Precision@K (retrieval quality)
  - A live query demo
  - Saves a comparison chart → scripts/evaluation_results.png
"""

import sys
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

TRAINING_DATA_FILE = Path(__file__).parent / "training_data.jsonl"
MODEL_OUTPUT_DIR   = ROOT / "backend" / "models" / "fine_tuned_embedder"
EVAL_OUTPUT_FILE   = Path(__file__).parent / "evaluation_results.json"
PLOT_FILE          = Path(__file__).parent / "evaluation_results.png"

RANDOM_SEED  = 42
EVAL_SAMPLES = 300   # number of pairs to evaluate on
TOP_K        = [1, 3, 5]

from app.utils.logger import logger


def load_eval_pairs(filepath: Path, n: int) -> list[dict]:
    pairs = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    random.seed(RANDOM_SEED)
    random.shuffle(pairs)
    # Use the LAST n pairs — these were held out during training
    return pairs[-n:]


def cosine_similarity_score(model, pairs: list[dict]) -> float:
    """Average cosine similarity between anchor and positive embeddings."""
    import torch
    from torch.nn.functional import cosine_similarity

    anchors   = [p["anchor"]   for p in pairs]
    positives = [p["positive"] for p in pairs]

    emb_a = model.encode(anchors,   convert_to_tensor=True, show_progress_bar=False)
    emb_p = model.encode(positives, convert_to_tensor=True, show_progress_bar=False)

    sims = cosine_similarity(emb_a, emb_p, dim=1)
    return float(sims.mean()), sims.cpu().tolist()


def precision_at_k(model, pairs: list[dict], k_values: list[int]) -> dict:
    """
    Precision@K — for each query (anchor), rank all candidates by similarity.
    Check if the correct positive is in the top-K results.
    Uses a subset for speed.
    """
    subset = pairs[:100]
    anchors   = [p["anchor"]   for p in subset]
    positives = [p["positive"] for p in subset]

    emb_a = model.encode(anchors,   convert_to_tensor=True, show_progress_bar=False)
    emb_p = model.encode(positives, convert_to_tensor=True, show_progress_bar=False)

    import torch
    # Full similarity matrix: each anchor vs all positives
    sim_matrix = torch.mm(emb_a, emb_p.T)  # shape: [N, N]

    results = {}
    for k in k_values:
        hits = 0
        for i in range(len(subset)):
            # Get top-k indices for this query
            top_k_indices = sim_matrix[i].topk(k).indices.tolist()
            if i in top_k_indices:  # correct match is index i
                hits += 1
        results[f"precision@{k}"] = round(hits / len(subset), 4)

    return results


def run_demo(model, pairs: list[dict], label: str):
    """Run a few live queries and show what the model retrieves."""
    import torch
    from torch.nn.functional import cosine_similarity

    demo_queries = [
        "function that handles user authentication",
        "parse and validate HTTP request data",
        "connect to a database and run a query",
        "raise an error if input is invalid",
        "convert data to JSON format",
    ]

    # Build a small search index from eval pairs
    candidates     = [p["positive"] for p in pairs[:200]]
    candidate_meta = [p["name"]     for p in pairs[:200]]

    emb_candidates = model.encode(candidates, convert_to_tensor=True,
                                  show_progress_bar=False)

    print(f"\n{'='*60}")
    print(f"  LIVE QUERY DEMO — {label}")
    print(f"{'='*60}")

    for query in demo_queries:
        emb_query = model.encode([query], convert_to_tensor=True,
                                 show_progress_bar=False)
        sims = cosine_similarity(emb_query, emb_candidates, dim=1)
        top3 = sims.topk(3).indices.tolist()

        print(f"\nQuery : \"{query}\"")
        print(f"Top 3 matches:")
        for rank, idx in enumerate(top3, 1):
            score = float(sims[idx])
            print(f"  {rank}. {candidate_meta[idx]:<30} (score: {score:.4f})")


def plot_comparison(baseline_sims, finetuned_sims,
                    baseline_metrics, finetuned_metrics):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import numpy as np

        fig = plt.figure(figsize=(14, 10))
        gs  = gridspec.GridSpec(2, 2, figure=fig)

        # ── Plot 1: Similarity distribution ──────────────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(baseline_sims,  bins=40, alpha=0.6,
                 color="#aab4f5", label=f"Baseline  (mean={sum(baseline_sims)/len(baseline_sims):.3f})")
        ax1.hist(finetuned_sims, bins=40, alpha=0.6,
                 color="#4f86f7", label=f"Fine-tuned (mean={sum(finetuned_sims)/len(finetuned_sims):.3f})")
        ax1.set_title("Cosine Similarity Distribution")
        ax1.set_xlabel("Cosine Similarity")
        ax1.set_ylabel("Count")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # ── Plot 2: Mean similarity bar ───────────────────────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        means  = [sum(baseline_sims)/len(baseline_sims),
                  sum(finetuned_sims)/len(finetuned_sims)]
        colors = ["#aab4f5", "#4f86f7"]
        bars   = ax2.bar(["Baseline", "Fine-tuned"], means, color=colors, width=0.4)
        for bar, val in zip(bars, means):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{val:.4f}", ha="center", fontweight="bold")
        ax2.set_title("Mean Cosine Similarity")
        ax2.set_ylabel("Score")
        ax2.set_ylim(0, 1.1)
        ax2.grid(True, alpha=0.3, axis="y")

        # ── Plot 3: Precision@K ───────────────────────────────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        k_labels = list(baseline_metrics.keys())
        base_vals = [baseline_metrics[k]  for k in k_labels]
        ft_vals   = [finetuned_metrics[k] for k in k_labels]
        x = np.arange(len(k_labels))
        w = 0.3
        ax3.bar(x - w/2, base_vals, w, color="#aab4f5", label="Baseline")
        ax3.bar(x + w/2, ft_vals,   w, color="#4f86f7", label="Fine-tuned")
        ax3.set_title("Precision@K")
        ax3.set_xticks(x)
        ax3.set_xticklabels(k_labels)
        ax3.set_ylabel("Precision")
        ax3.set_ylim(0, 1.1)
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis="y")

        # ── Plot 4: Summary text ──────────────────────────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis("off")
        improvement = ((sum(finetuned_sims)/len(finetuned_sims)) -
                       (sum(baseline_sims)/len(baseline_sims))) / \
                      (sum(baseline_sims)/len(baseline_sims)) * 100
        summary_text = (
            f"EVALUATION SUMMARY\n\n"
            f"Base Model: all-MiniLM-L6-v2\n"
            f"Fine-tuned on: code + docstring pairs\n"
            f"Eval samples: {len(baseline_sims)}\n\n"
            f"Cosine Similarity\n"
            f"  Baseline  : {sum(baseline_sims)/len(baseline_sims):.4f}\n"
            f"  Fine-tuned: {sum(finetuned_sims)/len(finetuned_sims):.4f}\n"
            f"  Improvement: +{improvement:.2f}%\n\n"
            f"Precision@1\n"
            f"  Baseline  : {baseline_metrics['precision@1']:.4f}\n"
            f"  Fine-tuned: {finetuned_metrics['precision@1']:.4f}\n\n"
            f"Precision@5\n"
            f"  Baseline  : {baseline_metrics['precision@5']:.4f}\n"
            f"  Fine-tuned: {finetuned_metrics['precision@5']:.4f}"
        )
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                 fontsize=11, verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="#f0f4ff", alpha=0.8))

        plt.suptitle("Repo AI — Embedding Model Evaluation", fontsize=15,
                     fontweight="bold")
        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Evaluation chart saved to {PLOT_FILE}")

    except ImportError:
        logger.warning("matplotlib not installed — skipping plot")


def evaluate():
    from sentence_transformers import SentenceTransformer

    logger.info("Loading evaluation data...")
    eval_pairs = load_eval_pairs(TRAINING_DATA_FILE, EVAL_SAMPLES)
    logger.info(f"Eval pairs: {len(eval_pairs)}")

    # ── Load both models ───────────────────────────────────────────────────────
    logger.info("Loading baseline model (all-MiniLM-L6-v2)...")
    baseline_model = SentenceTransformer("all-MiniLM-L6-v2")

    logger.info(f"Loading fine-tuned model from {MODEL_OUTPUT_DIR}...")
    finetuned_model = SentenceTransformer(str(MODEL_OUTPUT_DIR))

    # ── Cosine similarity ──────────────────────────────────────────────────────
    logger.info("Running cosine similarity evaluation...")
    baseline_score,  baseline_sims  = cosine_similarity_score(baseline_model,  eval_pairs)
    finetuned_score, finetuned_sims = cosine_similarity_score(finetuned_model, eval_pairs)

    # ── Precision@K ───────────────────────────────────────────────────────────
    logger.info("Running Precision@K evaluation...")
    baseline_pk  = precision_at_k(baseline_model,  eval_pairs, TOP_K)
    finetuned_pk = precision_at_k(finetuned_model, eval_pairs, TOP_K)

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  EVALUATION RESULTS")
    print(f"{'='*55}")
    print(f"  {'Metric':<28} {'Baseline':>10} {'Fine-tuned':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Cosine Similarity (mean)':<28} {baseline_score:>10.4f} {finetuned_score:>12.4f}")
    for k in TOP_K:
        key = f"precision@{k}"
        print(f"  {key:<28} {baseline_pk[key]:>10.4f} {finetuned_pk[key]:>12.4f}")
    improvement = ((finetuned_score - baseline_score) / baseline_score) * 100
    print(f"\n  Overall improvement: +{improvement:.2f}%")
    print(f"{'='*55}")

    # ── Live demo ─────────────────────────────────────────────────────────────
    run_demo(baseline_model,  eval_pairs, "BASELINE MODEL")
    run_demo(finetuned_model, eval_pairs, "FINE-TUNED MODEL")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "eval_samples": len(eval_pairs),
        "baseline": {
            "cosine_similarity": round(baseline_score, 4),
            **baseline_pk,
        },
        "finetuned": {
            "cosine_similarity": round(finetuned_score, 4),
            **finetuned_pk,
        },
        "improvement_pct": round(improvement, 2),
    }
    with open(EVAL_OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {EVAL_OUTPUT_FILE}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_comparison(baseline_sims, finetuned_sims, baseline_pk, finetuned_pk)

    print(f"\n  Chart saved : {PLOT_FILE}")
    print(f"  JSON saved  : {EVAL_OUTPUT_FILE}")


if __name__ == "__main__":
    evaluate()