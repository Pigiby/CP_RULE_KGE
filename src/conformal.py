"""Split conformal prediction on top of a KGE model, with the APS and 1 - p scores.

The calib and test triples of the split are pooled and re-partitioned n_runs times at random
(same sizes as the split, run r uses seed + r; both queries of a triple stay on the same side).
For every run, score function and alpha:
    threshold q = ceil((n + 1)(1 - alpha))-th smallest calibration score (inf if > n)
    prediction set of a test query = candidates e with score(q, e) <= q
    coverage = fraction of test queries whose true answer is in the set
    size     = mean set size over the test queries (efficiency)

Score functions, with P the filtered probabilities of ScoreManager:
    1-p : s(q, e) = 1 - P(e | q)
    aps : s(q, e) = sum_{e': P(e'|q) > P(e|q)} P(e'|q) + u * P(e|q),   u ~ U(0, 1)  (randomized APS)

The model is run twice over the pooled queries: pass 1 keeps P(true) and the mass above it
(enough for every calibration / coverage score), pass 2 counts the set size of every query
under the thresholds of every run.

Results: <output_dir>/<split>/<dataset>/<model>_runs.csv     one row per (run, score, alpha)
         <output_dir>/<split>/<dataset>/<model>_summary.csv  mean and std over the runs
         <output_dir>/summary.csv                            all the summaries
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from data_manager import DEFAULT_RATIOS, DataManager
from model_manager import ModelManager
from score_manager import ScoreManager

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "conformal" / "conformal.json"
SCORE_FUNCTIONS = ("aps", "1-p")
SPLIT_RATIOS = {"original": None, "transductive": DEFAULT_RATIOS}


def load_conformal_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def conformal_threshold(scores: torch.Tensor, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score (inf if that exceeds n)."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(torch.kthvalue(scores, k).values)


def set_sizes(probs: torch.Tensor, candidates: torch.Tensor, thresholds: torch.Tensor,
              u: torch.Tensor, score_function: str) -> torch.Tensor:
    """(B, R) prediction set sizes of B queries under R thresholds.

    probs, candidates: (B, E); thresholds: (R,); u: (B, R) APS noise of each query and run."""
    n_candidates = candidates.sum(1, keepdim=True)
    ranked = probs.double().sort(dim=1, descending=True).values           # filtered (0) at the end
    q = thresholds.to(probs.device, torch.float64).expand(len(probs), -1).contiguous()

    if score_function == "1-p":                    # 1 - P(e) <= q  <=>  P(e) >= 1 - q
        ascending = ranked.flip(1).contiguous()
        count = ranked.shape[1] - torch.searchsorted(ascending, 1 - q, right=False)
    elif score_function == "aps":                  # sum above e + u P(e) <= q, increasing along the ranking
        above = (ranked.cumsum(1) - ranked).contiguous()
        k = torch.searchsorted(above, q, right=True)                     # ranks with mass above <= q
        last = (k - 1).clamp(min=0)
        last_in = (above.gather(1, last) + u.double() * ranked.gather(1, last)) <= q
        count = torch.where(k > 0, last + last_in.long(), torch.zeros_like(k))
    else:
        raise ValueError(f"unknown score function {score_function!r}, use one of {SCORE_FUNCTIONS}")
    return torch.minimum(count, n_candidates)


@torch.no_grad()
def run_conformal(scorer: ScoreManager, alphas: list[float], score_functions: list[str],
                  n_runs: int, seed: int) -> pd.DataFrame:
    """One row per (run, score function, alpha): coverage and set size statistics."""
    calib, test = scorer.triples("calib"), scorer.triples("test")
    pooled = torch.cat([calib, test])
    n_triples, n_calib = len(pooled), len(calib)
    n_queries = 2 * n_triples

    # pass 1: P(true answer) and the probability mass above it, for every query
    p_true = torch.empty(n_queries, dtype=torch.float64)
    mass_above = torch.empty(n_queries, dtype=torch.float64)
    for offset, true, probs, _ in scorer.batches(pooled):
        pt = probs.gather(1, true[:, None])
        p_true[offset:offset + len(true)] = pt.squeeze(1).double().cpu()
        mass_above[offset:offset + len(true)] = (probs.double() * (probs > pt)).sum(1).cpu()

    # random partitions and APS noise of every run
    calib_mask = torch.zeros(n_runs, n_queries, dtype=torch.bool)
    noise = torch.empty(n_runs, n_queries, dtype=torch.float64)
    for r in range(n_runs):
        rng = np.random.default_rng(seed + r)
        is_calib = np.zeros(n_triples, dtype=bool)
        is_calib[rng.permutation(n_triples)[:n_calib]] = True
        calib_mask[r] = torch.from_numpy(np.concatenate([is_calib, is_calib]))
        noise[r] = torch.from_numpy(rng.random(n_queries))
    test_mask = ~calib_mask

    true_scores = {"1-p": (1 - p_true).expand(n_runs, -1), "aps": mass_above + noise * p_true}
    thresholds = {(f, a): torch.tensor([conformal_threshold(true_scores[f][r][calib_mask[r]], a)
                                        for r in range(n_runs)], dtype=torch.float64)
                  for f in score_functions for a in alphas}

    # pass 2: set size of every query under the threshold of every run
    sizes = {key: torch.empty(n_runs, n_queries, dtype=torch.long) for key in thresholds}
    for offset, true, probs, candidates in scorer.batches(pooled):
        batch = slice(offset, offset + len(true))
        u = noise[:, batch].T.to(probs.device)
        for (f, a), thr in thresholds.items():
            sizes[(f, a)][:, batch] = set_sizes(probs, candidates, thr, u, f).T.cpu()

    rows = []
    for (f, a), thr in thresholds.items():
        for r in range(n_runs):
            covered = true_scores[f][r][test_mask[r]] <= thr[r]
            size = sizes[(f, a)][r][test_mask[r]].double()
            rows.append({
                "run": r, "seed": seed + r, "score_function": f, "alpha": a,
                "threshold": float(thr[r]),
                "coverage": float(covered.double().mean()),
                "size_mean": float(size.mean()),
                "size_median": float(size.median()),
                "empty_fraction": float((size == 0).double().mean()),
                "n_calib_queries": int(calib_mask[r].sum()),
                "n_test_queries": int(test_mask[r].sum()),
            })
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over the runs, per (score function, alpha)."""
    summary = (runs.groupby(["score_function", "alpha"])
               .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                    size_mean=("size_mean", "mean"), size_std=("size_mean", "std"),
                    size_median=("size_median", "mean"), empty_fraction=("empty_fraction", "mean"),
                    n_runs=("run", "count"), n_calib_queries=("n_calib_queries", "first"),
                    n_test_queries=("n_test_queries", "first"))
               .reset_index())
    return summary


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write atomically (array jobs may write the global summary at the same time)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def collect_summaries(output_dir: Path) -> pd.DataFrame:
    """Concatenate every <split>/<dataset>/<model>_summary.csv into <output_dir>/summary.csv."""
    frames = []
    for path in sorted(output_dir.glob("*/*/*_summary.csv")):
        df = pd.read_csv(path)
        df.insert(0, "model", path.stem.removesuffix("_summary"))
        df.insert(0, "dataset", path.parent.name)
        df.insert(0, "split", path.parent.parent.name)
        frames.append(df)
    if frames:
        _write_csv(pd.concat(frames, ignore_index=True), output_dir / "summary.csv")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Conformal prediction (APS, 1 - p) on KGE models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", nargs="+", default=None, help="override 'datasets'")
    parser.add_argument("--model", nargs="+", default=None, help="override 'models'")
    parser.add_argument("--split", nargs="+", choices=tuple(SPLIT_RATIOS), default=None, help="override 'splits'")
    parser.add_argument("--n-runs", type=int, default=None, help="override 'n_runs'")
    parser.add_argument("--device", default=None, help="override settings.device of configs/models/models.json")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing results")
    args = parser.parse_args()

    cfg = load_conformal_config(args.config)
    output_dir = ROOT / cfg.get("output_dir", "results/conformal")
    n_runs = args.n_runs or cfg["n_runs"]

    for dataset in args.dataset or cfg["datasets"]:
        for split in args.split or cfg["splits"]:
            data = DataManager(dataset, ratios=SPLIT_RATIOS[split])
            for model_name in args.model or cfg["models"]:
                out = output_dir / data.split_name / dataset
                if (out / f"{model_name}_summary.csv").exists() and not args.overwrite:
                    print(f"skipping {split} / {dataset} / {model_name}: results exist (--overwrite to recompute)")
                    continue
                try:
                    manager = ModelManager(model_name, data, device=args.device)
                except ValueError as exc:
                    print(f"skipping {split} / {dataset} / {model_name}: {exc}")
                    continue
                if not manager.use_pretrained and not manager.finished_runs():
                    print(f"skipping {split} / {dataset} / {model_name}: no trained model "
                          f"in {manager.run_dir} (train it with train_models.slurm)")
                    continue

                print(f"\n{'=' * 20} {split} / {dataset} / {model_name} {'=' * 20}")
                scorer = ScoreManager(manager, temperature=cfg["temperature"],
                                      filter_splits=cfg["filter_splits"], batch_size=cfg["batch_size"])
                runs = run_conformal(scorer, cfg["alphas"], cfg["score_functions"], n_runs, cfg["seed"])
                summary = summarize(runs)
                _write_csv(runs, out / f"{model_name}_runs.csv")
                _write_csv(summary, out / f"{model_name}_summary.csv")
                print(summary.to_string(index=False))

    collect_summaries(output_dir)
    print(f"\nall summaries in {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
