"""Whole pipeline, for every dataset and split of configs/pipeline.json:

    1. rules      AMIE and AnyBURL rules + swap pairs (mined only if the rules file is missing)
    2. models     KGE models: pretrained on the original split, trained on the other splits
                  (only if no finished training run exists)
    3. conformal  split CP with aps and 1 - p: coverage and efficiency over n_runs runs
    4. diffusion  diffused CP with rule evidence (every body position, ranked by evc / exc) of every
                  learner, for every (tau_evc, top_k, aggregation) of diffusion.json, beta selected on valid

Every step skips what is already on disk (use --overwrite to recompute the CP results).
The settings of each step are in its own config: configs/rule_learners/rule_learner.yaml,
configs/models/models.json, configs/conformal/conformal.json, configs/conformal/diffusion.json.

    python src/pipeline.py                                   everything in configs/pipeline.json
    python src/pipeline.py --dataset wnrr --model transe     one dataset, one model
    python src/pipeline.py --steps conformal diffusion       only some steps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import conformal
import diffusion
from conformal import SPLIT_RATIOS, _write_csv
from data_manager import DataManager
from model_manager import ModelManager
from score_manager import ScoreManager

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.json"
STEPS = ("rules", "models", "conformal", "diffusion")


def learn_rules(data: DataManager, learner: str) -> None:
    """Mine the rules if missing, then write the swap pairs if missing."""
    from rule_learner import RuleLearner, write_swap_pairs    # needs PyClause + Java

    rule_learner = RuleLearner(dataset=data.dataset, learner_name=learner,
                               path_train=data.path("rule"), split_name=data.split_name)
    if rule_learner.path_rules.exists() and rule_learner.path_pairs.exists():
        print(f"rules and swap pairs exist: {rule_learner.path_rules.parent.parent}")
        return
    rules = rule_learner.learn()
    pairs = rule_learner.swap_pairs(rules)
    write_swap_pairs(pairs, rule_learner.path_pairs)
    print(f"{len(rules)} rules, {len(pairs)} swap pairs written to {rule_learner.path_pairs}")


def run_conformal(scorer: ScoreManager, data: DataManager, model_name: str, cfg: dict,
                  n_runs: int, overwrite: bool) -> None:
    out = ROOT / cfg.get("output_dir", "results/conformal") / data.split_name / data.dataset
    if (out / f"{model_name}_summary.csv").exists() and not overwrite:
        print(f"conformal results exist: {out / f'{model_name}_summary.csv'}")
        return
    runs = conformal.run_conformal(scorer, cfg["alphas"], cfg["score_functions"], n_runs, cfg["seed"])
    summary = conformal.summarize(runs)
    _write_csv(runs, out / f"{model_name}_runs.csv")
    _write_csv(summary, out / f"{model_name}_summary.csv")
    print(summary.to_string(index=False))


def run_diffusion(scorer: ScoreManager, data: DataManager, model_name: str, learner: str, cfg: dict,
                  n_runs: int, overwrite: bool) -> None:
    """Diffused CP for every min_confidence of the config (see src/diffusion.py)."""
    diffusion.run_and_save(scorer, data, model_name, learner, cfg, n_runs, overwrite)


def main() -> None:
    with DEFAULT_CONFIG.open(encoding="utf-8") as f:
        pipeline_cfg = json.load(f)
    parser = argparse.ArgumentParser(description="Rules -> KGE models -> conformal -> diffused conformal.")
    parser.add_argument("--dataset", nargs="+", default=pipeline_cfg["datasets"])
    parser.add_argument("--split", nargs="+", choices=tuple(SPLIT_RATIOS), default=pipeline_cfg["splits"])
    parser.add_argument("--model", nargs="+", default=pipeline_cfg["models"])
    parser.add_argument("--learner", nargs="+", default=pipeline_cfg["learners"])
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=pipeline_cfg.get("steps", list(STEPS)))
    parser.add_argument("--n-runs", type=int, default=pipeline_cfg.get("n_runs"))
    parser.add_argument("--device", default=None, help="override settings.device of configs/models/models.json")
    parser.add_argument("--overwrite", action="store_true", help="recompute the conformal / diffusion results")
    args = parser.parse_args()

    cp_cfg = conformal.load_conformal_config()
    diff_cfg = diffusion.load_diffusion_config()

    for dataset in args.dataset:
        for split in args.split:
            data = DataManager(dataset, ratios=SPLIT_RATIOS[split])
            print(f"\n{'#' * 25} {data} {'#' * 25}")

            if "rules" in args.steps:
                for learner in args.learner:
                    print(f"\n--- rules: {split} / {dataset} / {learner}")
                    learn_rules(data, learner)

            for model_name in args.model:
                try:
                    manager = ModelManager(model_name, data, device=args.device)
                except ValueError as exc:
                    print(f"\nskipping {split} / {dataset} / {model_name}: {exc}")
                    continue
                needs_model = {"models", "conformal", "diffusion"} & set(args.steps)
                if not needs_model:
                    continue
                if "models" not in args.steps and not manager.use_pretrained and not manager.finished_runs():
                    print(f"\nskipping {split} / {dataset} / {model_name}: not trained (add the models step)")
                    continue

                print(f"\n--- model: {manager}")
                manager.load()                    # download, reuse or train
                if not {"conformal", "diffusion"} & set(args.steps):
                    continue

                scorer = ScoreManager(manager, temperature=cp_cfg["temperature"],
                                      filter_splits=cp_cfg["filter_splits"], batch_size=cp_cfg["batch_size"])
                if "conformal" in args.steps:
                    print(f"\n--- conformal: {split} / {dataset} / {model_name}")
                    run_conformal(scorer, data, model_name, cp_cfg, args.n_runs or cp_cfg["n_runs"], args.overwrite)
                if "diffusion" in args.steps:
                    for learner in args.learner:
                        print(f"\n--- diffusion: {split} / {dataset} / {model_name} / {learner}")
                        run_diffusion(scorer, data, model_name, learner, diff_cfg,
                                      args.n_runs or diff_cfg["n_runs"], args.overwrite)

    if "conformal" in args.steps:
        conformal.collect_summaries(ROOT / cp_cfg.get("output_dir", "results/conformal"))
    if "diffusion" in args.steps:
        diffusion.collect_summaries(ROOT / diff_cfg.get("output_dir", "results/diffusion"))
    print(f"\ndone: results/conformal/summary.csv and {diff_cfg.get('output_dir', 'results/diffusion')}/summary.csv")


if __name__ == "__main__":
    main()
