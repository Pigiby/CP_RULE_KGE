"""Diffused conformal prediction with the swap rules.

Rules.  Every line of rules/<split>/<dataset>/swapped_rules/<learner>_swap_pairs.txt is a pair
    R1 = h  <= b_1, ..., b_i, ..., b_n
    R2 = b_i <= b_1, ..., h,   ..., b_n          (written with the variables of R1)
and gives two evidence rules: R1 with evidence atom b_i, and R2 with evidence atom h (the atom
at the same position i of its body). The evidence atom is the one that is swapped with the head.

Diffusing term.  For a query (k, r, ?) or (?, r, k) and a candidate c, the query atom is
a = r(k, c) or r(c, k). For an evidence rule rho with head relation r, its assignments are the
groundings sigma of the body with the head mapped to a and every body atom except the evidence
atom b_ell being a fact (fact_splits); the evidence atom is free. Its score is
    S~(b) = 0                     if b is a fact
    S~(b) = s(P(b))               otherwise, with P the model's softmax over the answers of the
                                  query of b (filtered by the facts) and s the score function
                                  (1-p: 1 - P(b);  aps: mass of the answers at least as probable)
and the evidence atom equal to the query atom itself is dropped (circular evidence). Then
    DT_rho(a) = mean of S~ over the distinct evidence atoms of rho for a
    DT(a)     = sum_rho conf_rho DT_rho(a) / sum_rho conf_rho      (rules with evidence for a)
    S_hat(a)  = (1 - beta) S(a) + beta DT(a),     S_hat(a) = S(a) if no rule has evidence for a.

beta is chosen on the validation triples: split CP is run on random halves of valid (tune_runs
runs), and for each score function and alpha the beta with the smallest mean set size is kept
(any beta keeps the coverage guarantee). The final runs on the pooled calib + test triples
report every beta of the grid; the selected one is marked.

Results: <output_dir>/<split>/<dataset>/<model>_<learner>_tuning.csv   valid, mean per beta
         <output_dir>/<split>/<dataset>/<model>_<learner>_runs.csv     calib/test, one row per run
         <output_dir>/<split>/<dataset>/<model>_<learner>_summary.csv  mean and std over the runs
         <output_dir>/summary.csv          selected beta and beta = 0 of every experiment
"""

from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch

from conformal import SPLIT_RATIOS, _write_csv, conformal_threshold
from data_manager import DataManager
from model_manager import ModelManager
from score_manager import ScoreManager

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "conformal" / "diffusion.json"
SCORE_FUNCTIONS = ("aps", "1-p")
_ATOM_RE = re.compile(r"([^\s(),]+)\(([^,()]+),([^,()]+)\)")

AtomT = tuple[int, str, str]                       # (relation id, subject variable, object variable)


def load_diffusion_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class EvidenceRule:
    head: AtomT
    body: tuple[AtomT, ...]
    position: int                                  # index of the evidence atom in the body
    confidence: float
    text: str

    @property
    def evidence(self) -> AtomT:
        return self.body[self.position]


def _parse_rule(text: str, position: int, confidence: float,
                relation_ids: dict[str, int]) -> EvidenceRule | None:
    """None for rules with constants, a repeated variable in an atom or an unknown relation."""
    atoms = _ATOM_RE.findall(text)
    if len(atoms) < 2 or position >= len(atoms) - 1:
        return None
    parsed = []
    for rel, a, b in atoms:
        if rel not in relation_ids or not (len(a) == 1 and a.isupper() and len(b) == 1 and b.isupper()) or a == b:
            return None
        parsed.append((relation_ids[rel], a, b))
    if parsed[0][1] == parsed[0][2]:
        return None
    return EvidenceRule(parsed[0], tuple(parsed[1:]), position, confidence, text)


def read_swap_rules(path: str | Path, relation_ids: dict[str, int]) -> list[EvidenceRule]:
    """The evidence rules of a swap pairs file: R1 and R2 of every pair, evidence atom at `position`."""
    rules: dict[tuple[str, int], EvidenceRule] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            position = int(cols[0])
            for conf, text in ((cols[3], cols[4]), (cols[7], cols[8])):
                rule = _parse_rule(text, position, float(conf.replace(",", ".")), relation_ids)
                if rule is not None:
                    rules[(rule.text, position)] = rule
    return list(rules.values())


def read_relation_ids(folder: Path) -> dict[str, int]:
    with (folder / "relation_ids.del").open(encoding="utf-8") as f:
        return {name: int(i) for i, name in (line.rstrip("\n").split("\t", 1) for line in f)}


# ---------------------------------------------------------------------------------- diffusion
def mass_above(probs: torch.Tensor) -> torch.Tensor:
    """For every entity, the probability mass of the entities ranked above it (exclusive cumsum)."""
    ranked, order = probs.double().sort(dim=1, descending=True)
    out = torch.empty_like(ranked)
    out.scatter_(1, order, ranked.cumsum(1) - ranked)
    return out


class SwapDiffusion:
    """DT of every candidate of a query from the swap evidence rules (see the module docstring)."""

    def __init__(self, scorer: ScoreManager, rules: list[EvidenceRule], fact_splits: list[str],
                 cache_rows: int = 1000, max_groundings: int = 100_000, batch_size: int = 64) -> None:
        self.model = scorer.model
        self.device = scorer.device
        self.n = scorer.num_entities
        self.temperature = scorer.temperature
        self.cache_rows, self.max_groundings, self.batch_size = cache_rows, max_groundings, batch_size

        facts = {tuple(t) for split in dict.fromkeys(fact_splits) for t in scorer.triples(split).tolist()}
        self.facts = facts
        self.out: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        self.inn: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for s, p, o in facts:
            self.out[p][s].append(o)
            self.inn[p][o].append(s)

        self.rules = rules
        self.rules_by_head: dict[int, list[EvidenceRule]] = defaultdict(list)
        for rule in rules:
            self.rules_by_head[rule.head[0]].append(rule)
        self._rows: OrderedDict[tuple[int, str, int], dict[str, torch.Tensor]] = OrderedDict()

    # ------------------------------------------------------------ evidence scores S~
    @torch.no_grad()
    def _compute_rows(self, rel: int, direction: str, entities: list[int]) -> list[dict[str, torch.Tensor]]:
        given = torch.tensor(entities, dtype=torch.long, device=self.device)
        relation = torch.full_like(given, rel)
        scores = self.model.score_sp(given, relation) if direction == "o" else self.model.score_po(relation, given)
        scores = scores.float() / self.temperature
        index = self.out[rel] if direction == "o" else self.inn[rel]
        rows, cols = [], []
        for i, e in enumerate(entities):
            answers = index.get(e, ())
            rows.extend([i] * len(answers))
            cols.extend(answers)
        is_fact = torch.zeros_like(scores, dtype=torch.bool)
        if rows:
            is_fact[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)] = True
        probs = torch.softmax(scores.masked_fill(is_fact, float("-inf")), dim=1)
        one_minus_p = (1 - probs).masked_fill(is_fact, 0.0)
        aps = (mass_above(probs) + probs.double()).clamp(max=1.0).float().masked_fill(is_fact, 0.0)
        return [{"1-p": one_minus_p[i].cpu(), "aps": aps[i].cpu()} for i in range(len(entities))]

    def rows(self, rel: int, direction: str, entities: list[int]) -> dict[str, torch.Tensor]:
        """S~ of the atoms rel(e, w) ("o") or rel(w, e) ("s") for every w: fn -> (len(entities), n)."""
        missing = [e for e in dict.fromkeys(entities) if (rel, direction, e) not in self._rows]
        for i in range(0, len(missing), self.batch_size):
            chunk = missing[i:i + self.batch_size]
            for e, row in zip(chunk, self._compute_rows(rel, direction, chunk)):
                self._rows[(rel, direction, e)] = row
        out = {fn: torch.stack([self._rows[(rel, direction, e)][fn] for e in entities]) for fn in SCORE_FUNCTIONS}
        for e in entities:
            self._rows.move_to_end((rel, direction, e))
        while len(self._rows) > max(self.cache_rows, len(entities)):
            self._rows.popitem(last=False)
        return out

    # ------------------------------------------------------------ groundings
    def _ground(self, atoms: list[AtomT], binding: dict[str, int]) -> Iterator[dict[str, int]]:
        """Assignments of the variables of `atoms` (extending `binding`) that make every atom a fact."""
        if not atoms:
            yield binding
            return
        i = max(range(len(atoms)), key=lambda j: (atoms[j][1] in binding) + (atoms[j][2] in binding))
        rel, a, b = atoms[i]
        rest = atoms[:i] + atoms[i + 1:]
        ba, bb = binding.get(a), binding.get(b)
        if ba is not None and bb is not None:
            if (ba, rel, bb) in self.facts:
                yield from self._ground(rest, binding)
        elif ba is not None:
            for o in self.out[rel].get(ba, ()):
                yield from self._ground(rest, {**binding, b: o})
        elif bb is not None:
            for s in self.inn[rel].get(bb, ()):
                yield from self._ground(rest, {**binding, a: s})
        else:                                       # not connected to the bound variables yet
            for s, objects in self.out[rel].items():
                for o in objects:
                    yield from self._ground(rest, {**binding, a: s, b: o})

    # ------------------------------------------------------------ diffusing term
    def dt(self, entity: int, relation: int, direction: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """fn -> (candidate ids with evidence, DT of those candidates) for the query
        (entity, relation, ?) ("o") or (?, relation, entity) ("s")."""
        num = {fn: torch.zeros(self.n, dtype=torch.float64) for fn in SCORE_FUNCTIONS}
        den = torch.zeros(self.n, dtype=torch.float64)

        for rule in self.rules_by_head.get(relation, ()):
            hs, ho = rule.head[1], rule.head[2]
            known, free = (hs, ho) if direction == "o" else (ho, hs)
            ev_rel, ea, eb = rule.evidence
            fact_atoms = [a for i, a in enumerate(rule.body) if i != rule.position]
            groundings = islice(self._ground(fact_atoms, {known: entity}), self.max_groundings)
            free_in_facts = any(free in a[1:] for a in fact_atoms)

            if not free_in_facts:
                # the candidate only appears in the evidence atom: a whole S~ row per grounding
                if free not in (ea, eb):
                    continue
                other = eb if ea == free else ea
                ev_dir = "s" if ea == free else "o"          # free at the subject: query (?, ev_rel, z)
                zs = {g[other] for g in groundings if other in g}
                if ev_rel == relation and ev_dir == direction:
                    zs.discard(entity)                       # the evidence atom is the query atom
                if not zs:
                    continue
                rows = self.rows(ev_rel, ev_dir, sorted(zs))
                for fn in SCORE_FUNCTIONS:
                    num[fn] += rule.confidence * rows[fn].double().mean(0)
                den += rule.confidence
                continue

            # the candidate is bound by the facts: distinct evidence atoms (u, w) per candidate
            atoms_by_c: dict[int, set[tuple[int, int]]] = defaultdict(set)
            for g in groundings:
                if ea not in g or eb not in g:
                    break
                c, u, w = g[free], g[ea], g[eb]
                query_atom = (entity, c) if direction == "o" else (c, entity)
                if ev_rel == relation and (u, w) == query_atom:
                    continue
                atoms_by_c[c].add((u, w))
            if not atoms_by_c:
                continue
            us = sorted({u for atoms in atoms_by_c.values() for u, _ in atoms})
            u_index = {u: i for i, u in enumerate(us)}
            rows = self.rows(ev_rel, "o", us)
            cand, ui, wi = [], [], []
            for c, atoms in atoms_by_c.items():
                for u, w in atoms:
                    cand.append(c)
                    ui.append(u_index[u])
                    wi.append(w)
            cand_t, ui_t, wi_t = torch.tensor(cand), torch.tensor(ui), torch.tensor(wi)
            counts = torch.zeros(self.n, dtype=torch.float64).index_add_(0, cand_t, torch.ones(len(cand), dtype=torch.float64))
            has = counts > 0
            for fn in SCORE_FUNCTIONS:
                sums = torch.zeros(self.n, dtype=torch.float64).index_add_(0, cand_t, rows[fn][ui_t, wi_t].double())
                num[fn][has] += rule.confidence * sums[has] / counts[has]
            den[has] += rule.confidence

        idx = torch.nonzero(den > 0).squeeze(1)
        return {fn: (idx, (num[fn][idx] / den[idx]).float()) for fn in SCORE_FUNCTIONS}


# ---------------------------------------------------------------------------------- conformal
def _diffuse(base: torch.Tensor, dt: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.where(torch.isnan(dt), base, (1 - beta) * base + beta * dt)


@torch.no_grad()
def cp_runs(scorer: ScoreManager, diffusion: SwapDiffusion, triples: torch.Tensor, calib_fraction: float,
            betas: list[float], alphas: list[float], score_functions: list[str], n_runs: int, seed: int,
            log_every: int = 500) -> pd.DataFrame:
    """Split CP with S_hat on `triples`, re-partitioned n_runs times (a fraction calib_fraction of
    the triples calibrates). One row per (run, score function, beta, alpha)."""
    n_triples = len(triples)
    n_calib = int(round(calib_fraction * n_triples))
    n_queries = 2 * n_triples

    # pass 1: true-answer statistics and the DT of every query (sparse)
    p_true = torch.empty(n_queries, dtype=torch.float64)
    above_true = torch.empty(n_queries, dtype=torch.float64)
    dt_true = {fn: torch.full((n_queries,), float("nan"), dtype=torch.float64) for fn in score_functions}
    dt_sparse: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_queries)]
    n_support = torch.zeros(n_queries)
    for offset, true, probs, _ in scorer.batches(triples):
        above = mass_above(probs)
        p_true[offset:offset + len(true)] = probs.gather(1, true[:, None]).squeeze(1).double().cpu()
        above_true[offset:offset + len(true)] = above.gather(1, true[:, None]).squeeze(1).cpu()
        direction = "o" if offset < n_triples else "s"
        for i, t in enumerate(true.tolist()):
            j = offset + i
            s, p, o = triples[j % n_triples].tolist()
            dt = diffusion.dt(s if direction == "o" else o, p, direction)
            dt_sparse[j] = dt
            for fn in score_functions:
                idx, val = dt[fn]
                hit = (idx == t).nonzero()
                if len(hit):
                    dt_true[fn][j] = float(val[hit[0, 0]])
            n_support[j] = len(dt[score_functions[0]][0])
            if log_every and (j + 1) % log_every == 0:
                print(f"  DT of {j + 1}/{n_queries} queries")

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

    base_true = {"1-p": (1 - p_true).expand(n_runs, -1), "aps": above_true + noise * p_true}
    true_scores = {(f, b): _diffuse(base_true[f], dt_true[f].expand(n_runs, -1), b)
                   for f in score_functions for b in betas}
    thresholds = {(f, b, a): torch.tensor([conformal_threshold(true_scores[(f, b)][r][calib_mask[r]], a)
                                           for r in range(n_runs)], dtype=torch.float64)
                  for f in score_functions for b in betas for a in alphas}

    # pass 2: set sizes of every query under every threshold
    sizes = {key: torch.empty(n_runs, n_queries, dtype=torch.long) for key in thresholds}
    for offset, true, probs, candidates in scorer.batches(triples):
        batch = range(offset, offset + len(true))
        probs = probs.double()
        above = mass_above(probs)
        for f in score_functions:
            dt = torch.full_like(probs, float("nan"))
            for i, j in enumerate(batch):
                idx, val = dt_sparse[j][f]
                dt[i, idx.to(probs.device)] = val.to(probs.device, torch.float64)
            for r in range(n_runs):
                if f == "1-p":
                    base = 1 - probs
                else:
                    base = above + noise[r, offset:offset + len(true)].to(probs.device)[:, None] * probs
                for b in betas:
                    hat = _diffuse(base, dt, b)
                    for a in alphas:
                        inside = (hat <= float(thresholds[(f, b, a)][r])) & candidates
                        sizes[(f, b, a)][r, offset:offset + len(true)] = inside.sum(1).cpu()

    rows = []
    for (f, b, a), thr in thresholds.items():
        for r in range(n_runs):
            covered = true_scores[(f, b)][r][test_mask[r]] <= thr[r]
            size = sizes[(f, b, a)][r][test_mask[r]].double()
            rows.append({
                "run": r, "seed": seed + r, "score_function": f, "beta": b, "alpha": a,
                "threshold": float(thr[r]),
                "coverage": float(covered.double().mean()),
                "size_mean": float(size.mean()),
                "size_median": float(size.median()),
                "empty_fraction": float((size == 0).double().mean()),
                "dt_true_fraction": float((~torch.isnan(dt_true[f][test_mask[r]])).double().mean()),
                "dt_support_mean": float(n_support[test_mask[r]].mean()),
                "n_calib_queries": int(calib_mask[r].sum()),
                "n_test_queries": int(test_mask[r].sum()),
            })
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    return (runs.groupby(["score_function", "beta", "alpha"])
            .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                 size_mean=("size_mean", "mean"), size_std=("size_mean", "std"),
                 size_median=("size_median", "mean"), empty_fraction=("empty_fraction", "mean"),
                 dt_true_fraction=("dt_true_fraction", "mean"), dt_support_mean=("dt_support_mean", "mean"),
                 n_runs=("run", "count"), n_calib_queries=("n_calib_queries", "first"),
                 n_test_queries=("n_test_queries", "first"))
            .reset_index())


def select_beta(tuning: pd.DataFrame) -> dict[tuple[str, float], float]:
    """(score function, alpha) -> the beta with the smallest mean set size on valid (smallest beta on ties)."""
    best = {}
    for (f, a), group in tuning.groupby(["score_function", "alpha"]):
        group = group.sort_values(["size_mean", "beta"])
        best[(f, a)] = float(group.iloc[0]["beta"])
    return best


def subsample(triples: torch.Tensor, max_triples: int | None, seed: int) -> torch.Tensor:
    if not max_triples or len(triples) <= max_triples:
        return triples
    keep = np.sort(np.random.default_rng(seed).choice(len(triples), max_triples, replace=False))
    return triples[torch.from_numpy(keep)]


def run_experiment(scorer: ScoreManager, diffusion: SwapDiffusion, cfg: dict[str, Any],
                   n_runs: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(tuning summary on valid, runs on calib/test, summary on calib/test with the selected beta marked)."""
    betas, alphas, fns, seed = cfg["betas"], cfg["alphas"], cfg["score_functions"], cfg["seed"]

    valid = subsample(scorer.triples("valid"), cfg.get("max_valid_triples"), seed)
    print(f"tuning beta on {len(valid)} valid triples")
    tuning = summarize(cp_runs(scorer, diffusion, valid, 0.5, betas, alphas, fns, cfg["tune_runs"], seed))
    best = select_beta(tuning)
    tuning["selected"] = [best[(f, a)] == b for f, b, a in zip(tuning.score_function, tuning.beta, tuning.alpha)]

    calib, test = scorer.triples("calib"), scorer.triples("test")
    pooled = subsample(torch.cat([calib, test]), cfg.get("max_test_triples"), seed)
    print(f"conformal prediction on {len(pooled)} calib + test triples, {n_runs} runs")
    runs = cp_runs(scorer, diffusion, pooled, len(calib) / (len(calib) + len(test)),
                   betas, alphas, fns, n_runs, seed)
    summary = summarize(runs)
    summary["selected"] = [best[(f, a)] == b for f, b, a in zip(summary.score_function, summary.beta, summary.alpha)]
    return tuning, runs, summary


def collect_summaries(output_dir: Path) -> None:
    """Selected beta and beta = 0 rows of every <model>_<learner>_summary.csv into summary.csv."""
    frames = []
    for path in sorted(output_dir.glob("*/*/*_summary.csv")):
        df = pd.read_csv(path)
        model, learner = path.stem.removesuffix("_summary").rsplit("_", 1)
        df = df[df["selected"] | (df["beta"] == 0)]
        for col, value in (("learner", learner), ("model", model), ("dataset", path.parent.name),
                           ("split", path.parent.parent.name)):
            df.insert(0, col, value)
        frames.append(df)
    if frames:
        _write_csv(pd.concat(frames, ignore_index=True), output_dir / "summary.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diffused conformal prediction with the swap rules.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", nargs="+", default=None)
    parser.add_argument("--model", nargs="+", default=None)
    parser.add_argument("--learner", nargs="+", default=None)
    parser.add_argument("--split", nargs="+", choices=tuple(SPLIT_RATIOS), default=None)
    parser.add_argument("--n-runs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_diffusion_config(args.config)
    output_dir = ROOT / cfg.get("output_dir", "results/diffusion")
    rules_dir = ROOT / cfg.get("rules_dir", "rules")
    n_runs = args.n_runs or cfg["n_runs"]

    for dataset in args.dataset or cfg["datasets"]:
        for split in args.split or cfg["splits"]:
            data = DataManager(dataset, ratios=SPLIT_RATIOS[split])
            for model_name in args.model or cfg["models"]:
                try:
                    manager = ModelManager(model_name, data, device=args.device)
                except ValueError as exc:
                    print(f"skipping {split} / {dataset} / {model_name}: {exc}")
                    continue
                if not manager.use_pretrained and not manager.finished_runs():
                    print(f"skipping {split} / {dataset} / {model_name}: no trained model in {manager.run_dir}")
                    continue
                scorer = None
                for learner in args.learner or cfg["learners"]:
                    out = output_dir / data.split_name / dataset
                    stem = f"{model_name}_{learner}"
                    if (out / f"{stem}_summary.csv").exists() and not args.overwrite:
                        print(f"skipping {split} / {dataset} / {stem}: results exist (--overwrite to recompute)")
                        continue
                    pairs = rules_dir / data.split_name / dataset / "swapped_rules" / f"{learner}_swap_pairs.txt"
                    if not pairs.exists():
                        print(f"skipping {split} / {dataset} / {stem}: no {pairs}")
                        continue
                    if scorer is None:
                        scorer = ScoreManager(manager, temperature=cfg["temperature"],
                                              filter_splits=cfg["filter_splits"], batch_size=cfg["batch_size"])
                    rules = read_swap_rules(pairs, read_relation_ids(scorer.folder))
                    if not rules:
                        print(f"skipping {split} / {dataset} / {stem}: no usable swap rules in {pairs}")
                        continue

                    print(f"\n{'=' * 20} {split} / {dataset} / {stem}: {len(rules)} evidence rules {'=' * 20}")
                    diffusion = SwapDiffusion(scorer, rules, cfg["fact_splits"], cache_rows=cfg["cache_rows"],
                                              max_groundings=cfg["max_groundings"], batch_size=cfg["batch_size"])
                    tuning, runs, summary = run_experiment(scorer, diffusion, cfg, n_runs)
                    _write_csv(tuning, out / f"{stem}_tuning.csv")
                    _write_csv(runs, out / f"{stem}_runs.csv")
                    _write_csv(summary, out / f"{stem}_summary.csv")
                    print(summary[summary["selected"] | (summary["beta"] == 0)].to_string(index=False))

    collect_summaries(output_dir)
    print(f"\nselected beta and beta = 0 of every experiment in {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
