"""Diffused conformal prediction with rule evidence, for a sweep of (tau_evc, top_k, aggregation).

Rules.  Every variables-only rule of rules/<split>/<dataset>/original_rules/<learner>_rules.txt
whose body is a path X -> Y (at most max_body_length atoms, confidence >= min_confidence)
    rho = h <= b_1, ..., b_n
gives n evidence positions (rho, ell): every body atom b_ell can be the evidence atom (the atom
"swapped" with the head), whether or not the swapped rule b_ell <= ..., h, ... was learned. Every
position has its evidence evc_ell and exclusion exc_ell on the facts (src/rule_measures.py, eq. 9-10).
A setting (tau, k):
    1. keeps the positions with evc_ell >= tau and exc_ell >= tau_exc;
    2. per head relation, keeps the k rules (k = 0: all) with the largest best evc_ell * exc_ell
       over their kept positions, with all their kept positions.
The rule confidence (forward direction) and the confidence of the swapped rule (backward) are not used.

Diffusing term.  For a query (k, r, ?) or (?, r, k) and a candidate c, the query atom is
a = r(k, c) or r(c, k). For an evidence position (rho, ell) with head relation r, its assignments
are the groundings sigma of the body with the head mapped to a and every body atom except b_ell
being a fact (fact_splits); the evidence atom is free. Its score is
    S~(b) = 0                     if b is a fact
    S~(b) = s(P(b))               otherwise, with P the model's softmax over the answers of the
                                  query of b anchored on the query's known side, (u, b, ?) or
                                  (?, b, w), filtered by the facts, and s the score function
                                  (1-p: 1 - P(b);  aps: mass of the answers at least as probable)
and the evidence atom equal to the query atom itself is dropped (circular evidence). Then
    DT_{rho,ell}(a) = mean of S~ over the distinct evidence atoms of (rho, ell) for a
    DT_rho(a)       = mean of DT_{rho,ell}(a) over the positions with evidence for a
and the rules of the setting with evidence for a, weight w_rho = the largest evc_ell of its kept
positions, ev_rho = 1 - DT_rho, are
aggregated as
    weighted:  DT(a) = sum_rho w DT_rho / sum_rho w
    max:       DT(a) = 1 - max_rho w ev_rho
    noisy_or:  DT(a) = prod_rho (1 - w ev_rho)                 (= 1 - noisy-OR of w ev_rho)
    S_hat(a)  = (1 - beta) S(a) + beta DT(a),   S_hat(a) = S(a) if no rule has evidence for a.
The groundings are computed once per query; each rule is added to every setting that uses it.

beta is chosen on the validation triples, for every setting, score function and alpha: split CP
on random halves of valid (tune_runs runs), smallest mean set size (any beta keeps the coverage
guarantee). The final runs on the pooled calib + test triples report every (setting, beta); the
selected beta of each setting is marked (`selected`), and so is the single (setting, beta) with the
smallest valid size per score function and alpha (`selected_config`).

Results: <output_dir>/<split>/<dataset>/<model>_<learner>_tuning.csv   valid, mean per (setting, beta)
         <output_dir>/<split>/<dataset>/<model>_<learner>_runs.csv     calib/test, one row per run
         <output_dir>/<split>/<dataset>/<model>_<learner>_summary.csv  mean and std over the runs
         <output_dir>/summary.csv        selected beta and beta = 0 of every experiment and setting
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

AGGREGATIONS = ("weighted", "max", "noisy_or")

AtomT = tuple[int, str, str]                       # (relation id, subject variable, object variable)
Selection = tuple[float, int]                      # (tau_evc, top_k), top_k = 0: all rules
Setting = tuple[float, int, str]                   # (tau_evc, top_k, aggregation)
DTs = dict[Setting, dict[str, tuple[torch.Tensor, torch.Tensor]]]   # setting -> fn -> (ids, DT)


def load_diffusion_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class EvidenceRule:
    head: AtomT
    body: tuple[AtomT, ...]
    position: int                                  # index of the evidence atom in the body
    evc: float                                     # evidence of this position (eq. 9)
    exc: float                                     # exclusion of this position (eq. 10)
    text: str                                      # the rule: its positions share it

    @property
    def evidence(self) -> AtomT:
        return self.body[self.position]


def _parse_rule(text: str, position: int, evc: float, exc: float,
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
    return EvidenceRule(parsed[0], tuple(parsed[1:]), position, evc, exc, text)


def evidence_rules(measures: pd.DataFrame, relation_ids: dict[str, int]) -> list[EvidenceRule]:
    """Every measured body position (src/rule_measures.py: rule, position, evc, exc); no swap partner needed."""
    out = [_parse_rule(r, int(p), float(e), float(x), relation_ids)
           for r, p, e, x in zip(measures.rule, measures.position, measures.evc, measures.exc)]
    return [r for r in out if r is not None]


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


class RuleDiffusion:
    """DT of every candidate of a query from the evidence rules, for every setting
    (tau_evc, top_k, aggregation)."""

    def __init__(self, scorer: ScoreManager, rules: list[EvidenceRule], fact_splits: list[str],
                 tau_evcs: list[float], tau_exc: float, top_ks: list[int | None], aggregations: list[str],
                 cache_rows: int = 1000, max_groundings: int = 100_000, batch_size: int = 64) -> None:
        self.model = scorer.model
        self.device = scorer.device
        self.n = scorer.num_entities
        self.temperature = scorer.temperature
        unknown = set(aggregations) - set(AGGREGATIONS)
        if unknown:
            raise ValueError(f"unknown aggregations {sorted(unknown)}, expected {AGGREGATIONS}")
        self.selections: list[Selection] = [(float(t), int(k or 0)) for t in sorted(set(tau_evcs))
                                            for k in sorted({int(k or 0) for k in top_ks})]
        self.aggregations = list(aggregations)
        self.settings: list[Setting] = [(t, k, a) for t, k in self.selections for a in self.aggregations]
        self.cache_rows, self.max_groundings, self.batch_size = cache_rows, max_groundings, batch_size

        facts = {tuple(t) for split in dict.fromkeys(fact_splits) for t in scorer.triples(split).tolist()}
        self.facts = facts
        self.out: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        self.inn: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for s, p, o in facts:
            self.out[p][s].append(o)
            self.inn[p][o].append(s)

        # evidence position -> selections that use it; (rule text, selection) -> weight of the rule
        self.active, self.weight = self._select(rules, self.selections, tau_exc)
        self.rules = [r for r in rules if self.active.get(r)]
        self.rules_by_head: dict[int, list[EvidenceRule]] = defaultdict(list)
        for rule in self.rules:
            self.rules_by_head[rule.head[0]].append(rule)
        self._rows: OrderedDict[tuple[int, str, int], dict[str, torch.Tensor]] = OrderedDict()
        # (rule, direction) -> {(candidate, values of the evidence variables on the candidate's side)}
        self._free_side: dict[tuple[EvidenceRule, str], set[tuple[int, tuple[int, ...]]]] = {}

    @staticmethod
    def _select(rules: list[EvidenceRule], selections: list[Selection], tau_exc: float
                ) -> tuple[dict[EvidenceRule, list[Selection]], dict[tuple[str, Selection], float]]:
        """For every selection (tau, k): the positions with evc >= tau and exc >= tau_exc, then per head
        relation the k rules (k = 0: all) with the largest best evc * exc over their kept positions.
        Returns position -> selections that use it, and (rule, selection) -> weight (largest kept evc)."""
        active: dict[EvidenceRule, list[Selection]] = defaultdict(list)
        weight: dict[tuple[str, Selection], float] = {}
        for tau, k in selections:
            kept: dict[str, list[EvidenceRule]] = defaultdict(list)
            for r in rules:
                if r.evc >= tau and r.exc >= tau_exc and r.evc > 0:
                    kept[r.text].append(r)
            by_head: dict[int, list[tuple[float, str]]] = defaultdict(list)
            for text, positions in kept.items():
                by_head[positions[0].head[0]].append((max(p.evc * p.exc for p in positions), text))
            for items in by_head.values():
                items.sort(key=lambda t: (-t[0], t[1]))
                for _, text in items[:k] if k else items:
                    weight[(text, (tau, k))] = max(p.evc for p in kept[text])
                    for p in kept[text]:
                        active[p].append((tau, k))
        return active, weight

    def n_rules(self, selection: Selection) -> int:
        """Rules used by this (tau_evc, top_k), every one with its kept positions."""
        return sum(s == selection for (_, s) in self.weight)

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
    @staticmethod
    def _connected(atoms: list[AtomT], start: str) -> list[AtomT]:
        """The atoms linked to the variable `start` through shared variables."""
        reached, piece, rest = {start}, [], list(atoms)
        changed = True
        while changed:
            changed = False
            for atom in list(rest):
                if atom[1] in reached or atom[2] in reached:
                    piece.append(atom)
                    rest.remove(atom)
                    reached.update(atom[1:])
                    changed = True
        return piece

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

    def rule_term(self, rule: EvidenceRule, entity: int, relation: int, direction: str
                  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | None:
        """(candidates with evidence, fn -> DT_rho of those candidates), or None."""
        hs, ho = rule.head[1], rule.head[2]
        known, free = (hs, ho) if direction == "o" else (ho, hs)
        ev_rel, ea, eb = rule.evidence
        fact_atoms = [a for i, a in enumerate(rule.body) if i != rule.position]
        groundings = islice(self._ground(fact_atoms, {known: entity}), self.max_groundings)

        if not any(free in a[1:] for a in fact_atoms):
            # the candidate only appears in the evidence atom: a whole S~ row per grounding
            if free not in (ea, eb):
                return None
            other = eb if ea == free else ea
            ev_dir = "s" if ea == free else "o"          # free at the subject: query (?, ev_rel, z)
            zs = {g[other] for g in groundings if other in g}
            if ev_rel == relation and ev_dir == direction:
                zs.discard(entity)                       # the evidence atom is the query atom
            if not zs:
                return None
            zs = sorted(zs)
            rows = self.rows(ev_rel, ev_dir, zs)
            idx = torch.arange(self.n)
            terms = {fn: rows[fn].double().mean(0) for fn in SCORE_FUNCTIONS}
            if ev_rel == relation and ev_dir != direction and entity in zs:
                # the evidence atom of candidate c = entity with z = entity is the query atom r(entity, entity)
                others = [i for i, z in enumerate(zs) if z != entity]
                if others:
                    for fn in SCORE_FUNCTIONS:
                        terms[fn][entity] = rows[fn][others, entity].double().mean()
                else:
                    keep = idx != entity
                    idx, terms = idx[keep], {fn: v[keep] for fn, v in terms.items()}
            return idx, terms

        # the candidate is bound by the facts: distinct evidence atoms (u, w) per candidate
        atoms_by_c: dict[int, set[tuple[int, int]]] = defaultdict(set)

        def add(c: int, u: int, w: int) -> None:
            query_atom = (entity, c) if direction == "o" else (c, entity)
            if not (ev_rel == relation and (u, w) == query_atom):
                atoms_by_c[c].add((u, w))

        free_side = self._connected(fact_atoms, free)
        ev_dir = "o"           # evidence query anchored on the query's known side: (u, ev, ?) or (?, ev, w)
        if any(known in a[1:] for a in free_side):
            # one piece: X and Y are linked by facts, ground everything from X = entity
            for g in groundings:
                if ea not in g or eb not in g:
                    return None
                add(g[free], g[ea], g[eb])
        else:
            # two pieces linked only through the evidence atom: the X side is grounded from
            # X = entity (per query), the Y side from the facts alone (once per rule, cached)
            known_side = [a for a in fact_atoms if a not in free_side]
            left_vars = {known} | {v for a in known_side for v in a[1:]}
            right_vars = {free} | {v for a in free_side for v in a[1:]}
            ev_left = [v for v in (ea, eb) if v in left_vars]
            ev_right = [v for v in (ea, eb) if v not in left_vars]
            if eb in left_vars and ea not in left_vars:
                ev_dir = "s"
            if not all(v in right_vars for v in ev_right):
                return None
            left = {tuple(g[v] for v in ev_left)
                    for g in islice(self._ground(known_side, {known: entity}), self.max_groundings)}
            if not left:
                return None
            key = (rule, direction)
            if key not in self._free_side:
                self._free_side[key] = {(g[free], tuple(g[v] for v in ev_right))
                                        for g in islice(self._ground(free_side, {}), self.max_groundings)}
            n_pairs = 0
            for c, right in self._free_side[key]:
                for lv in left:
                    values = dict(zip(ev_left, lv)) | dict(zip(ev_right, right))
                    add(c, values[ea], values[eb])
                    n_pairs += 1
                if n_pairs >= self.max_groundings:
                    break
        if not atoms_by_c:
            return None
        # ev_dir "o": row of (u, ev, ?) read at w;  "s": row of (?, ev, w) read at u
        anchors = sorted({(u if ev_dir == "o" else w) for atoms in atoms_by_c.values() for u, w in atoms})
        a_index = {e: i for i, e in enumerate(anchors)}
        rows = self.rows(ev_rel, ev_dir, anchors)
        cand, ui, wi = [], [], []
        for c, atoms in atoms_by_c.items():
            for u, w in atoms:
                anchor, target = (u, w) if ev_dir == "o" else (w, u)
                cand.append(c)
                ui.append(a_index[anchor])
                wi.append(target)
        cand_t, ui_t, wi_t = torch.tensor(cand), torch.tensor(ui), torch.tensor(wi)
        counts = torch.zeros(self.n, dtype=torch.float64).index_add_(0, cand_t, torch.ones(len(cand), dtype=torch.float64))
        idx = torch.nonzero(counts > 0).squeeze(1)
        terms = {}
        for fn in SCORE_FUNCTIONS:
            sums = torch.zeros(self.n, dtype=torch.float64).index_add_(0, cand_t, rows[fn][ui_t, wi_t].double())
            terms[fn] = sums[idx] / counts[idx]
        return idx, terms

    def dt(self, entity: int, relation: int, direction: str) -> DTs:
        """setting -> fn -> (candidate ids with evidence, DT of those candidates) for the query
        (entity, relation, ?) ("o") or (?, relation, entity) ("s")."""
        # DT_rho: mean over the positions of the rule that have evidence
        per_rule: dict[str, list[tuple[EvidenceRule, tuple[torch.Tensor, dict[str, torch.Tensor]]]]] = defaultdict(list)
        for rule in self.rules_by_head.get(relation, ()):
            term = self.rule_term(rule, entity, relation, direction)
            if term is not None:
                per_rule[rule.text].append((rule, term))

        zeros = lambda: torch.zeros(self.n, dtype=torch.float64)        # noqa: E731
        count = {s: zeros() for s in self.selections}                    # rules with evidence
        wsum = {s: zeros() for s in self.selections}
        num = {(s, fn): zeros() for s in self.selections for fn in SCORE_FUNCTIONS}
        amax = {(s, fn): zeros() for s in self.selections for fn in SCORE_FUNCTIONS}
        prod = {(s, fn): torch.ones(self.n, dtype=torch.float64) for s in self.selections for fn in SCORE_FUNCTIONS}
        for text, items in per_rule.items():
            for s in dict.fromkeys(sel for rule, _ in items for sel in self.active[rule]):
                n_pos, sums = zeros(), {fn: zeros() for fn in SCORE_FUNCTIONS}
                for rule, (idx, values) in items:
                    if s in self.active[rule]:              # positions kept by this selection
                        n_pos[idx] += 1
                        for fn in SCORE_FUNCTIONS:
                            sums[fn][idx] += values[fn]
                idx = torch.nonzero(n_pos > 0).squeeze(1)
                w = self.weight[(text, s)]
                count[s][idx] += 1
                wsum[s][idx] += w
                for fn in SCORE_FUNCTIONS:
                    dt_rho = sums[fn][idx] / n_pos[idx]
                    ev = w * (1 - dt_rho).clamp(0.0, 1.0)
                    num[(s, fn)][idx] += w * dt_rho
                    amax[(s, fn)][idx] = torch.maximum(amax[(s, fn)][idx], ev)
                    prod[(s, fn)][idx] *= 1 - ev

        out: DTs = {}
        for s in self.selections:
            idx = torch.nonzero(count[s] > 0).squeeze(1)
            for agg in self.aggregations:
                vals = {}
                for fn in SCORE_FUNCTIONS:
                    if agg == "weighted":
                        v = num[(s, fn)][idx] / wsum[s][idx]
                    elif agg == "max":
                        v = 1 - amax[(s, fn)][idx]
                    else:
                        v = prod[(s, fn)][idx]
                    vals[fn] = (idx, v.float())
                out[(*s, agg)] = vals
        return out


# ---------------------------------------------------------------------------------- conformal
def _diffuse(base: torch.Tensor, dt: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.where(torch.isnan(dt), base, (1 - beta) * base + beta * dt)


@torch.no_grad()
def cp_runs(scorer: ScoreManager, diffusion: RuleDiffusion, triples: torch.Tensor, calib_fraction: float,
            betas: list[float], alphas: list[float], score_functions: list[str], n_runs: int, seed: int,
            log_every: int = 500) -> pd.DataFrame:
    """Split CP with S_hat on `triples`, re-partitioned n_runs times (a fraction calib_fraction of
    the triples calibrates). One row per (run, setting, score function, beta, alpha)."""
    settings = diffusion.settings
    n_triples = len(triples)
    n_calib = int(round(calib_fraction * n_triples))
    n_queries = 2 * n_triples

    # pass 1: true-answer statistics and the DT of every query and setting (sparse)
    p_true = torch.empty(n_queries, dtype=torch.float64)
    above_true = torch.empty(n_queries, dtype=torch.float64)
    dt_true = {(t, f): torch.full((n_queries,), float("nan"), dtype=torch.float64)
               for t in settings for f in score_functions}
    n_support = {t: torch.zeros(n_queries) for t in settings}
    dt_sparse: list[DTs] = [{} for _ in range(n_queries)]
    for offset, true, probs, _ in scorer.batches(triples):
        above = mass_above(probs)
        p_true[offset:offset + len(true)] = probs.gather(1, true[:, None]).squeeze(1).double().cpu()
        above_true[offset:offset + len(true)] = above.gather(1, true[:, None]).squeeze(1).cpu()
        direction = "o" if offset < n_triples else "s"
        for i, answer in enumerate(true.tolist()):
            j = offset + i
            s, p, o = triples[j % n_triples].tolist()
            dts = diffusion.dt(s if direction == "o" else o, p, direction)
            dt_sparse[j] = dts
            for t in settings:
                for f in score_functions:
                    idx, val = dts[t][f]
                    hit = (idx == answer).nonzero()
                    if len(hit):
                        dt_true[(t, f)][j] = float(val[hit[0, 0]])
                n_support[t][j] = len(dts[t][score_functions[0]][0])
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
    true_scores = {(t, f, b): _diffuse(base_true[f], dt_true[(t, f)].expand(n_runs, -1), b)
                   for t in settings for f in score_functions for b in betas}
    cp_thresholds = {(t, f, b, a): torch.tensor([conformal_threshold(true_scores[(t, f, b)][r][calib_mask[r]], a)
                                                 for r in range(n_runs)], dtype=torch.float64)
                     for t in settings for f in score_functions for b in betas for a in alphas}

    # pass 2: set sizes of every query under every conformal threshold
    sizes = {key: torch.empty(n_runs, n_queries, dtype=torch.long) for key in cp_thresholds}
    for offset, true, probs, candidates in scorer.batches(triples):
        batch = range(offset, offset + len(true))
        probs = probs.double()
        above = mass_above(probs)
        for f in score_functions:
            bases = [1 - probs] if f == "1-p" else None
            for t in settings:
                dt = torch.full_like(probs, float("nan"))
                for i, j in enumerate(batch):
                    idx, val = dt_sparse[j][t][f]
                    dt[i, idx.to(probs.device)] = val.to(probs.device, torch.float64)
                for r in range(n_runs):
                    base = bases[0] if f == "1-p" else \
                        above + noise[r, offset:offset + len(true)].to(probs.device)[:, None] * probs
                    for b in betas:
                        hat = _diffuse(base, dt, b)
                        for a in alphas:
                            inside = (hat <= float(cp_thresholds[(t, f, b, a)][r])) & candidates
                            sizes[(t, f, b, a)][r, offset:offset + len(true)] = inside.sum(1).cpu()

    rows = []
    for (t, f, b, a), thr in cp_thresholds.items():
        for r in range(n_runs):
            covered = true_scores[(t, f, b)][r][test_mask[r]] <= thr[r]
            size = sizes[(t, f, b, a)][r][test_mask[r]].double()
            rows.append({
                "run": r, "seed": seed + r, "tau_evc": t[0], "top_k": t[1], "aggregation": t[2],
                "n_rules": diffusion.n_rules(t[:2]),
                "score_function": f, "beta": b, "alpha": a,
                "threshold": float(thr[r]),
                "coverage": float(covered.double().mean()),
                "size_mean": float(size.mean()),
                "size_median": float(size.median()),
                "empty_fraction": float((size == 0).double().mean()),
                "dt_true_fraction": float((~torch.isnan(dt_true[(t, f)][test_mask[r]])).double().mean()),
                "dt_support_mean": float(n_support[t][test_mask[r]].mean()),
                "n_calib_queries": int(calib_mask[r].sum()),
                "n_test_queries": int(test_mask[r].sum()),
            })
    return pd.DataFrame(rows)


SETTING = ["tau_evc", "top_k", "aggregation"]
GROUP = [*SETTING, "n_rules", "score_function", "beta", "alpha"]


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    return (runs.groupby(GROUP)
            .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                 size_mean=("size_mean", "mean"), size_std=("size_mean", "std"),
                 size_median=("size_median", "mean"), empty_fraction=("empty_fraction", "mean"),
                 dt_true_fraction=("dt_true_fraction", "mean"), dt_support_mean=("dt_support_mean", "mean"),
                 n_runs=("run", "count"), n_calib_queries=("n_calib_queries", "first"),
                 n_test_queries=("n_test_queries", "first"))
            .reset_index())


def select_beta(tuning: pd.DataFrame) -> dict[tuple, float]:
    """(setting, score function, alpha) -> beta with the smallest mean set size on valid (smallest beta on ties)."""
    best = {}
    for key, group in tuning.groupby([*SETTING, "score_function", "alpha"]):
        best[key] = float(group.sort_values(["size_mean", "beta"]).iloc[0]["beta"])
    return best


def select_config(tuning: pd.DataFrame) -> dict[tuple, tuple]:
    """(score function, alpha) -> the (setting, beta) with the smallest mean set size on valid
    (ties: smaller beta, then higher tau_evc, smaller top_k)."""
    best = {}
    for key, group in tuning.groupby(["score_function", "alpha"]):
        row = group.sort_values(["size_mean", "beta", "tau_evc", "top_k"],
                                ascending=[True, True, False, True]).iloc[0]
        best[key] = (row["tau_evc"], row["top_k"], row["aggregation"], row["beta"])
    return best


def _mark(df: pd.DataFrame, best: dict, config: dict) -> pd.DataFrame:
    keys = list(zip(df.tau_evc, df.top_k, df.aggregation, df.score_function, df.alpha))
    df["selected"] = [best[k] == b for k, b in zip(keys, df.beta)]
    df["selected_config"] = [config[(f, a)] == (t, k, g, b)
                             for (t, k, g, f, a), b in zip(keys, df.beta)]
    return df


def subsample(triples: torch.Tensor, max_triples: int | None, seed: int) -> torch.Tensor:
    if not max_triples or len(triples) <= max_triples:
        return triples
    keep = np.sort(np.random.default_rng(seed).choice(len(triples), max_triples, replace=False))
    return triples[torch.from_numpy(keep)]


def run_experiment(scorer: ScoreManager, diffusion: RuleDiffusion, cfg: dict[str, Any],
                   n_runs: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(tuning summary on valid, runs on calib/test, summary on calib/test with the selected beta marked)."""
    betas, alphas, fns, seed = cfg["betas"], cfg["alphas"], cfg["score_functions"], cfg["seed"]

    valid = subsample(scorer.triples("valid"), cfg.get("max_valid_triples"), seed)
    print(f"tuning beta on {len(valid)} valid triples")
    tuning = summarize(cp_runs(scorer, diffusion, valid, 0.5, betas, alphas, fns, cfg["tune_runs"], seed))
    best, config = select_beta(tuning), select_config(tuning)

    calib, test = scorer.triples("calib"), scorer.triples("test")
    pooled = subsample(torch.cat([calib, test]), cfg.get("max_test_triples"), seed)
    print(f"conformal prediction on {len(pooled)} calib + test triples, {n_runs} runs")
    runs = cp_runs(scorer, diffusion, pooled, len(calib) / (len(calib) + len(test)),
                   betas, alphas, fns, n_runs, seed)
    return _mark(tuning, best, config), runs, _mark(summarize(runs), best, config)


def build_diffusion(scorer: ScoreManager, data: DataManager, learner: str, cfg: dict[str, Any]) -> RuleDiffusion | None:
    """RuleDiffusion with the evidence rules of `learner` on this split, or None if there are none."""
    path_rules = ROOT / cfg.get("rules_dir", "rules") / data.split_name / data.dataset / "original_rules" / f"{learner}_rules.txt"
    if not path_rules.exists():
        print(f"no rules file {path_rules} (run the rules step of src/pipeline.py)")
        return None
    from rule_measures import measures_path, rule_measures

    measures = rule_measures(path_rules, scorer.folder, cfg["fact_splits"],
                             measures_path(data.split_name, data.dataset, learner, cfg.get("rules_dir", "rules")),
                             cfg.get("min_confidence", 0.0), cfg.get("max_body_length", 2))
    rules = evidence_rules(measures, read_relation_ids(scorer.folder))
    if not rules:
        print(f"no variables-only path rules in {path_rules}")
        return None
    diffusion = RuleDiffusion(scorer, rules, cfg["fact_splits"], cfg["tau_evcs"], cfg["tau_exc"],
                              cfg["top_ks"], cfg["aggregations"], cache_rows=cfg["cache_rows"],
                              max_groundings=cfg["max_groundings"], batch_size=cfg["batch_size"])
    print("rules per (tau_evc, top_k): "
          + ", ".join(f"({t:g}, {k or 'all'}): {diffusion.n_rules((t, k))}" for t, k in diffusion.selections))
    return diffusion


def run_and_save(scorer: ScoreManager, data: DataManager, model_name: str, learner: str,
                 cfg: dict[str, Any], n_runs: int, overwrite: bool) -> None:
    out = ROOT / cfg.get("output_dir", "results/diffusion") / data.split_name / data.dataset
    stem = f"{model_name}_{learner}"
    if (out / f"{stem}_summary.csv").exists() and not overwrite:
        print(f"diffusion results exist: {out / f'{stem}_summary.csv'} (--overwrite to recompute)")
        return
    diffusion = build_diffusion(scorer, data, learner, cfg)
    if diffusion is None:
        return
    tuning, runs, summary = run_experiment(scorer, diffusion, cfg, n_runs)
    _write_csv(tuning, out / f"{stem}_tuning.csv")
    _write_csv(runs, out / f"{stem}_runs.csv")
    _write_csv(summary, out / f"{stem}_summary.csv")
    print(summary[summary["selected"] | (summary["beta"] == 0)].to_string(index=False))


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
    parser = argparse.ArgumentParser(description="Diffused conformal prediction with rule evidence.")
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
                scorer = ScoreManager(manager, temperature=cfg["temperature"],
                                      filter_splits=cfg["filter_splits"], batch_size=cfg["batch_size"])
                for learner in args.learner or cfg["learners"]:
                    print(f"\n{'=' * 20} {split} / {dataset} / {model_name} / {learner} {'=' * 20}")
                    run_and_save(scorer, data, model_name, learner, cfg, n_runs, args.overwrite)

    collect_summaries(ROOT / cfg.get("output_dir", "results/diffusion"))


if __name__ == "__main__":
    main()
