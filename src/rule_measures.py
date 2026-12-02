"""Evidence (evc) and exclusion (exc) of every evidence position of the rules (paper, eq. 9-10).

A rule  h(X, Y) <= b_1, ..., b_n  whose body is a path X = u_0, u_1, ..., u_n = Y gives one evidence
rule per body position ell: the evidence atom is b_ell, the known atoms are the others. With the
step matrices of the facts F (oriented along the path)  P_j[u, w] = 1  iff  b_j links u -> w,

    L = P_1 ... P_{ell-1}  (X -> u_ell),     R = P_{ell+1} ... P_n  (u_{ell+1} -> Y)

(the identity when empty), the assignments are  Omega_bar = {(x, u, w, y) : L[x, u] R[w, y] > 0},
counted with multiplicity, and with H the facts of the head and B the facts of b_ell

    |Omega_bar| = sum(L) sum(R)
    N_H   = #{head in F},  N_M = #{b_ell in F},  N_HM = #{both in F} = sum_{(x,y) in H} (L B R)[x, y]
    evc   = N_HM / N_H                                              (H1: a true answer finds evidence)
    exc   = (|Omega_bar| - N_H - N_M + N_HM) / (|Omega_bar| - N_H)  (H2: a wrong candidate does not; CWA)

All counts are on the facts (fact_splits: train and rule, never calib / test), so the measures do
not see the conformal triples. Rules whose body is not a simple path X -> Y are skipped.

The measures are cached per (rule, position) in
    rules/<split>/<dataset>/measures/<learner>_measures.csv
and only the missing ones are computed. Precompute them once per (dataset, learner) before the
diffusion step (the array tasks of one dataset would otherwise compute them in parallel):

    python src/rule_measures.py --dataset wn18 --learner anyburl
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
_ATOM_RE = re.compile(r"([^\s(),]+)\(([^,()]+),([^,()]+)\)")

Step = tuple[int, bool]                    # (relation id, forward along the path)


class FactGraph:
    """Adjacency matrices of the facts, one per relation."""

    def __init__(self, triples: np.ndarray, num_entities: int) -> None:
        self.n = num_entities
        self.adj: dict[int, csr_matrix] = {}
        self.adj_t: dict[int, csr_matrix] = {}
        triples = np.unique(np.asarray(triples, dtype=np.int64), axis=0)
        for rel in np.unique(triples[:, 1]):
            t = triples[triples[:, 1] == rel]
            a = csr_matrix((np.ones(len(t)), (t[:, 0], t[:, 2])), shape=(self.n, self.n))
            self.adj[int(rel)], self.adj_t[int(rel)] = a, a.T.tocsr()

    def step(self, rel: int, forward: bool) -> csr_matrix:
        """P[u, w] = 1 iff the atom links u -> w along the path."""
        m = (self.adj if forward else self.adj_t).get(rel)
        return m if m is not None else csr_matrix((self.n, self.n))


def rule_path(text: str, relation_ids: dict[str, int]) -> tuple[int, list[Step], list[int]] | None:
    """(head relation, body as a path X -> Y, body index of every path step), or None if the body is
    not a simple path from the head's subject to its object (or has an unknown relation)."""
    atoms = _ATOM_RE.findall(text)
    if len(atoms) < 2 or any(rel not in relation_ids for rel, _, _ in atoms):
        return None
    (head_rel, x, y), body = atoms[0], atoms[1:]
    if x == y:
        return None
    remaining, cur, path, order = list(range(len(body))), x, [], []
    while remaining:
        if cur == y:
            return None
        nxt = [i for i in remaining if cur in body[i][1:]]
        if len(nxt) != 1:
            return None
        i = nxt[0]
        rel, a, b = body[i]
        if a == b:
            return None
        forward = a == cur
        path.append((relation_ids[rel], forward))
        order.append(i)
        remaining.remove(i)
        cur = b if forward else a
        if cur == x:
            return None
    return (relation_ids[head_rel], path, order) if cur == y else None


def _sums(graph: FactGraph, steps: list[Step]) -> tuple[np.ndarray, np.ndarray]:
    """(L 1, 1^T L) of the product L of the step matrices (ones if there are no steps)."""
    rows, cols = np.ones(graph.n), np.ones(graph.n)
    for rel, fwd in reversed(steps):
        rows = graph.step(rel, fwd) @ rows
    for rel, fwd in steps:
        cols = graph.step(rel, fwd).T @ cols
    return rows, cols


def _chain_rows(graph: FactGraph, idx: np.ndarray, steps: list[Step]) -> csr_matrix:
    """Rows idx of the product of the step matrices (rows of the identity if there are no steps)."""
    if not steps:
        return csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), graph.n))
    m = graph.step(*steps[0])[idx]
    for rel, fwd in steps[1:]:
        m = m @ graph.step(rel, fwd)
    return m.tocsr()


def measures(graph: FactGraph, head: int, path: list[Step], ell: int, chunk: int = 5000) -> dict[str, float]:
    """evc, exc (CWA) and |Omega_bar| of the evidence rule (head, path, evidence atom path[ell])."""
    left, (b_rel, b_fwd), right = path[:ell], path[ell], path[ell + 1:]
    l_row, l_col = _sums(graph, left)
    r_row, r_col = _sums(graph, right)
    n_all = l_row.sum() * r_row.sum()

    h = graph.step(head, True).tocoo()
    b = graph.step(b_rel, b_fwd).tocoo()
    n_h = (l_row[h.row] * r_col[h.col]).sum()
    n_m = (l_col[b.row] * r_row[b.col]).sum()

    n_hm = 0.0
    right_t = [(rel, not fwd) for rel, fwd in reversed(right)]      # rows of R^T: from Y back
    for i in range(0, len(h.row), chunk):
        u = _chain_rows(graph, h.row[i:i + chunk], left + [(b_rel, b_fwd)])   # (L B)[x, :]
        v = _chain_rows(graph, h.col[i:i + chunk], right_t)                    # R[:, y]^T
        n_hm += u.multiply(v).sum()

    evc = n_hm / n_h if n_h > 0 else 0.0
    exc = (n_all - n_h - n_m + n_hm) / (n_all - n_h) if n_all > n_h else 0.0
    return {"evc": float(evc), "exc": float(exc), "n_assignments": float(n_all)}


def _read_ids(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as f:
        return {name: int(i) for i, name in (line.rstrip("\n").split("\t", 1) for line in f)}


def measures_path(split_name: str, dataset: str, learner: str, rules_dir: str = "rules") -> Path:
    return ROOT / rules_dir / split_name / dataset / "measures" / f"{learner}_measures.csv"


def rule_measures(path_rules: Path, folder: Path, fact_splits: list[str], cache: Path,
                  min_confidence: float = 0.0, max_body_length: int | None = 2,
                  log_every: int = 1000) -> pd.DataFrame:
    """evc / exc of every body position of the variables-only path rules of `path_rules` (confidence
    >= min_confidence, at most max_body_length body atoms), from the cache where available.
    Columns: rule, position (index in the body as written), confidence, evc, exc, n_assignments."""
    from rule_learner import read_rules    # imports PyClause

    relation_ids = _read_ids(folder / "relation_ids.del")
    rules = read_rules(path_rules, min_confidence=min_confidence, max_length=max_body_length,
                       variables_only=True)
    cached = pd.read_csv(cache) if cache.exists() else pd.DataFrame(
        columns=["rule", "position", "evc", "exc", "n_assignments"])
    known = {(r, int(p)): (e, x, n) for r, p, e, x, n in
             zip(cached.rule, cached.position, cached.evc, cached.exc, cached.n_assignments)}

    todo = []
    for rule in rules:
        parsed = rule_path(rule.text, relation_ids)
        if parsed is None:
            continue
        head, path, order = parsed
        for ell, position in enumerate(order):
            todo.append((rule, head, path, ell, position))
    missing = [t for t in todo if (t[0].text, t[4]) not in known]
    print(f"{len(rules)} rules, {len(todo)} evidence positions on paths, {len(missing)} to measure")

    if missing:
        facts = np.concatenate([np.loadtxt(folder / f"{s}.del", dtype=np.int64, delimiter="\t", ndmin=2).reshape(-1, 3)
                                for s in dict.fromkeys(fact_splits)])
        with (folder / "entity_ids.del").open(encoding="utf-8") as f:
            n_entities = sum(1 for _ in f)
        graph = FactGraph(facts, n_entities)
        start = time.time()
        for i, (rule, head, path, ell, position) in enumerate(missing, 1):
            m = measures(graph, head, path, ell)
            known[(rule.text, position)] = (m["evc"], m["exc"], m["n_assignments"])
            if log_every and (i % log_every == 0 or i == len(missing)):
                print(f"  measured {i}/{len(missing)} ({time.time() - start:.0f} s)")
                _save(known, cache)

    rows = [{"rule": rule.text, "position": position, "confidence": rule.confidence,
             "evc": known[(rule.text, position)][0], "exc": known[(rule.text, position)][1],
             "n_assignments": known[(rule.text, position)][2]}
            for rule, _, _, _, position in todo]
    return pd.DataFrame(rows, columns=["rule", "position", "confidence", "evc", "exc", "n_assignments"])


def _save(known: dict, cache: Path) -> None:
    """Atomic write: several processes may update the same cache."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"rule": r, "position": p, "evc": e, "exc": x, "n_assignments": n}
                       for (r, p), (e, x, n) in known.items()])
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, cache)


def main() -> None:
    from conformal import SPLIT_RATIOS
    from data_manager import DataManager
    from diffusion import load_diffusion_config
    from model_manager import write_libkge_split

    parser = argparse.ArgumentParser(description="Precompute evc / exc of the evidence positions of the rules.")
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--learner", nargs="+", default=None)
    parser.add_argument("--split", nargs="+", choices=tuple(SPLIT_RATIOS), default=["original"])
    args = parser.parse_args()

    cfg = load_diffusion_config()
    for dataset in args.dataset:
        for split in args.split:
            data = DataManager(dataset, ratios=SPLIT_RATIOS[split])
            folder = write_libkge_split(data)
            for learner in args.learner or cfg["learners"]:
                path_rules = ROOT / cfg.get("rules_dir", "rules") / data.split_name / dataset / "original_rules" / f"{learner}_rules.txt"
                if not path_rules.exists():
                    print(f"no rules file {path_rules}")
                    continue
                print(f"\n=== {split} / {dataset} / {learner}")
                df = rule_measures(path_rules, folder, cfg["fact_splits"],
                                   measures_path(data.split_name, dataset, learner, cfg.get("rules_dir", "rules")),
                                   cfg.get("min_confidence", 0.0), cfg.get("max_body_length", 2))
                if len(df):
                    print(df[["evc", "exc"]].describe().to_string())


if __name__ == "__main__":
    main()
