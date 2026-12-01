"""From KGE scores to probabilities over the filtered candidate entities.

Every triple (s, p, o) gives two queries: (s, p, ?) with answer o (direction "o") and
(?, p, o) with answer s (direction "s"). For a query q the candidates are all entities
except the known answers of q (the triples of ``filter_splits``), the true answer being
always kept. The probability distribution is a softmax of the model scores over the
candidates:  P(e | q) = exp(f(q, e) / T) / sum_{e' candidate} exp(f(q, e') / T),
and 0 for the filtered entities.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from data_manager import SPLITS
from model_manager import ModelManager

DIRECTIONS = ("o", "s")


def read_del(path: Path) -> torch.Tensor:
    """(N, 3) long tensor of (s, p, o) ids from a LibKGE .del file."""
    array = np.loadtxt(path, dtype=np.int64, delimiter="\t", ndmin=2).reshape(-1, 3)
    return torch.from_numpy(array)


class ScoreManager:
    """Filtered probabilities of a ModelManager's model for the queries of a split."""

    def __init__(
        self,
        model_manager: ModelManager,
        temperature: float = 1.0,
        filter_splits: tuple[str, ...] | list[str] = SPLITS,
        batch_size: int = 256,
    ) -> None:
        self.model_manager = model_manager
        self.model = model_manager.model or model_manager.load()
        self.device = model_manager.device
        self.folder = model_manager.libkge_folder
        self.num_entities = self.model.dataset.num_entities()
        self.temperature = float(temperature)
        self.batch_size = int(batch_size)
        self.filter_splits = tuple(filter_splits)

        # known[direction][(given entity, relation)] = known answers
        self.known: dict[str, dict[tuple[int, int], list[int]]] = {"o": defaultdict(list), "s": defaultdict(list)}
        for split in dict.fromkeys(self.filter_splits):          # unique, order kept
            for s, p, o in self.triples(split).tolist():
                self.known["o"][(s, p)].append(o)
                self.known["s"][(o, p)].append(s)

    def triples(self, split: str) -> torch.Tensor:
        """(N, 3) ids of a DataManager split, from the LibKGE folder."""
        return read_del(self.folder / f"{split}.del")

    @torch.no_grad()
    def probabilities(self, given: torch.Tensor, relation: torch.Tensor, true: torch.Tensor,
                      direction: str) -> tuple[torch.Tensor, torch.Tensor]:
        """(probs, candidate mask), both (B, num_entities), on the model's device.
        Filtered entities have probability 0 and mask False; the true answer is a candidate."""
        given, relation, true = (t.to(self.device) for t in (given, relation, true))
        scores = self.model.score_sp(given, relation) if direction == "o" else self.model.score_po(relation, given)
        scores = scores.float() / self.temperature

        rows, cols = [], []
        for i, key in enumerate(zip(given.tolist(), relation.tolist())):
            answers = self.known[direction].get(key, ())
            rows.extend([i] * len(answers))
            cols.extend(answers)
        candidates = torch.ones_like(scores, dtype=torch.bool)
        if rows:
            candidates[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)] = False
        candidates[torch.arange(len(true), device=self.device), true] = True

        scores = scores.masked_fill(~candidates, float("-inf"))
        return torch.softmax(scores, dim=1), candidates

    def batches(self, triples: torch.Tensor) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """(query offset, true answers, probs, candidate mask) per batch of queries.

        Queries are numbered direction "o" for all triples first, then direction "s":
        query j < N is (s_j, p_j, ?) and query N + j is (?, p_j, o_j)."""
        n = len(triples)
        for d, direction in enumerate(DIRECTIONS):
            for start in range(0, n, self.batch_size):
                s, p, o = triples[start:start + self.batch_size].T
                given, true = (s, o) if direction == "o" else (o, s)
                probs, candidates = self.probabilities(given, p, true, direction)
                yield d * n + start, true.to(self.device), probs, candidates

    def __repr__(self) -> str:
        return (f"ScoreManager({self.model_manager!r}, T={self.temperature}, "
                f"filter={list(self.filter_splits)})")
