"""KGE models (LibKGE): pretrained checkpoints, or trained on the splits of DataManager.

    original split, retrain false  -> download the pretrained LibKGE checkpoint
    otherwise                      -> train from scratch on the DataManager split with the
                                      hyper-parameters of the pretrained LibKGE config

All settings and the checkpoint / config URLs are in configs/models/models.json.

On disk:
    models/pretrained/<dataset>-<model>/{checkpoint.pt, config.yaml}      downloaded once
    models/trained/<split_name>/<dataset>/<model>/<timestamp>/            our training runs
    splits/<split_name>/<dataset>/libkge/                                 the split in LibKGE format
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import yaml
from kge import Config, Dataset
from kge.job import Job
from kge.model import KgeModel

from data_manager import DATA_DIR, DEFAULT_RATIOS, SPLITS, DataManager, Triple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "models" / "models.json"
MAP_FILES = ("entity_ids", "relation_ids", "entity_strings", "relation_strings")


def load_models_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print(f"device {device!r} requested but no GPU available: using the CPU")
        return "cpu"
    return device


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict:
    """kge.util.io.load_checkpoint with weights_only=False: since torch 2.6 torch.load only
    accepts plain tensors by default, while LibKGE checkpoints also store the Config and the
    torch version. The checkpoints are our own runs or the official LibKGE ones."""
    path = Path(path)
    if not path.exists():
        raise IOError(f"Specified checkpoint file {path} does not exist.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if device is not None and "config" in checkpoint:
        checkpoint["config"].set("job.device", device)
    checkpoint["file"] = str(path)
    checkpoint["folder"] = str(path.parent)
    return checkpoint


def _config_from_checkpoint(checkpoint: dict, max_removed: int = 20) -> Config:
    """Config.create_from(checkpoint), dropping the keys of older checkpoints that this LibKGE
    no longer has (e.g. train.loss_reduction) or has with another type (e.g.
    entity_ranking.tie_handling, a string in old checkpoints): they are not needed to score."""
    for _ in range(max_removed):
        try:
            return Config.create_from(checkpoint)
        except (KeyError, ValueError) as exc:
            match = (re.search(r"Key '([^']+)' cannot be set", str(exc))
                     or re.search(r"key '([^']+)' has incorrect type", str(exc)))
            if not match:
                raise
            *parents, last = match.group(1).split(".")
            node = checkpoint["config"].options
            for p in parents:
                node = node.get(p, {})
            if last not in node:
                raise
            del node[last]
    raise RuntimeError("too many unknown keys in the checkpoint config")


def write_libkge_split(data: DataManager, folder: Path | None = None) -> Path:
    """Write the splits of ``data`` as a LibKGE dataset folder (dataset.yaml + <split>.del),
    with the entity / relation ids of the original dataset in kge/data/<dataset>, so
    pretrained and retrained models index entities the same way."""
    folder = folder or data.split_dir / "libkge"
    if (folder / "dataset.yaml").exists():
        return folder

    src = DATA_DIR / data.dataset
    base = yaml.safe_load((src / "dataset.yaml").read_text())["dataset"]

    def read_map(name: str) -> dict[str, int]:
        with (src / base[f"files.{name}.filename"]).open(encoding="utf-8") as f:
            return {s: int(i) for i, s in (line.rstrip("\n").split("\t", 1) for line in f)}

    entity_ids, relation_ids = read_map("entity_ids"), read_map("relation_ids")
    folder.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"name": f"{data.dataset}-{data.split_name}",
                            "num_entities": base["num_entities"],
                            "num_relations": base["num_relations"]}
    for key in MAP_FILES:                            # same id maps as the original dataset
        fname = base.get(f"files.{key}.filename")
        if fname and (src / fname).exists():
            shutil.copy(src / fname, folder / fname)
            meta[f"files.{key}.filename"] = fname
            meta[f"files.{key}.type"] = base[f"files.{key}.type"]
    for split in SPLITS:
        triples = data[split]
        with (folder / f"{split}.del").open("w", encoding="utf-8") as f:
            f.writelines(f"{entity_ids[s]}\t{relation_ids[r]}\t{entity_ids[o]}\n" for s, r, o in triples)
        meta.update({f"files.{split}.filename": f"{split}.del", f"files.{split}.type": "triples",
                     f"files.{split}.split_type": "train" if split in ("train", "rule") else split,
                     f"files.{split}.size": len(triples)})
    (folder / "dataset.yaml").write_text(yaml.dump({"dataset": meta}))
    print(f"LibKGE split written to {folder}")
    return folder


class ModelManager:
    """A LibKGE model (transe, rotate, complex, distmult, conve, rescal) for one DataManager split.

    load() returns the model:
      * original split and retrain false: the pretrained LibKGE checkpoint (downloaded once);
      * otherwise: the latest finished training run on the split, or a new one trained on
        ``train`` with the hyper-parameters of the pretrained config, early-stopped on ``valid``.
    """

    def __init__(
        self,
        model_name: str,
        data: DataManager,
        config_path: str | Path = DEFAULT_CONFIG,
        device: str | None = None,
        retrain: bool | None = None,
        max_epochs: int | None = None,
        overwrite: bool | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config = load_models_config(self.config_path)
        settings = self.config.get("settings", {})

        self.model_name = model_name
        self.data = data
        self.dataset_name = data.dataset
        entry = self.config["models"].get(self.dataset_name, {}).get(model_name)
        if entry is None:
            available = sorted(self.config["models"].get(self.dataset_name, {}))
            raise ValueError(f"{self.config_path} has no {model_name} for {self.dataset_name} "
                             f"(available: {available})")
        self.entry: dict[str, str] = entry

        self.device = resolve_device(device or settings.get("device", "auto"))
        self.retrain = bool(settings.get("retrain", False) if retrain is None else retrain)
        self.max_epochs = settings.get("max_epochs") if max_epochs is None else max_epochs
        self.overwrite = bool(settings.get("overwrite", False) if overwrite is None else overwrite)

        self.pretrained_dir = ROOT / settings.get("pretrained_dir", "models/pretrained") / f"{self.dataset_name}-{model_name}"
        self.run_dir = (ROOT / settings.get("trained_dir", "models/trained")
                        / data.split_name / self.dataset_name / model_name)
        self.model: KgeModel | None = None

    @property
    def use_pretrained(self) -> bool:
        return self.data.split_name == "original_split" and not self.retrain

    # ------------------------------------------------------------------ main entry point
    def load(self) -> KgeModel:
        """The model for this split: pretrained, the latest training run, or a new one."""
        if self.use_pretrained:
            checkpoint = self.download_checkpoint()
        else:
            runs = [] if self.overwrite else self.finished_runs()
            if runs:
                checkpoint = runs[-1]
                print(f"loading the trained model {checkpoint} (set overwrite: true to train again)")
            else:
                checkpoint = self.train()
        self.model = self.load_checkpoint(checkpoint)
        return self.model

    # ------------------------------------------------------------------ building blocks
    def download_checkpoint(self) -> Path:
        return _download(self.entry["url"], self.pretrained_dir / "checkpoint.pt")

    def download_config(self) -> Path:
        return _download(self.entry["config"], self.pretrained_dir / "config.yaml")

    def finished_runs(self) -> list[Path]:
        """Best checkpoints of finished training runs, oldest first. A run is finished when train()
        wrote its FINISHED marker: a run killed by the time limit also has a checkpoint_best.pt."""
        if not self.run_dir.exists():
            return []
        return sorted(p for p in self.run_dir.glob("*/checkpoint_best.pt") if (p.parent / "FINISHED").exists())

    @property
    def libkge_folder(self) -> Path:
        return write_libkge_split(self.data)

    def train(self) -> Path:
        """Train from scratch on the split's train with the pretrained hyper-parameters;
        returns the best checkpoint (by validation on the split's valid)."""
        config = Config()
        config.load(str(self.download_config()))
        config.set("job.type", "train")
        config.set("job.device", self.device)
        config.set("dataset.name", f"{self.dataset_name}-{self.data.split_name}")
        config.set("train.split", "train")
        config.set("valid.split", "valid")
        if self.max_epochs is not None:
            config.set("train.max_epochs", int(self.max_epochs))
        config.folder = str(self.run_dir / time.strftime("%Y%m%d-%H%M%S"))
        if not config.init_folder():
            raise ValueError(f"{config.folder} already exists")

        print(f"training {self.model_name} on {self.libkge_folder} -> {config.folder}")
        dataset = Dataset.create(config, folder=str(self.libkge_folder))
        Job.create(config, dataset).run()

        best = Path(config.checkpoint_file("best"))
        if not best.exists():                           # validation never ran: last checkpoint
            best = Path(config.checkpoint_file(config.last_checkpoint_number()))
        (Path(config.folder) / "FINISHED").write_text(f"{best.name}\n")
        return best

    def load_checkpoint(self, path: str | Path) -> KgeModel:
        checkpoint = load_checkpoint(str(path), device=self.device)
        config = _config_from_checkpoint(checkpoint)
        dataset = Dataset.create(config, preload_data=False, folder=str(self.libkge_folder),
                                 overwrite=Config.Overwrite.Yes)
        model = KgeModel.create_from(checkpoint, dataset=dataset)
        model.eval()
        return model

    def to_ids(self, triples: list[Triple]) -> torch.Tensor:
        """(N, 3) tensor of (s, p, o) ids for string triples, with the model's id maps."""
        if self.model is None:
            self.load()
        dataset = self.model.dataset
        entity = {s: i for i, s in enumerate(dataset.entity_ids())}
        relation = {s: i for i, s in enumerate(dataset.relation_ids())}
        return torch.tensor([[entity[s], relation[r], entity[o]] for s, r, o in triples],
                            dtype=torch.long, device=self.device)

    def __repr__(self) -> str:
        source = "pretrained" if self.use_pretrained else "trained"
        return (f"ModelManager({self.model_name!r}, {self.dataset_name!r}, "
                f"{self.data.split_name}, {source}, device={self.device!r})")


def main() -> None:
    settings = load_models_config().get("settings", {})
    parser = argparse.ArgumentParser(description="Download or train LibKGE models on the DataManager splits.")
    parser.add_argument("--dataset", nargs="+", default=settings.get("datasets"), help="datasets in kge/data")
    parser.add_argument("--model", nargs="+", default=settings.get("models"), help="transe rotate complex ...")
    parser.add_argument("--split", choices=("original", "transductive", "both"), default="both")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default=None, help="override settings.device")
    parser.add_argument("--retrain", action="store_true", help="train also on the original split")
    parser.add_argument("--max-epochs", type=int, default=None, help="override settings.max_epochs")
    parser.add_argument("--download-only", action="store_true",
                        help="only download the pretrained checkpoints and configs (no GPU needed)")
    args = parser.parse_args()

    ratios_list = {"original": [None], "transductive": [DEFAULT_RATIOS],
                   "both": [None, DEFAULT_RATIOS]}[args.split]
    models_cfg = load_models_config(args.config)["models"]

    for dataset in args.dataset:
        for ratios in ratios_list:
            data = DataManager(dataset, ratios=ratios)
            for model_name in args.model:
                if model_name not in models_cfg.get(dataset, {}):
                    print(f"skipping {dataset} / {model_name}: no LibKGE config in {args.config}")
                    continue
                manager = ModelManager(model_name, data, config_path=args.config, device=args.device,
                                       retrain=args.retrain or None, max_epochs=args.max_epochs)
                print(f"\n{'=' * 20} {manager} {'=' * 20}")
                if args.download_only:
                    manager.download_config()
                    manager.download_checkpoint()
                else:
                    manager.load()


if __name__ == "__main__":
    main()
