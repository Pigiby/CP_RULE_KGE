# CP_RULE_KGE

Rule learning on knowledge graphs with [PyClause](https://github.com/symbolic-kg/PyClause) (AMIE or AnyBURL), using the datasets of [LibKGE](https://github.com/uma-pi1/kge).

`kge/` and `PyClause/` are **not** part of this repository (they are in `.gitignore`). Clone and install them inside the repo root as described below.

## Requirements

- Python ≥ 3.10
- Java (for AMIE / AnyBURL): check with `java -version`, on macOS install with `brew install openjdk`
- A C++ compiler with OpenMP support (needed to build PyClause, see below)

## 1. Create a virtual environment

```bash
git clone <this-repo-url> CP_RULE_KGE
cd CP_RULE_KGE

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pyyaml
```

If conda is active, run `conda deactivate` first so the venv is not built on top of it.

## 2. Install LibKGE

```bash
git clone https://github.com/uma-pi1/kge.git
cd kge
python -m pip install -e .
cd ..
```

## 3. Download the datasets

The datasets live in `kge/data/`. Each dataset is a folder with `train.txt`, `valid.txt` and `test.txt` (tab-separated `subject relation object`), plus files produced by LibKGE's preprocessing.

You can choose which datasets to download.

**Only one dataset** (e.g. WN18RR, the one used by default here):

```bash
cd kge/data
curl -O https://web.informatik.uni-mannheim.de/pi1/kge-datasets/wnrr.tar.gz
tar xvf wnrr.tar.gz
python preprocess/preprocess_default.py wnrr
cd ../..
```

Replace `wnrr` with any of the datasets below. Note that `fb15k` and `wn18` also need the `train.txt`/`valid.txt`/`test.txt` symlinks created in `download_all.sh`, so for those two it is easier to use the script.

**All datasets** (FB15k, FB15k-237, WN18, WN18RR, YAGO3-10):

```bash
cd kge/data
sh download_all.sh
cd ../..
```

To download only some of them with the script, delete or comment out the blocks of the datasets you don't want in `kge/data/download_all.sh`. Each dataset has its own block, starting with a comment such as `# wnrr`. Datasets that are already present are skipped.

| Folder | Dataset |
|---|---|
| `fb15k` | FB15k |
| `fb15k-237` | FB15k-237 |
| `wn18` | WN18 |
| `wnrr` | WN18RR |
| `yago3-10` | YAGO3-10 |

## 4. Install PyClause

```bash
git clone https://github.com/symbolic-kg/PyClause
python -m pip install ./PyClause
```

### macOS: `clang++: error: unsupported option '-fopenmp'`

Apple's `clang++` has no OpenMP support. Build with Homebrew's LLVM instead:

```bash
brew install llvm libomp

export CC="$(brew --prefix llvm)/bin/clang"
export CXX="$(brew --prefix llvm)/bin/clang++"
export CPPFLAGS="-I$(brew --prefix libomp)/include"
export LDFLAGS="-L$(brew --prefix libomp)/lib -L$(brew --prefix llvm)/lib -Wl,-rpath,$(brew --prefix libomp)/lib"

python -m pip install --no-cache-dir ./PyClause
```

If importing `c_clause` then fails with `Library not loaded: libomp.dylib`, also run `export DYLD_LIBRARY_PATH="$(brew --prefix libomp)/lib"`.

### Check the installation

```bash
python -c "from clause import Learner, Options; from c_clause import Loader; print('ok')"
```

## 5. Learn rules

The settings are split over three files in `configs/rule_learners/`:

| File | Content |
|---|---|
| `rule_learner.yaml` | learner (`amie` or `anyburl`), output folder, confidence threshold, `swap_only` |
| `amie_config.yaml` | AMIE options, JVM options, loader options |
| `anyburl.yaml` | AnyBURL options and learning time, JVM options, loader options |

The datasets are chosen with `--dataset`, one or more folder names in `kge/data`. By default all five datasets are used. Rules are learned on `kge/data/<dataset>/train.txt`.

```bash
python src/rule_learner.py                             # all 5 datasets, settings from rule_learner.yaml
python src/rule_learner.py --dataset wnrr fb15k-237    # only some datasets
python src/rule_learner.py --learner anyburl           # override the learner
python src/rule_learner.py --min-confidence 0.8        # override the threshold
```

All mined rules are written to `rules/<split>/<dataset>/original_rules/<learner>_rules.txt` and the swap pairs among the rules that pass the threshold to `rules/<split>/<dataset>/swapped_rules/<learner>_swap_pairs.txt` (`<split>` = `original_split` or `transductive_split`). If that file already exists, it is reused unless `output.overwrite: true` is set in `rule_learner.yaml`.

From Python:

```python
from rule_learner import RuleLearner

rule_learner = RuleLearner("wnrr")          # dataset + configs/rule_learners/rule_learner.yaml
rules = rule_learner.learn()                # rules above the threshold
pairs = rule_learner.swap_pairs(rules)      # pairs R1, R2 with the head and one body atom swapped
```

### Rules file format

Each line has four tab-separated columns:

```
937    828    0.883671    _also_see(X,Y) <= _also_see(Y,X)
```

| Column | Meaning |
|---|---|
| predicted | number of body groundings in the training set (predictions made by the rule) |
| correct | predictions that are true in the training set (support) |
| confidence | correct / predicted |
| rule | `head <= body`; X and Y are the head variables, A, B, ... body-only variables |

If the confidence shows a decimal comma (`0,883671`), Java used a non-English locale. `read_rules` handles that. To get a decimal point, add `-Duser.language=en` and `-Duser.country=US` to `java_options` in the learner config.

## KGE models

`src/model_manager.py` gives a LibKGE model (`transe`, `rotate`, `complex`, `distmult`, `conve`, `rescal`) for a `DataManager` split. All settings and the checkpoint / config URLs are in `configs/models/models.json`.

- **original split** (`retrain: false`): the pretrained LibKGE checkpoint is downloaded to `models/pretrained/<dataset>-<model>/`.
- **transductive split** (or `retrain: true`): the model is trained from scratch on the split's `train`, with the hyper-parameters of the pretrained LibKGE config, early-stopped on `valid`. Runs go to `models/trained/<split>/<dataset>/<model>/<timestamp>/`; the latest finished run is reused unless `overwrite: true`.

The split is written in LibKGE format to `splits/<split>/<dataset>/libkge/`, with the entity and relation ids of `kge/data/<dataset>`.

```bash
python src/model_manager.py --dataset wnrr --model transe --split original
python src/model_manager.py --dataset wnrr --model transe --split transductive --max-epochs 50
```

```python
from data_manager import DataManager, DEFAULT_RATIOS
from model_manager import ModelManager

data = DataManager("wnrr", ratios=DEFAULT_RATIOS)
manager = ModelManager("transe", data)
model = manager.load()
scores = model.score_spo(*manager.to_ids(data["test"][:10]).T, direction="o")
```

yago3-10 only has a pretrained `complex` in LibKGE, so the other models have no hyper-parameters for it.

## Conformal prediction

`src/score_manager.py` turns the scores of a model into probabilities: for a query `(s, p, ?)` or `(?, p, o)` it takes a softmax over the filtered candidates, i.e. all entities except the known answers of the query (triples of `filter_splits`), the true answer always kept.

`src/conformal.py` runs split conformal prediction with two score functions, `aps` (randomized adaptive prediction sets) and `1-p`. The calib and test triples are pooled and re-partitioned `n_runs` times (seed + r), and it reports coverage and mean set size (efficiency), mean and std over the runs. Settings are in `configs/conformal/conformal.json`.

```bash
python src/conformal.py --dataset wnrr --model transe --split original
sbatch run_conformal.slurm          # every dataset on the GPU
```

Results: `results/conformal/<split>/<dataset>/<model>_runs.csv` (one row per run), `<model>_summary.csv` (mean and std) and `results/conformal/summary.csv` (all of them).

