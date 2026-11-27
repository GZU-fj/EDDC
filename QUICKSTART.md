# Quick start

## 1. Audit the saved records

Run from the repository root with a fresh output path:

```sh
python -B analysis/reproduce.py --output-dir outputs/recomputed
```

Check `validation.json` for `PASS`. Read `online_rewards.csv` for group means and sample standard deviations, `episode_rewards.csv` for individual episodes, and `execution_confirmations.csv` for intervention-to-completion links. The offline outputs are `offline_consistency.csv`, `factual_verification.csv` and the `typed/` directory. The [data dictionary](docs/DATA_DICTIONARY.md) defines the denominators. The analysis reuses the saved explanation texts, labels and policy values.

## 2. Recreate four figures

```sh
python -m pip install -r requirements-analysis.txt
python -B analysis/plot_results.py --data-root outputs/recomputed --output-dir outputs/figures
```

For a plot-only run, use `--data-root data`. Each figure is written as PDF, SVG and PNG. [Paper map](docs/PAPER_MAP.md) identifies the corresponding tables and figures.

## 3. Requirements for new simulations

The commands above perform the full saved-data analysis. To collect new episodes, consult the [online adaptation notes](docs/REPRODUCIBILITY.md) for the pinned policy and Castro sources, the five weight digests and the simulator interfaces that need implementation and validation. The online pipeline has no ready-to-run launcher in this edition.
