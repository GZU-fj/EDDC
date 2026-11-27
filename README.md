# EDDC: Explainability-Driven Decision Constraint

EDDC v1.2.1 reviews defensive actions proposed by a reinforcement learning policy in the CAGE Challenge 4 simulator. This research artifact includes the decision pipeline, comparison implementations, and the saved records used to calculate the paper's results.

## Recompute the reported results

From the repository root, run the following command with Python. It uses the standard library, reads the bundled records, verifies their hashes and writes each result to a new directory.

```sh
python -B analysis/reproduce.py --output-dir outputs/recomputed
```

Open `outputs/recomputed/validation.json` and check that `status` is `PASS`. The EDDC and DRL mean episode rewards should be **−184.6** and **−224.0**, respectively. The execution audit links **105** interventions to completed actions. The offline comparison gives **99, 99, 92 and 92** agreements across four views of the same 100 records.

To redraw the four numerical figures from those results, install the analysis dependencies in your Python environment and run:

```sh
python -m pip install -r requirements-analysis.txt
python -B analysis/plot_results.py --data-root outputs/recomputed --output-dir outputs/figures
```

Each output directory must be new. The [quick start](QUICKSTART.md) describes the outputs and the external dependencies for new simulations.

## Code and data availability

- [EDDC implementation](eddc/) and [paper configuration](eddc/configs/deepseek_api_v1_2_1.yml). The method release is based on commit `3bac1b906be4494e8773a923c89b7c0b08b0eb70` of the development repository.
- [Analysis scripts](analysis/), [summary tables](data/), [record-level inputs](data/recompute/) and [paper-to-file index](docs/PAPER_MAP.md). The public data include the necessary explanation texts, simulated observations, actions, rewards and saved verification labels. Recomputation requires neither model credentials nor policy weights.
- [External dependencies and online reproduction](docs/REPRODUCIBILITY.md). Readers can recompute the saved results with a single command. New simulations require external policy code, verified weights and additional runtime integration. The public package includes the EDDC decision pipeline and omits the integrated online evaluator.

See [public data and permissions pending author confirmation](docs/PUBLIC_DATA.md) for data terms and provenance.

The [root license](LICENSE) covers original project software. The [third-party inventory](docs/THIRD_PARTY.md) identifies the licenses of distributed components and the pinned sources of external dependencies.

## Citation

If you use or adapt the EDDC method in your research, please cite the original EDDC paper, including when you implement the method independently.
