# Environments

## Saved-data analysis

The full audit uses the Python standard library. The earlier independent audit ran on CPython 3.8.8. Figure generation needs NumPy and Matplotlib. The [analysis requirements](../requirements-analysis.txt) also include PyYAML. Plotting from the checked-in CSV files only needs the analysis environment.

## Simulation and model inference

The [experiment requirements](../requirements-experiment.txt) record 204 pinned packages from the Linux x86_64 experiment environment, exported on 10 November 2026 using Python 3.10.19. In a compatible Python 3.10 environment use:

```sh
python -m pip install -r requirements-experiment.txt
```

The list records the CUDA 12.1 PyTorch wheel index. A suitable GPU driver is required separately. The export replaced 25 build-machine file URLs with package versions and excluded TRL after a dependency audit. The original experiment used transformers 4.46.3.

The pins document the historical environment. The public package omits the integrated evaluator and KEEP runtime. Installing these dependencies alone does not reconstruct them. See the [external sources and adaptation requirements](REPRODUCIBILITY.md). The paper configuration is `eddc/configs/deepseek_api_v1_2_1.yml`. The older prompts under `eddc/eddc/configs/prompts/` are test fixtures. A complete clean GPU installation and current model access remain unverified.
