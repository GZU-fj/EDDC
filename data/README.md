# Paper data

The CSV files and `typed/` contain reference results. The `recompute/` directory contains the selected record-level inputs. Hosts, processes and addresses describe the simulator. The explanation fields contain the text needed for the published analysis.

Run `python -B analysis/reproduce.py --output-dir outputs/recomputed` from the repository root. Check the resulting `validation.json` for `PASS`. Full model request logs, account information, credentials and policy weights are outside the public dataset.

[Data dictionary](../docs/DATA_DICTIONARY.md) · [Public data scope](../docs/PUBLIC_DATA.md) · [File hashes](recompute/manifest.json) · [Source mapping](recompute/source_map.json)
