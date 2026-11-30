# Public recomputation data

The 59 files in [data/recompute](../data/recompute/) contain about 73.1 MiB of selected data. They support independent saved-record analysis without network access, credentials, private logs or model weights.

| Included | Purpose |
| --- | --- |
| Per-episode and per-step rewards, blue actions and execution events | Eight online reward summaries, cumulative curves, component reconciliation and intervention-to-completion matching |
| Canonical endpoint views, selected sample IDs and split manifests | Record-level reconstruction for the four main100 views |
| Saved explanations, factual labels, evidence spans and necessary simulated observations | Five explanation types, factual counts, rule and tree checks, counterfactual diagnostics and evaluation coverage |
| File and record hashes, sidecar identities, projected policy values | Verification of identity and arithmetic without distributing the original tensors or weights |
| Published comparison values | External values reported by the cited paper, presented separately from local runs |

The Full-F record, its native panel copy and its method-result copy contain an allowlisted projection of the saved decision and explanation. The public pipeline output keeps the text and event positions used by the scoring rules. The probe comparator retains the parsed answer and, where applicable, the visible justification. Request bodies, serialized replies, call traces and provider response identifiers are excluded. Prompt and historical result digests remain available for identity checks.

The tree preserves the explanation texts and character positions used by the audit. Addresses, hostnames, processes and actions describe the simulator. Full model request histories, account metadata, private filesystem paths, binary policy state and weights are excluded. Redacted paths use stable identifiers.

[Manifest](../data/recompute/manifest.json) records public bytes. [Source map](../data/recompute/source_map.json) records source file digests and transformations. Where indicated, an archived source path is URL-percent-encoded in UTF-8. The public reference table is at an English path. Historical hashes identify the original material; current release hashes verify the public files and analysis helpers.

Earlier isolated verification reproduced eight reward groups, 105 intervention confirmations and four main100 agreement counts (99/99/92/92). Five explanation types covered 500 records, 709 factual checks and 39 metrics. Twenty result files matched archive-based recomputation byte for byte. Two record-level audit files use public line numbers and retain the historical line references. See [Data dictionary](DATA_DICTIONARY.md) for the denominators.

## Data access and reuse

The authors confirm that they may publicly distribute the simulator observations, actions, rewards, annotations, saved labels and derived tables and figures included in this release. Readers can download these materials and use the supplied scripts to recompute the reported results.

The authors also confirm that the applicable provider and institutional terms permit publication of the model-generated explanations, evidence excerpts and probe justifications retained here. Readers can inspect the released text alongside its saved labels and evidence spans to check the reported scores.

The [Apache License 2.0](../LICENSE) covers the project's original software. For reuse or redistribution of the data or explanation excerpts beyond the purposes described above, contact the corresponding author about the applicable terms.

The six external comparison values come from Figure 4 and the reward discussion in [Castro et al., Large Language Models are Autonomous Cyber Defenders](https://arxiv.org/abs/2505.04843). Cite that study when using those values.
