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

## Data permissions pending author confirmation

The project software license applies to original software. Data origins and verification digests document provenance. The following permissions require confirmation before public distribution.

| Material | Decision for the authors |
| --- | --- |
| Author-generated simulator observations, actions, rewards, annotations, saved labels and derived tables or figures | Confirm authority to distribute these materials and state the terms for analysis, reuse and redistribution. |
| Retained model-generated explanations, selected evidence text and visible probe justifications | Confirm that the applicable provider or institutional terms permit publication of the retained text, and specify which downstream uses the authors may authorize. |

The six external comparison values are transcribed from Figure 4 and the Reward discussion in [Castro et al., Large Language Models are Autonomous Cyber Defenders](https://arxiv.org/abs/2505.04843). Cite the original study when using these values. The authors' eventual data terms apply only to material they are authorized to license.
