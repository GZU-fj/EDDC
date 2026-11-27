# Data dictionary

Online records use episode, step and agent identity. Offline records use record or sample IDs and saved manifests. The online unit is a complete episode. The Full-F offline source is outside the online reward denominator.

| File or field | Definition |
| --- | --- |
| online_rewards.csv | Number of complete episodes, mean reward and sample standard deviation (ddof=1) for each of eight local groups |
| episode_rewards.csv | Official reward by method, episode and seed |
| paired_rewards.csv | Seed-paired EDDC minus DRL reward |
| cumulative_rewards.csv | Completed transitions. EDDC/DRL reach 500, Castro reaches 499. |
| reward_components.csv | Episode component totals averaged across episodes and reconciled with official rewards |
| action_distribution.csv | New action submissions across five blue agents. Compute proportions per episode and give episodes equal weight. Exclude continued-action ticks. |
| intervention_retention.csv, dispositions.csv | Retained, replaced and fallback proposals among 15,422 new decisions, and mutually exclusive execution dispositions |
| repair_funnel.csv | Original audit, generation, second audit, approval, applied replacement and fallback. An event can appear in successive stages. |
| execution_confirmations.csv | A submitted intervention and its unique linked completion for the same agent in the same episode |
| offline_consistency.csv, offline_by_episode.csv | Equality of expected and observed main100 canonical views. Each episode contributes 20 records. |
| factual_verification.csv | F counts valid records with factual candidates. M, C and U count supported, contradicted and unresolved candidates, deduplicated within each record. |
| typed/metrics.csv | Numerator, denominator, unit, status and sample IDs per explanation diagnostic |
| typed/record_audit.csv, typed/claim_audit.jsonl | Saved record identity, applicability, completion, factual labels and supporting evidence |
| published_comparisons.csv | External values transcribed from the comparator publication |

## Record-level inputs

- Online JSONL preserves episode and step order. A true strategy-generation flag records the presence of that stage.
- main100 includes expected and observed action views. The analysis recomputes equality independently of the saved flag.
- The 3,057 projected panel inputs identify the fixed split and tree inputs. The evaluation uses the 100 assigned samples. Full-F input/output pairs are included for those 100.
- Native reason fields, claims, occurrences and evidence preserve text, character positions, historical labels and source references. The ten development records support arithmetic cross-checks only.
- Source SHA-256 and result hashes identify historical material. Public record hashes and the file manifest identify distributed bytes. Full-F records retain both original and public input/output hashes.
- Public Full-F and ledger line references identify actual public file positions. Historical line numbers remain in separate fields.
- The three copies of each Full-F output contain matching selected decisions and explanation projections. The public output hash covers the projected pipeline output. Probe response fields contain the saved answer and optional visible justification.
- A redacted local-artifact reference is an identifier. Sidecar identities record file size and hash. Counterfactual metrics reuse saved policy probabilities, actions and feature edits.
