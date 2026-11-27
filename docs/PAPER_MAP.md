# Paper-to-file index

The mapping follows the manuscript revision archived as `4.0main.tex`. All result paths below are relative to [data](../data/).

| Manuscript result | Files | Interpretation |
| --- | --- | --- |
| Online reward table | online_rewards.csv, episode_rewards.csv, paired_rewards.csv, published_comparisons.csv | Eight local groups; literature-only values identified separately |
| Dynamic reward figure | cumulative_rewards.csv | Six curves with episode-level sample SD |
| Action profiles | action_distribution.csv | Newly submitted actions across five blue agents |
| Reward components | reward_components.csv | Reconciliation against the official total |
| Interventions | intervention_retention.csv, dispositions.csv | Original Restore proposals and their outcomes |
| Repair and confirmation figure | repair_funnel.csv, execution_confirmations.csv | Linked generation, review, replacement and execution counts |
| Offline consistency | offline_consistency.csv, offline_by_episode.csv | Four canonical comparisons and five episode strata |
| Explanation diagnostics | typed/metrics.csv, typed/record_audit.csv, typed/claim_audit.jsonl | Five types, 500 saved records, 709 factual checks and 39 metrics |
| Factual verification | factual_verification.csv | Separate denominators for the retained evaluation sets |

The four numerical figures can be redrawn with [plot_results.py](../analysis/plot_results.py). The qualitative mechanism table and framework illustration have no numerical reconstruction in this artifact. [Run selection](../data/run_selection.json) identifies the batches. [Source mapping](../data/recompute/source_map.json) relates selected inputs to their historical digests.
