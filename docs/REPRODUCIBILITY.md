# Reproduction paths

## Recompute from the public data

`analysis/reproduce.py` checks the exact file set, input sizes, SHA-256 digests, selected analysis helpers, record identities, duplicate records and expected counts. It computes rewards, action distributions, episode-level comparisons, execution confirmations, endpoint agreement and factual diagnostics. It calls `typed_audit_public.py` for the public dataset. The optional `--skip-typed-audit` flag produces a partial check. See [Quick start](../QUICKSTART.md) for the full command. To read a copy of the dataset elsewhere, pass its `recompute` directory using `--data-root`.

### Offline verification of the public artifact

On 26 November 2026, local clean Git checkouts of the edition that removed KEEP and its preceding English edition were run with the same Python 3.8.8 analysis environment. The public checkout contained no KEEP implementation or policy weights. The environment had no installed Cybermonic, CybORG or Torch package. The Windows sandbox denied outbound socket connections in the recomputation, typed-audit and plotting processes. Additional checks blocked network operations and access to the private workspace, archive and other comparison checkout.

Both full runs returned `PASS`. All 27 recomputation files matched byte for byte, including the validation and typed-audit outputs. The four figures matched in PDF, SVG and PNG, as did the plot manifest. For the figure comparison, both runs used the same fonts and rendering environment, `SOURCE_DATE_EPOCH=1704067200` and a fixed Matplotlib SVG hash salt (`eddc_saved_paper_results`). These settings control file metadata and generated SVG identifiers. They are optional for ordinary use.

### Verification after projecting the public records

The edition with projected Full-F and probe records was compared with the edition immediately before that change. Clean Git checkouts ran the full saved-data command, its typed audit and the plotting command under the offline conditions described above. Both editions produced 40 files. Of these, 39 matched byte for byte: 26 recomputation files, all 12 figure files (four figures in PDF, SVG and PNG), and the plot manifest. Only the typed audit's source digest list (`typed/source_hashes.json`) changed, reflecting the newly distributed bytes. The 18 bundled result references also matched.

Both editions yielded EDDC and DRL mean rewards of -184.6 and -224.0, 105 confirmed interventions, and agreement counts of 99, 99, 92 and 92 on the four views of 100 records. The typed audit covered 500 saved records, 709 factual checks and 39 metrics. It used the original labels and evidence positions. A recursive scan of the public data found no invocation message bodies, serialized replies or provider response identifiers from the removed traces. These checks used saved data throughout.

## Collecting new online episodes

The released EDDC source implements the decision constraint. The integrated online evaluation harness, KEEP implementation, graph wrappers, training script, policy-side sampling hook and model weights are external to the public artifact. The saved-data command above requires none of them. Obtaining a pinned dependency is a separate, deliberate action by the reader.

| External source | Fixed revision and purpose |
| --- | --- |
| Cybermonic KEEP | [Policy, graph wrappers and weights](https://github.com/cybermonic/cage-4-submission/tree/2afd652d80ce9d4051a07c23c2538f3dec6bb6c6) at commit `2afd652d80ce9d4051a07c23c2538f3dec6bb6c6`. Obtain the five `gnn_ppo-*.pt` files from that revision and compare their SHA-256 values with the table below. |
| Castro comparator | [Author artifact](https://github.com/r4wd3r/llms-are-acd/tree/4f5be259847dfcb512b904efd0e054cc4783324e) at commit `4f5be259847dfcb512b904efd0e054cc4783324e`. Its original layout also includes Cybermonic-derived components. The public Castro excerpt retains selected LLM method files, separate from that online runtime. |

### Weight verification

The historical installation used the same five binaries in two directory layouts. Hash the acquired bytes locally before loading any checkpoint. On PowerShell use `Get-FileHash -Algorithm SHA256 <file>`; on Linux use `sha256sum <file>`. The [machine-readable manifest](weights_manifest.json) records size, digest, origin and historical destination for each entry.

| File | SHA-256 |
| --- | --- |
| `gnn_ppo-0.pt` | `991d96cb5132eec36595f6d407e67b93b2e5045c960dc4d25586e0c0bf124e60` |
| `gnn_ppo-1.pt` | `27072ef12bab1e1b2ec9b9143845d07af7545c615c92ef44c59b67268cb98502` |
| `gnn_ppo-2.pt` | `a76ea99d830976aa4c7f370c1fc575746de7c8a1618dd239ff34f0525da11478` |
| `gnn_ppo-3.pt` | `acca6460545401e47c1dfe30d9f761f4955437b9c13f8098d5856e7995163fe4` |
| `gnn_ppo-4.pt` | `ea9c664085987f4c191b74f2d4ffa44453461990d0c8cc1c1525ec4d8f7372d2` |
 
### Integration work for a fresh run

1. Resolve the upstream `models/` and `wrapper/` import paths in a separate runtime. The historical integration used `CybORG.Agents.CybermonicAgents` and `CybORG.Agents.Wrappers.CybermonicWrappers`. Record exact sources and runtime hashes for a new adaptation.
2. Connect graph observation construction to the simulator and the other observation wrappers. The historical combined wrapper advanced the shared simulator once per tick, then built graph observations from that transition. Validate reset order, previous-step messages, terminal transitions and each agent's reward alignment.
3. Verify host identity, scalar metadata handling and graph updates against trace fixtures. Check the discrete action map, network endpoints, blocked-agent behavior, and same-forward policy metadata. A second policy call can change a sampled action. Preserve the original action, the EDDC decision, the submitted action and its execution association.
4. Reconstruct the run driver and establish per-method provenance. The main EDDC/DRL comparison used ten episodes, 500 configured steps and seed 123. The later Castro experiments used three episodes, 500 configured steps and seed 123; the hybrid policy assigned the LLM to blue_agent_4 and KEEP to the four other blue agents. Validate episode and step counts, policy observations, actions and rewards before comparing new outcomes. Replaying a model-backed experiment also depends on model availability and credentials.

These are implementation and validation requirements. This edition provides no verified drop-in integration for generating fresh online episodes.

## Offline comparisons

`eddc/contrast_experiment/eddc_action_endpoint_xai_v2_4_unrestricted/` contains the main100 reconstruction. `frozen_verifiability_v1/` contains the scoring and analysis code. Batch folders include training, development and evaluation selections. Use the saved sample IDs and manifests for each reported metric. Fresh offline generation requires suitable model services, weights and sidecars. See [known limitations](KNOWN_LIMITATIONS.md) before interpreting a new run.
