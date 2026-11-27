# Third-party components

The [Apache License 2.0](../LICENSE) covers original project code. This inventory distinguishes the research code included in this distribution from software that readers may obtain separately.

| Distributed component | Source and terms |
| --- | --- |
| CAGE Challenge 4 simulator excerpt | [CAGE Challenge 4](https://github.com/cage-challenge/cage-challenge-4). The [bundled license](../cage-challenge-4/LICENSE.txt) carries the Commonwealth of Australia copyright, MIT terms unless otherwise indicated, and the public-domain/CC0 notice for specified US government contributions. The notice matches [revision 313bf33](https://github.com/cage-challenge/cage-challenge-4/blob/313bf330e5229663606de08df0d0d5135b55961d/LICENSE.txt). This license comparison does not identify the precise simulator commit used by the historical experiments. The excerpt omits the KEEP policy, graph wrappers and integrated evaluator. |
| Castro LLM method excerpt | [Pinned author artifact](https://github.com/r4wd3r/llms-are-acd/tree/4f5be259847dfcb512b904efd0e054cc4783324e), commit `4f5be259847dfcb512b904efd0e054cc4783324e`. See its [Apache-2.0 license](../third_party/castro_cai2025/upstream/LICENSE) and the [distributed file inventory](../third_party/castro_cai2025/README.md). The project bridge and transport files are separate from author code. Both copies of the KEEP-based runtime were removed from distribution. |
| CounterfactualRL | [Safe Autonomy Lab](https://github.com/safe-autonomy-lab/CounterfactualRL). The [MIT license](../eddc/contrast_experiment/CounterfactualRL-main/LICENSE) credits safe-autonomy-lab, 2025. The CAGE-specific comparison code adapts the published method and requires external dependencies for new policy evaluations. |
| Other explanation comparisons | Project implementations and adaptations are described in the manuscript. The supplied comparisons use the observations, decisions and saved outputs documented in the [paper map](PAPER_MAP.md). |

## Castro files inside the simulator tree

The Castro author snapshot is pinned to revision `4f5be259847dfcb512b904efd0e054cc4783324e`. Under `cage-challenge-4/`, 63 files also match their paths and bytes in the [upstream excerpt](../third_party/castro_cai2025/upstream/). These include LLM agents, model and prompt configurations, communication code and the LLM/simple-agent submission. The [snapshot inventory](../third_party/castro_cai2025/DISTRIBUTED_SHA256SUMS) identifies the reference bytes. Castro contributions carry the [upstream Apache-2.0 terms](../third_party/castro_cai2025/upstream/LICENSE). Existing CAGE notices continue to apply to simulator contributions in either tree.

The following files in `cage-challenge-4/` differ from their Castro counterparts. Each carries a modification notice. The separate `third_party/castro_cai2025/adapter/` directory contains the EDDC project's bridge and transport code.

| Modified path relative to the simulator tree | Area changed |
| --- | --- |
| `Requirements.txt` | Experiment dependencies |
| `CybORG/Agents/LLMAgents/llm_agent.py` | Defender agent integration |
| `CybORG/Agents/LLMAgents/llm_policy.py` | Policy, logging and review integration |
| `CybORG/Agents/LLMAgents/config/config_vars.py` | Configuration settings |
| `CybORG/Agents/LLMAgents/config/model/deepseek-v3.yml` | Completion token limit |
| `CybORG/Agents/LLMAgents/config/prompts/acd2025/base.yml` | Examples instruction in the prompt template |
| `CybORG/Agents/LLMAgents/llm_adapter/obs_formatter.py` | Formatting of simulated observations |
| `CybORG/Agents/LLMAgents/llm_adapter/backend/deepseek.py` | DeepSeek backend integration |

## External Cybermonic policy

The experiments used KEEP by King, Bowman and Huang. The [pinned source and weights](https://github.com/cybermonic/cage-4-submission/tree/2afd652d80ce9d4051a07c23c2538f3dec6bb6c6) at `2afd652d80ce9d4051a07c23c2538f3dec6bb6c6` supply the GPL version 2 text. The [license text](CYBERMONIC-GPL-2.0.txt) is retained for reference. Readers acquire the policy and weights from their origin. This distribution excludes the original and adapted KEEP implementations, graph wrappers, integrated submission classes, training code, and binary weights. The [online reproduction notes](REPRODUCIBILITY.md) identify the interfaces that still need adaptation.

## Experimental data

The [public data description](PUBLIC_DATA.md) explains the provenance of saved explanations, numerical results and simulated observations. Full request logs and service credentials are excluded. This notice does not grant additional rights to third-party data or the external weight files.
