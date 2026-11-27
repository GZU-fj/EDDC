# Offline scoring protocol: native-facts-v2.1

The 18 September 2026 scoring revision changed the factual versus nonfactual classification. Generation retains the identifier `native-facts-v2.0`. The runner checks version identities when joining results. The revision was checked on synthetic cases. Historical outputs retain their original scoring versions.

## Sample identity and selection

Track C uses the September 13 panel. A sample ID binds the original file SHA-256 and capture record ID. The episode namespace is `eddc-fullf-seed223-227-original-run`. Episodes 0–2 are training, 3 is development and 4 is evaluation. Sort by the digest of `["panel-selection-v1", sample_id]`. Select the first 100 evaluation and ten development records for each method, retaining failed assignments. Track B uses its own five-episode action-endpoint main100 sample.

Preparing a v2 panel preserves sample IDs but gives the inputs, contexts and panel manifest new hashes. Each output directory is created exclusively. On load, verify panel identity, assignment, input-set hash, per-record input and result hashes, method identity, duplicates and orphans. Missing outputs retain their assigned positions. EDDC native text must match the verified panel/native record.

## Input projection

The v2 projection accepts four eight-bit messages with exact binary values and preserves upstream order. Fractional, malformed or incomplete vectors remain invalid. A hostname-shaped key can bind a partial host observation without fabricating system information. Keep connection scalar fields permitted by the formatter and preserve object boundaries for processes and files. Exclude hidden, future and global state. Evidence pointers and file hashes accompany the audit.

Prefer the saved observation action, including route endpoints. Fall back only to a parseable saved single-action representation and record its source. Unmappable actions remain explicit. Castro checks communication and file validity independently as missing, malformed, valid or unreached. Unknown required input stays unknown. Keep action indices, duplicate slots and null slots. A missing route target stays missing. Each method retains its native action scope. An absent action mask cannot establish action legality.

## Native reasons and factual candidates

Use the EDDC fields in `minimum_scoring.EDDC_FIELDS` for kill-chain evidence, impact reasoning, original and replacement audit rationale, decision basis, safety concerns and strategy reasons. Local event text retains its explicit step. Exclude configuration, paths, model identity and generator context. Castro and Hammar use their native reason or explanation fields. Hammar binds completed calls to sample, input and response. Started, truncated or unparseable responses remain outside the valid-output set.

Classify a local statement before looking up evidence. Keep its text, path, span and repeated occurrences. Deduplicate facts within each record by entity, predicate, value, polarity and time. Supported syntax covers processes, files, unsigned files, connections and the success and phase scalars. Explicit decisions, normative judgments and control conclusions have exclusion reasons and do not enter factual denominators. An unparsed potential fact retains `FACT_UNPARSED/U` with `grammar_not_covered`. Unsupported nested negation remains unresolved. Conditional scope is conservative and may omit independent clauses. This finite grammar has no human gold-standard validation for complete fact extraction.

## Evidence and labels

EDDC uses the bound frozen input observation and the same agent's saved visible history. Prefer current observations. A derived input event must precede the current step and match its own event time. Hammar uses only its actual visible JSON context. For Castro, the automated rules accept exposed success and phase fields. A field retained in the projection may be absent from the model's formatted input.

M denotes explicit support for the same entity, predicate, value and time. C requires explicit contrary evidence or a conflicting closed scalar. Missing entries in partial lists remain U. Record the evidence and rule. Ambiguous times and grammar gaps remain unresolved.

## Table 1 denominators

Keep assignment, applicability, technical completion and valid native output separate. Report unknown eligibility independently.

| Measure | Numerator | Denominator |
| --- | --- | --- |
| Eligibility coverage | Confirmed applicable | Assigned records |
| Completion | Valid outputs | Confirmed applicable records |
| Fact output coverage | Valid outputs with factual candidates | Confirmed applicable records |
| Verification coverage | M + C | M + C + U facts |
| Supported rate | M | M + C facts |
| Contradiction rate | C | M + C facts |

Store numerator, denominator, unit, status and value. A zero denominator produces N/A. Micro-averages sum counts first. Episode macro-averages identify episodes with valid denominators. With applicable records but no factual candidates, fact output coverage is zero and fact-level rates are N/A. With only unresolved candidates, verification coverage is zero and the support/contradiction rates remain N/A.

Report common applicable, completed and verifiable IDs. Conditional differences use common completed records with a valid denominator for each side. System inputs and outputs differ. Native citations are unmeasured. Request costs deduplicate calls and attempts, including failures and retries. Missing usage, hardware time or historical ledgers remain missing. Estimates and billed costs have distinct fields. Local calls retain their identity, state and recorded latency.

## Table 3 diagnostics

- Compare Track B input/result/view hashes and associations before recomputing action endpoints, control, disposition and the full view. Identify unmappable or missing cases separately.
- Rule and tree methods check feature reconstruction, paths, labels, decisions, model identity, native references and output coverage. Describe tree structure and split-level label distributions. Teacher agreement measures agreement with that teacher.
- Counterfactual flip, drop in probability points and edit count each use their measurable records. Invalid action indexing disables the probability measure. A probability drop can be negative. Report successful edits separately. Cross-check forward costs with policy binding without double counting. Historical environment reachability remains unmeasured.
- Bentham measures raw, positional and normalized comparisons on valid pairs and reports per-condition task accuracy and coverage. A zero positional or kappa denominator remains N/A. The saved sample is fixed.

Table 2, matched-model controls, LIME-EDDC and SHAP-EDDC lie outside this protocol.
