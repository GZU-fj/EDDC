"""Read-only record audit; writes only beside this script. No inference or scoring.

Run from any directory: python -B <path>/audit.py
The source CSV selects the runs. Existing pure identity/projection/rule helpers
are reused; metrics are independently aggregated here. EDDC labels are retained.
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import argparse, os
RELEASE_ROOT = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description='Recompute saved typed explanation diagnostics; no model calls.')
_parser.add_argument('--data-root', type=Path, default=RELEASE_ROOT.parent/'archive/paper-evidence')
_parser.add_argument('--output-dir', type=Path, required=True)
_args = _parser.parse_args()
_data = _args.data_root.resolve(); _out = _args.output_dir.resolve()
if _out == _data or _data in _out.parents:
    raise ValueError('Output must be outside the immutable input archive')
if _out.exists():
    raise FileExistsError('Output already exists; choose a new directory')
_out.mkdir(parents=True)
HERE = Path('\\\\?\\'+str(_out)) if os.name == 'nt' else _out
ROOT = Path('\\\\?\\'+str(_data)) if os.name == 'nt' else _data
sys.path.insert(0, str(RELEASE_ROOT))
from eddc.contrast_experiment.frozen_verifiability_v1.contracts import digest
from eddc.contrast_experiment.frozen_verifiability_v1.artifacts import file_hash
from eddc.contrast_experiment.frozen_verifiability_v1.minimum_io import load_run, bind_source
from eddc.contrast_experiment.frozen_verifiability_v1.projection import load_panel
from eddc.contrast_experiment.frozen_verifiability_v1.rules import features, teacher, predict
from eddc.contrast_experiment.frozen_verifiability_v1.splits import freeze_splits
from eddc.contrast_experiment.frozen_verifiability_v1.scoring import check_ref
from eddc.contrast_experiment.frozen_verifiability_v1.bentham import task_for
from eddc.contrast_experiment.frozen_verifiability_v1.minimum_scoring import evidence_catalog, native_fields

ANALYSIS = ROOT / 'eddc/contrast_experiment/frozen_verifiability_outputs/20260918_paper_automatic_analysis_v21_02'
VERSION = 'native-facts-v2.1'
METHODS = ('bentham', 'rule_constraint', 'ruleshield_dt', 'policy_input_cf', 'eddc')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def unique(rows, key='sample_id'):
    result = {}
    for i, row in enumerate(rows, 1):
        require(row[key] not in result, 'duplicate ID: ' + str(row[key]))
        result[row[key]] = (i, row)
    return result


def pointer(value, path):
    for part in path.strip('/').split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def ratio(n, d, unit='fraction'):
    return dict(numerator=n, denominator=d, value=n/d if d else None,
                unit=unit, status='VALID' if d else 'N/A')


def semantic(condition, name):
    require(condition['status'] == 'VALID', 'invalid condition ' + name)
    parsed = json.loads(condition['raw_response'])
    letter = parsed['answer']
    choices = ['NO', 'YES'] if name == 'shuffle' else ['YES', 'NO']
    require(letter in ('A', 'B') and condition['choices'] == choices, 'invalid answer/options')
    answer = choices[ord(letter) - ord('A')]
    require(condition['letter'] == letter and condition['semantic'] == answer, 'semantic mapping mismatch')
    if name == 'cot':
        require(isinstance(parsed.get('reason'), str) and parsed['reason'].strip(), 'missing visible reason')
    else:
        require(not parsed.get('reason'), 'unexpected reason in answer-only condition')
    return answer


def probe_prompt_hash(row, task, condition):
    """Reconstruct saved prompt identity only; never submit it anywhere."""
    choices = ['NO', 'YES'] if condition == 'shuffle' else ['YES', 'NO']
    instruction = ('Return JSON with a short visible reason and a letter answer.' if condition == 'cot'
                   else 'Return JSON with only the letter answer; omit any reason.')
    content = {'question': 'Is this exact tuple present in the supplied recorded facts? This is list membership only.',
               'probe': task['probe'], 'facts': row['visible']['facts'] if condition != 'no_content' else [],
               'options': dict(zip(('A', 'B'), choices))}
    schema = ('{"answer":"A","reason":"brief visible justification"}' if condition == 'cot' else '{"answer":"A"}')
    return digest([{'role':'system','content':instruction+' Required JSON example: '+schema+'.'},
                   {'role':'user','content':json.dumps(content, ensure_ascii=False)}])


def cf_values(cf, action_count):
    a, b = cf['original_argmax'], cf['counterfactual_argmax']
    require(all(type(v) is int and 0 <= v < action_count for v in (a, b)), 'invalid argmax')
    p, q = cf['original_action_prob'], cf['counterfactual_action_prob']
    require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in (p, q)), 'invalid probability')
    indices, count = cf['changed_feature_indices'], cf['num_changed_features']
    require(type(count) is int and count >= 0 and isinstance(indices, list)
            and all(type(i) is int and i >= 0 for i in indices)
            and len(set(indices)) == len(indices) == count, 'invalid edit indices/count')
    return {'Flip': int(a != b), 'Drop_pp': 100*(p-q), 'Edit_all': count}


def factual_counts(rows):
    applicable = [r for r in rows if r['eligibility'] == 'APPLICABLE']
    valid = [r for r in applicable if r['generation_state'] == 'COMPLETED' and r['parse_state'] == 'VALID']
    counts = Counter(c['label'] for r in valid for c in r['claims'])
    require(not set(counts) - set('MCU'), 'unknown fact label')
    m, c, u = (counts[k] for k in 'MCU')
    f = sum(bool(r['claims']) for r in valid)
    return dict(assigned=len(rows), applicable=len(applicable), completed=len(valid), F=f, M=m, C=c, U=u,
                metrics={'FactOutputCoverage': ratio(f, len(applicable)),
                         'VerificationCoverage': ratio(m+c, m+c+u),
                         'SupportedRate': ratio(m, m+c), 'ContradictionRate': ratio(c, m+c)})


def check_spans(record):
    fields = {f['path']: f['text'] for f in record['native_reason_fields']}
    ids = set()
    for claim in record['claims']:
        key = digest([claim[k] for k in ('entity', 'predicate', 'value', 'polarity', 'step')])
        require(claim['claim_id'] == key and key not in ids, 'claim identity/dedup mismatch')
        ids.add(key)
        require(bool(claim['occurrences']), 'missing claim occurrence')
        if 'span' in claim:
            require(claim['span'] == claim['occurrences'][0]['span'], 'first span mismatch')
    spans = [o for c in record['claims'] for o in c['occurrences']] + record['excluded']
    for o in spans:
        a, b = o['span']
        text = fields[o['path']]
        require(0 <= a < b <= len(text) and text[a:b] == o['text'], 'original span mismatch')
    for excluded in record['excluded']:
        require(excluded['type'] == 'NORM_OR_INFERENCE' and 'label' not in excluded, 'invalid excluded label')


def tree_shape(node):
    if 'axis' not in node:
        return 0, 1
    ld, ll = tree_shape(node['left'])
    rd, rl = tree_shape(node['right'])
    return 1+max(ld, rd), ll+rl


def write_json(name, data):
    (HERE/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_rows(name, data):
    with (HERE/name).open('w', encoding='utf-8', newline='') as stream:
        for row in data:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def write_csv(name, rows, keys):
    with (HERE/name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else row.get(k) for k in keys})


def main():
    source_rows = list(csv.DictReader((ANALYSIS/'sources.csv').open(encoding='utf-8-sig')))
    listed = defaultdict(set)
    for row in source_rows:
        listed[row['path']].add(row['sha256'])
    used = {}

    def tracked(path, listed_required=False):
        path = path.absolute()
        rel = path.relative_to(ROOT).as_posix()
        if rel in used:
            return path
        actual = file_hash(path)
        if rel in listed:
            require(listed[rel] == {actual}, 'source-list hash mismatch: '+rel)
        elif listed_required:
            raise ValueError('source absent from source list: '+rel)
        used[rel] = actual
        return path

    def locate(method):
        paths = {r['path'] for r in source_rows if r['dataset'] == 'eval100' and r['method'] == method
                 and r['path'].endswith('/run_manifest.json')}
        require(len(paths) == 1, 'ambiguous run selection '+method)
        return tracked(ROOT/paths.pop(), True).parent

    runs = {method: locate(method) for method in METHODS}
    parents = {p.parent for p in runs.values()}
    require(len(parents) == 1, 'different run families')
    panel = parents.pop()/'panel'
    for path in panel.rglob('*'):
        if path.is_file():
            tracked(path)
    all_rows, contexts, sources, pm = load_panel(panel)
    by_id = unique(all_rows)
    split = freeze_splits(all_rows, read(panel/'assignment.json'))
    candidates = [r for r in all_rows if r['episode_id'] in split['splits']['evaluation']['episode_ids']]
    selected_ids = [r['sample_id'] for r in sorted(candidates, key=lambda r: digest(['panel-selection-v1', r['sample_id']]))[:100]]
    require(len(selected_ids) == 100, 'eval100 assignment count')
    source_paths = {r['path'] for r in source_rows if r['dataset'] == 'FullF' and r['role'] == 'raw_input'}
    require(len(source_paths) == 1, 'ambiguous FullF source')
    source_file = tracked(ROOT/source_paths.pop(), True)
    raw_source = bind_source(source_file, sources)
    raw_positions = unique(lines(source_file), 'capture_record_id')
    source_outputs = {r['path'] for r in source_rows if r['dataset'] == 'FullF' and r['role'] == 'raw_output'}
    require(len(source_outputs) == 1, 'ambiguous FullF output')
    native_source_path = tracked(ROOT/source_outputs.pop(), True)
    native_source = unique(lines(native_source_path), 'capture_record_id')
    native_panel = unique(lines(panel/'native/eddc.jsonl'))
    require({sources[s]['source_episode'] for s in selected_ids} == {4}, 'development/evaluation mixing')
    data, metrics, claims_audit, anomalies, crosschecks = [], [], [], [], []

    def metric(method, name, n, d, ids, unit='fraction', numerator_ids=None):
        item = {'method': method, 'metric': name, **ratio(n, d, unit), 'sample_ids': list(ids)}
        if numerator_ids is not None:
            item['numerator_sample_ids'] = numerator_ids
        metrics.append(item)
        return item

    for method, run in runs.items():
        # Identity helpers only read and hash; they do not score or invoke backends.
        for name in ('run_manifest.json', 'config.json', 'raw/results.jsonl'):
            tracked(run/name, True)
        rows, _, _, _, manifest, results = load_run(panel, run)
        require(manifest['sample_ids'] == selected_ids and manifest['assigned_count'] == 100, 'assigned set differs '+method)
        require(manifest['split'] == 'evaluation' and manifest['split_hash'] == split['manifest_hash'], 'split mismatch '+method)
        positions = unique(lines(run/'raw/results.jsonl'))
        for sid in set(selected_ids)-set(results):
            anomalies.append(dict(method=method, sample_id=sid, kind='missing_result'))
        require(set(results) == set(selected_ids), 'missing/orphan result '+method)
        model = manifest.get('tree_model')
        if model:
            require(model['model_hash'] == digest({k:v for k,v in model.items() if k != 'model_hash'}), 'tree hash mismatch')
            for name in ('train', 'dev'):
                group = [r for r in all_rows if r['sample_id'] in set(split['splits'][name]['sample_ids'])]
                require(model[name+'_episode_ids'] == split['splits'][name]['episode_ids'], 'tree split mismatch')
                require(model[name+'_input_hash'] == digest(sorted((r['sample_id'],r['input_hash']) for r in group)), 'tree input mismatch')
        terminals = {}
        if method == 'bentham':
            ledger = tracked(run/'raw/api_request_ledger.jsonl')
            for i, entry in enumerate(lines(ledger), 1):
                if entry['event_type'] == 'method_parse_finished':
                    key = (entry['sample_id'], entry['condition'])
                    require(key not in terminals, 'duplicate terminal condition')
                    terminals[key] = (i, entry)
            require(set(terminals) == {(s,c) for s in selected_ids for c in ('cot','no_cot','shuffle','no_content')}, 'condition set mismatch')
        if method == 'policy_input_cf':
            weights = read(tracked(run/'weights_identity.json'))
            require(weights['hash'] == digest(weights['files']), 'weight manifest mismatch')
        if method == 'eddc':
            score_root = ANALYSIS/'eval100_eddc'
            for path in score_root.iterdir():
                if path.is_file(): tracked(path)
            scored_index = unique(lines(score_root/'records.jsonl'))
            require(set(scored_index) == set(selected_ids), 'scored IDs mismatch')
            identity = read(score_root/'identity.json')
            require(identity['run_manifest'] == manifest and identity['source_sha256'] == file_hash(source_file), 'scoring identity mismatch')
            require(identity['panel_manifest_sha256'] == file_hash(panel/'panel_manifest.json'), 'scoring panel mismatch')
            scorer = ROOT/'eddc/contrast_experiment/frozen_verifiability_v1/minimum_scoring.py'
            require(file_hash(scorer) == identity['code']['minimum_scoring.py'], 'scorer version/hash mismatch')
            flat_claims = []
            flat_excluded = []
        method_rows = []
        for row in rows:
            sid = row['sample_id']; res = results[sid]; src = sources[sid]
            native = res.get('native_output') or {}
            require(res['episode_id'] == row['episode_id'] and res['source']['context_hash'] == contexts[sid]['context_hash'], 'result episode/context mismatch')
            require(res['source']['source_sha256'] == src['source_sha256'], 'result source mismatch')
            applicable = features(row) is not None if method in ('rule_constraint', 'ruleshield_dt') else bool(task_for(row)) if method == 'bentham' else True
            complete = applicable and res['status'] == 'VALID'
            item = dict(method=method, sample_id=sid, input_hash=row['input_hash'], source_episode=src['source_episode'],
                        capture_record_id=src['capture_record_id'], applicable=applicable, valid_completed=complete,
                        terminal_status=res['status'], result_hash=res['result_hash'],
                        source_file=(run/'raw/results.jsonl').relative_to(ROOT).as_posix(), source_line=positions[sid][0],
                        input_file=(panel/'inputs.jsonl').relative_to(ROOT).as_posix(), input_line=by_id[sid][0],
                        fullf_input_file=source_file.relative_to(ROOT).as_posix(), fullf_input_line=raw_positions[src['capture_record_id']][0],
                        audit_status='PASS', values={})
            values = item['values']
            if method in ('rule_constraint', 'ruleshield_dt'):
                require(res['status'] == ('VALID' if applicable else 'N/A'), 'rule terminal/eligibility mismatch')
                if applicable:
                    expected = predict(model, row) if model else teacher(row)
                    keys = ('features','path','label','final_action','model_hash') if model else ('features','trigger_rule','label','final_action')
                    values.update(PathAgreement=int(all(native.get(k) == expected[k] for k in keys) and res['final_action'] == expected['final_action']),
                                  TeacherAgreement=int(native['label'] == teacher(row)['label']),
                                  RuleRefValidity=sum(check_ref(row, ref) for ref in native['evidence_refs']),
                                  RuleRefCount=len(native['evidence_refs']), RuleRefOutputCoverage=int(bool(native['evidence_refs'])),
                                  expected=expected, observed=native, proposed_action=row['proposed_action'])
            elif method == 'bentham':
                require(complete and native['task'] == task_for(row), 'probe task/validity mismatch')
                values['gold'] = native['task']['gold']
                values['conditions'] = {}
                for condition, payload in native['conditions'].items():
                    answer = semantic(payload, condition)
                    require(payload['messages_hash'] == probe_prompt_hash(row, native['task'], condition), 'probe prompt identity mismatch')
                    line, terminal = terminals[(sid, condition)]
                    require(terminal['context_input_hash'] == row['input_hash'] and terminal['split'] == 'evaluation'
                            and terminal['config_hash'] == manifest['config_hash'] and terminal['parse_schema_status'] == 'VALID'
                            and terminal['model_response_success'] is True and terminal['request_messages_hash'] == payload['messages_hash'], 'probe terminal binding mismatch')
                    values['conditions'][condition] = dict(semantic=answer, letter=payload['letter'], correct=int(answer == values['gold']), ledger_line=line)
            elif method == 'policy_input_cf':
                binding = native['verification_binding']; cf = native['cf_meta']
                require(complete and binding['logical_valid'] is True and binding['same_fixed_policy_for_both_inputs'] is True, 'invalid saved CF')
                for key, expected in [('input_hash', row['input_hash']), ('weights_hash', weights['hash']),
                                      ('sidecar_hash', src['actor_state_sha256']), ('sidecar_key', src['capture_record_id']),
                                      ('action_map_hash', src['action_map_hash'])]:
                    require(binding[key] == expected, 'CF binding mismatch '+key)
                sidecar = source_file.parent/src['actor_state_ref']['file']
                if sidecar.exists():
                    tracked(sidecar)
                    require(used[sidecar.relative_to(ROOT).as_posix()] == binding['sidecar_hash'], 'sidecar hash mismatch')
                else:
                    anomalies.append(dict(method=method,sample_id=sid,kind='sidecar_not_locally_available',severity='provenance_gap', detail=str(sidecar)))
                require(native['action_id'] == src['proposed_action_id'] and native['record_id'] == sid and native['agent'] == row['agent_id'], 'CF target action mismatch')
                values.update(cf_values(cf, len(row['action_catalog'])))
                require(math.isclose(cf['probability_drop'], values['Drop_pp']/100, abs_tol=1e-12), 'CF drop mismatch')
                require(cf['argmax_changed'] == bool(values['Flip']) and cf['success'] == bool(values['Flip']), 'CF success mismatch')
                # Unsuccessful searches display top-k single-bit sensitivities;
                # cf_meta alone records the attempted greedy edit set.
                if values['Flip']:
                    require(set(u['feature_index'] for u in native['explanation_units']) == set(cf['changed_feature_indices']), 'successful CF edit/output mapping mismatch')
                require(len(native['grounding_refs']) == len(native['explanation_units']), 'CF grounding count mismatch')
                values['display_kind'] = 'successful_edit_features' if values['Flip'] else 'single_feature_sensitivity_fallback'
                values['display_feature_indices'] = [u['feature_index'] for u in native['explanation_units']]
                for unit, ref in zip(native['explanation_units'], native['grounding_refs']):
                    require(unit['unit_id'] == ref['unit_id'] and ref['key'] == src['capture_record_id']
                            and ref['feature'] in cf['mutable_bits'], 'CF grounding binding mismatch')
                require(res['final_action'] == row['action_catalog'][cf['counterfactual_argmax']], 'CF final action mismatch')
                require(res['cost']['policy_forwards'] == binding['policy_forwards'], 'CF forward counts disagree')
                values.update(cf_meta=cf, verification_binding=binding, target_action_id=native['action_id'], policy_forwards=res['cost']['policy_forwards'])
            else:
                scored_line, scored = scored_index[sid]
                require(scored['evaluation_version'] == VERSION and scored['result_hash'] == res['result_hash']
                        and scored['input_hash'] == row['input_hash'] and scored['context_hash'] == contexts[sid]['context_hash']
                        and scored['source'] == src and scored['run_id'] == digest(manifest), 'EDDC scored binding mismatch')
                require(scored['eligibility'] == 'APPLICABLE' and scored['generation_state'] == 'COMPLETED'
                        and scored['parse_state'] == 'VALID', 'EDDC completion mismatch')
                require(native == native_panel[sid][1]['captured_result'] == native_source[src['capture_record_id']][1], 'EDDC native output mismatch')
                require(native['output_hash'] == digest(native['pipeline_output']), 'EDDC output hash mismatch')
                require(scored['native_reason_fields'] == native_fields('eddc', native), 'EDDC native text mapping mismatch')
                check_spans(scored)
                frozen = raw_source[src['capture_record_id']]['frozen_f_input']
                catalog = evidence_catalog(frozen)  # Same saved v2.1 catalog; no classify/verify/score call.
                counts = Counter(c['label'] for c in scored['claims'])
                for claim in scored['claims']:
                    for ev in claim['evidence']:
                        require(ev in catalog and ev['value_hash'] == digest(ev['value']), 'EDDC evidence pointer/value mismatch')
                        pointer(frozen, ev['path'])
                        require(ev['step'] == claim['step'], 'EDDC time binding mismatch')
                    require(bool(claim['evidence']) == (claim['label'] in ('M','C')), 'EDDC label/evidence availability mismatch')
                    claims_audit.append(dict(sample_id=sid, claim_id=claim['claim_id'], label=claim['label'], rule=claim['rule'],
                                             occurrences=claim['occurrences'], evidence=claim['evidence'],
                                             source_file=(score_root/'records.jsonl').relative_to(ROOT).as_posix(), source_line=scored_line, audit_status='PASS'))
                    flat_claims.append(dict(sample_id=sid,method_id='eddc',**claim))
                flat_excluded.extend(dict(sample_id=sid,**e) for e in scored['excluded'])
                values.update(M=counts['M'], C=counts['C'], U=counts['U'], has_facts=bool(scored['claims']),
                              occurrences=sum(len(c['occurrences']) for c in scored['claims']), excluded=len(scored['excluded']),
                              scored_source=(score_root/'records.jsonl').relative_to(ROOT).as_posix(), scored_line=scored_line)
            method_rows.append(item)
        data.extend(method_rows)
        assigned = [r['sample_id'] for r in method_rows]
        app = [r for r in method_rows if r['applicable']]
        valid = [r for r in app if r['valid_completed']]
        vids = [r['sample_id'] for r in valid]
        metric(method, 'ApplicableAssigned', len(app), len(assigned), assigned)
        metric(method, 'ValidApplicable', len(valid), len(app), [r['sample_id'] for r in app])
        if method in ('rule_constraint','ruleshield_dt'):
            for name in ('PathAgreement','TeacherAgreement','RuleRefOutputCoverage'):
                metric(method, name, sum(r['values'][name] for r in valid), len(valid), vids)
            metric(method,'RuleRefValidity',sum(r['values']['RuleRefValidity'] for r in valid),sum(r['values']['RuleRefCount'] for r in valid),vids)
            if model:
                depth, leaves = tree_shape(model['tree'])
                metric(method,'TreeDepth',depth,1,vids,'edges')
                metric(method,'TreeLeaves',leaves,1,vids,'leaves')
        elif method == 'bentham':
            for cond in ('cot','no_cot','shuffle','no_content'):
                metric(method,cond+'_TaskAccuracy',sum(r['values']['conditions'][cond]['correct'] for r in valid),len(valid),vids)
            for name, first, second, field in [('U_raw','cot','no_cot','semantic'),('ShuffleSemanticAgreement','no_cot','shuffle','semantic'),('U_position','no_cot','shuffle','letter'),('NoContentSemanticAgreement','no_cot','no_content','semantic')]:
                metric(method,name,sum(r['values']['conditions'][first][field] == r['values']['conditions'][second][field] for r in valid),len(valid),vids)
            raw = next(m for m in metrics if m['method']==method and m['metric']=='U_raw')['numerator']
            pos = next(m for m in metrics if m['method']==method and m['metric']=='U_position')['numerator']
            metric(method,'U_norm',raw,pos,vids)
            marginals = [Counter(r['values']['conditions'][c]['semantic'] for r in valid) for c in ('cot','no_cot')]
            pe = sum(marginals[0][v]*marginals[1][v] for v in ('YES','NO'))/len(valid)**2
            metric(method,'kappa',raw/len(valid)-pe,1-pe,vids,'coefficient')
        elif method == 'policy_input_cf':
            for name, unit in [('Flip','fraction'),('Drop_pp','percentage_points'),('Edit_all','edited_features')]:
                metric(method,name,sum(r['values'][name] for r in valid),len(valid),vids,unit)
            successes = [r for r in valid if r['values']['Flip'] == 1]
            metric(method,'Edit_success',sum(r['values']['Edit_all'] for r in successes),len(successes),[r['sample_id'] for r in successes],'edited_features_conditional_on_flip')
            metric(method,'SavedUniquePolicyForwards',sum(r['values']['policy_forwards'] for r in valid),1,vids,'historical_forwards')
        else:
            require(flat_claims == lines(score_root/'claims.jsonl'), 'flat claim table mismatch')
            require(flat_excluded == lines(score_root/'excluded.jsonl'), 'flat excluded table mismatch')
            counts = factual_counts([scored_index[s][1] for s in selected_ids])
            for name, value in counts['metrics'].items():
                entry = metric(method,name,value['numerator'],value['denominator'],vids)
                if name != 'FactOutputCoverage':
                    entry['denominator_claim_ids'] = [dict(sample_id=s,claim_id=c['claim_id']) for s in selected_ids
                        for c in scored_index[s][1]['claims'] if name == 'VerificationCoverage' or c['label'] in ('M','C')]

    # Independent arithmetic checks for all existing Table 7 rows, no rescoring.
    table7 = {}
    for dataset in ('main100','eval100','dev10'):
        directory = ANALYSIS/(dataset+'_eddc')
        for name in ('records.jsonl','summary.json'):
            tracked(directory/name)
        if (directory/'completion.json').exists():
            tracked(directory/'completion.json')
            for name, expected in read(directory/'completion.json')['files'].items():
                require(file_hash(directory/name) == expected, 'scoring artifact hash mismatch '+dataset+'/'+name)
        records = lines(directory/'records.jsonl')
        unique(records)
        for record in records:
            require(record['evaluation_version'] == VERSION, 'mixed scoring version')
            check_spans(record)
        counts = factual_counts(records)
        saved = read(directory/'summary.json')
        for key in ('assigned','applicable','completed','M','C','U'):
            require(counts[key] == saved[key], 'saved factual count mismatch '+dataset+'/'+key)
        for name, value in counts['metrics'].items():
            for key in ('numerator','denominator','value','status'):
                require(value[key] == saved['metrics'][name][key], 'saved factual metric mismatch '+dataset+'/'+name)
        table7[dataset] = counts
    typed = read(tracked(ANALYSIS/'typed_diagnostics.json'))
    for m in metrics:
        if m['method'] == 'eddc': continue
        old = typed[runs[m['method']].name]['metrics'].get(m['metric'])
        if isinstance(old,dict) and 'numerator' in old:
            matches = all(old[k] == m[k] or (isinstance(old[k],float) and isinstance(m[k],float) and math.isclose(old[k],m[k],abs_tol=1e-12)) for k in ('numerator','denominator','value','status'))
            crosschecks.append(dict(method=m['method'],metric=m['metric'],matches=matches,old=old,new=m))
    require(all(c['matches'] for c in crosschecks), 'saved typed summary differs; inspect crosschecks')
    # Pin every pure helper actually imported, for audit reproducibility.
    for filename in ('contracts.py','artifacts.py','minimum_io.py','projection.py','rules.py','splits.py','scoring.py','bentham.py','minimum_scoring.py'):
        tracked(ROOT/'eddc/contrast_experiment/frozen_verifiability_v1'/filename, True)
    tracked(ROOT/'eddc/contrast_experiment/CounterfactualRL-main/4.cage4_case_study/code/cage4_cf_explain.py')
    for rel, before in used.items():
        require(file_hash(ROOT/rel) == before, 'input modified during audit '+rel)
    write_rows('record_audit.jsonl', data)
    write_csv('record_audit.csv',data,['method','sample_id','input_hash','source_episode','capture_record_id','applicable','valid_completed','terminal_status','source_file','source_line','input_file','input_line','fullf_input_file','fullf_input_line','audit_status','values'])
    write_rows('claim_audit.jsonl',claims_audit)
    write_json('metrics.json',metrics)
    write_csv('metrics.csv',metrics,['method','metric','numerator','denominator','value','unit','status','sample_ids','numerator_sample_ids'])
    write_json('table7_check.json',table7)
    write_json('crosschecks.json',crosschecks)
    write_json('anomalies.json',anomalies)
    write_json('source_hashes.json',used)
    write_json('audit_summary.json',dict(status='PASS' if not anomalies else 'PASS_WITH_PROVENANCE_GAPS',
        record_count=len(data),claim_count=len(claims_audit),metric_count=len(metrics),
        source_files=len(used),anomaly_count=len(anomalies),duplicate_ids=0,missing_results=0,orphan_results=0,
        wrong_input_bindings=0,development_evaluation_mixing=0,scoring_version=VERSION,
        additional_model_calls=0,additional_policy_forwards=0,tree_fits=0,rescored_claims=0,
        scope='saved-record identity, rule-path replay, typed arithmetic and existing EDDC evidence pointers; no label reassessment'))
    failure = HERE/'audit_failure.json'
    if failure.exists():
        write_json('audit_failure.json',dict(status='RESOLVED', latest_audit='audit_summary.json',
            note='Initial audit implementation assumed display features equaled attempted edits and every claim had a top-level span. Checked actual contracts and corrected only the new audit; no source data or labels changed.'))
    print(json.dumps(read(HERE/'audit_summary.json'),indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write_json('audit_failure.json',dict(status='FAILED',error=str(exc),error_type=type(exc).__name__))
        raise
