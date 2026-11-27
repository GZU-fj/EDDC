"""Read-only verification; reporting is written only to a separate audit destination."""
import copy
from .common import *
from .engine import plan_for, summary_for, metrics_for, mask_plan, selected_mask, good_control, validate_posthoc_schema, strict_posthoc
from eddc_fixed_decision_xai.provenance_v2_1_2 import build_view, valid_hash, compare

def evaluate(output,records,certificates,identity,imports=None):
    report={'version':VERSION,'status':'FAIL','exit_code':2,'structural_pass':False,'technical_complete':False,
            'exploratory_success':False,'formal_allowed':False,'errors':[],'metrics_status':'NOT_COMPUTED'}
    metrics=None
    def check(ok,code):
        if not ok:report['errors'].append(code)
    try:
        output=Path(output);plan=plan_for(records)
        check(load(output/'run_identity.json')==identity,'IDENTITY_MISMATCH')
        check(identity.get('version')==VERSION and identity.get('track')==TRACK,'CROSS_VERSION')
        for name,data in [('records',records),('reference_certificates',certificates),('trial_plan',plan),('trial_plan.lock',plan)]:
            check(read_objects(output/(name+'.jsonl'))==data,'FROZEN_'+name.upper()+'_MISMATCH')
        results=read_objects(output/'results.jsonl');attempts=read_objects(output/'attempts.jsonl')
        manifest=load(output/'run_manifest.json')
        expected={t['trial_id']:t for t in plan};by_id={r['record_id']:r for r in records};certs={r['record_id']:r for r in certificates}
        summary=summary_for(results,plan,attempts)
        check(load(output/'summary.json')==summary,'SUMMARY_MISMATCH')
        check(not summary['duplicate_trial_ids'] and not summary['foreign_trial_ids'],'TRIAL_IDENTITY_ERROR')
        check(manifest.get('run_identity_hash')==digest(identity) and manifest.get('run_identity')==identity,'MANIFEST_IDENTITY')
        usage=summary['usage']
        check(not usage['identity_errors'] and not usage['foreign_attempt_ids'] and not any(usage['duplicate_attempt_ids'].values()),'ATTEMPT_IDENTITY')
        check(all(a.get('trial_id') in expected for a in attempts if a.get('event')=='api_attempt_started'),'ATTEMPT_FOREIGN_TRIAL')
        mask_rows=read_objects(output/'mask_plans.jsonl');masks={(m['record_id'],m['method']):m for m in mask_rows}
        check(len(masks)==len(mask_rows),'DUPLICATE_MASK_PLAN')
        seen={};used_masks=set()
        for r in results:
            tid=r.get('trial_id');t=expected.get(tid)
            if not t:continue
            record=by_id[t['record_id']];rid=t['record_id'];kind=t['kind'];method=t['method']
            check(all(r.get(k)==v for k,v in t.items()),'RESULT_TRIAL_FIELDS')
            check(r.get('run_identity_hash')==digest(identity),'RESULT_IDENTITY')
            check(r.get('historical_y')==record['historical_y'] and r.get('source_input_hash')==record['input_hash'],'F_OR_Y_CHANGED')
            check(r.get('reference_certificate_hash')==certs[rid]['certificate_hash'],'CERTIFICATE_REFERENCE')
            check(r.get('historical_decision_view_hash')==record['historical_decision_view']['view_hash'],'HISTORICAL_VIEW_REFERENCE')
            f_input=record['frozen_f_input']
            shared=[v for v in seen.values() if v['record_id']==rid and v['kind'] in ('baseline','control')]
            controls_ok=len(shared)==2 and all(good_control(v) for v in shared)
            if kind not in ('baseline','control') and not controls_ok:
                check(r['status']=='BLOCKED' and not r.get('executed_F') and r.get('effect') is None,'DEPENDENCY_BYPASS')
            if kind=='posthoc' and r['status']==core.VALID:
                parsed=r.get('parsed_response');validate_posthoc_schema(parsed)
                check(r.get('adapted_explanation')==strict_posthoc(parsed,record),'POSTHOC_ADAPTER_MISMATCH')
                check(r.get('raw_response') and __import__('json').loads(r['raw_response'][-1])==parsed,'POSTHOC_RAW_MISMATCH')
                if r.get('import_certificate'):
                    expected_import=(imports or {}).get(rid)
                    check(expected_import is not None and all(r.get(k)==v for k,v in (expected_import or {}).items()),'IMPORT_SOURCE_CHANGED')
                    check(not any(a.get('trial_id')==tid and a.get('event')=='api_attempt_started' for a in attempts),'IMPORTED_USAGE_COUNTED_AS_NEW')
                else:
                    raw_rows=[a for a in attempts if a.get('trial_id')==tid and a.get('status')=='RETURNED']
                    accepted=[a for a in attempts if a.get('trial_id')==tid and a.get('schema_validation_status')=='VALID']
                    check(bool(raw_rows) and raw_rows[-1].get('raw_response')==r['raw_response'][-1] and len(accepted)==1,'POSTHOC_ACCEPTED_SOURCE')
            if kind in ('delete','random_delete') and r.get('mask_plan_hash'):
                ph=[v for v in seen.values() if v['record_id']==rid and v['kind']=='posthoc']
                check(controls_ok and len(ph)==1 and ph[0]['status']==core.VALID,'DELETE_DEPENDENCY')
                ids=certs[rid]['deletion_unit_ids'] if method=='eddc_native' else ph[0]['adapted_explanation']['evidence_unit_ids']
                rebuilt=mask_plan(record,ids,method);m=masks.get((rid,method));used_masks.add((rid,method))
                check(m==rebuilt and r['mask_plan_hash']==rebuilt['mask_plan_hash'],'MASK_CHANGED')
                commits=[(i,a) for i,a in enumerate(attempts) if a.get('status')=='MASK_PLAN_COMMITTED' and a.get('mask_plan_hash')==rebuilt['mask_plan_hash']]
                starts=[i for i,a in enumerate(attempts) if a.get('trial_id')==tid and a.get('event')=='api_attempt_started']
                check(len(commits)==1 and all(commits[0][0]<i for i in starts),'MASK_NOT_COMMITTED_BEFORE_API')
                transformed,ids=selected_mask(record,t,rebuilt)
                check(r.get('removed_ids')==ids and r.get('k')==rebuilt['k'],'MASK_IDS_CHANGED')
                if transformed['status']==core.VALID:f_input=transformed['input']
                else:check(r['status']==transformed['status'] and not r.get('executed_F') and r.get('effect') is None,'INVALID_MASK_MEASURED')
            check(r.get('transformed_input_hash')==digest(f_input),'TRANSFORMED_INPUT_HASH')
            if r.get('executed_F') and r.get('observed_y') is not None:
                view=r.get('_observed_decision_view');check(bool(view) and valid_hash(view),'OBSERVED_VIEW_HASH')
                if view:
                    src=view['source'];path=(output/src['file']).resolve()
                    check(path.parent==(output/'decision_sources').resolve(),'SOURCE_PATH_ESCAPE')
                    if path.parent!=(output/'decision_sources').resolve():continue
                    envelope=load(path)
                    check(core.sha256_file(path)==src['file_sha256'] and digest(envelope)==src['row_hash'],'SOURCE_HASH')
                    check(envelope['pipeline_output']==r['raw_response'] and envelope['selected_y']==r['observed_y'],'SOURCE_OUTPUT')
                    check(envelope['input_proof']['f_input']==f_input and envelope['input_proof']['trial_id']==tid,'SOURCE_INPUT_BINDING')
                    assoc={k:record[k] for k in ('record_id','episode','step','agent')}
                    check(build_view(r['observed_y'],r['raw_response'],assoc,src,envelope['association'],envelope['input_proof'])==view,'OBSERVED_VIEW_REBUILD')
                    eq=compare(record['historical_y'],r['observed_y'],record['historical_decision_view'],view)
                    check(r.get('decision_equivalence')==eq,'DECISION_COMPARISON')
                    expected_effect=int(not eq['equivalent']) if kind in ('delete','random_delete') and r['status']==core.VALID and eq['equivalent'] is not None else None
                    check(r.get('effect')==expected_effect,'EFFECT_MISMATCH')
            elif r.get('effect') is not None:check(False,'UNEXECUTED_EFFECT')
            seen[tid]=r
        # A budget/circuit stop may occur after a durable mask commit but before
        # the first dependent result. Rebuild that pending plan, never call it an effect.
        for rid,method in set(masks)-used_masks:
            ph=[v for v in seen.values() if v['record_id']==rid and v['kind']=='posthoc']
            shared=[v for v in seen.values() if v['record_id']==rid and v['kind'] in ('baseline','control')]
            permitted=rid in by_id and method in ('eddc_native','generic_llm_posthoc') and len(ph)==1 and ph[0]['status']==core.VALID and len(shared)==2 and all(good_control(v) for v in shared)
            check(permitted,'UNREFERENCED_MASK_PLAN')
            if permitted:
                ids=certs[rid]['deletion_unit_ids'] if method=='eddc_native' else ph[0]['adapted_explanation']['evidence_unit_ids']
                rebuilt=mask_plan(by_id[rid],ids,method)
                check(masks[(rid,method)]==rebuilt,'PENDING_MASK_CHANGED')
                check(sum(a.get('status')=='MASK_PLAN_COMMITTED' and a.get('mask_plan_hash')==rebuilt['mask_plan_hash'] for a in attempts)==1,'PENDING_MASK_COMMIT_MISSING')
        report['structural_pass']=not report['errors']
        if report['structural_pass']:
            metrics=metrics_for(results,plan)
            check(load(output/'metrics.json')==metrics,'METRICS_MISMATCH')
            report['metrics_status']='DESCRIPTIVE_SUBSET_ONLY'
        report['structural_pass']=not report['errors']
        complete=bool(records) and not summary['missing_trial_ids'] and not summary['failure_count'] and usage['usage_status']=='RECORDED' and any(r.get('effect') in (0,1) for r in results)
        report.update(summary_exact_match=load(output/'summary.json')==summary,usage=usage,missing=len(summary['missing_trial_ids']),run_status=manifest['run_status'])
        report['technical_complete']=complete and manifest.get('run_status')=='completed' and manifest.get('experiment_complete') is True
        if metrics is not None and not report['technical_complete']:report['metrics_status']='PARTIAL_DIAGNOSTIC'
        report['exploratory_success']=report['technical_complete'] and report['structural_pass']
        if report['exploratory_success']:report.update(status='PASS',exit_code=0)
        if manifest.get('run_status')=='internal_error':
            report.update(status='FAIL',exit_code=3)
            report['errors'].append('RUN_INTERNAL_ERROR')
    except (OSError,ValueError,KeyError,TypeError) as exc:report['errors'].append('INPUT_OR_SCHEMA_ERROR:'+type(exc).__name__)
    except Exception as exc:report.update(exit_code=3);report['errors'].append('INTERNAL_ERROR:'+type(exc).__name__)
    report['errors']=sorted(set(report['errors']))
    return report,metrics
