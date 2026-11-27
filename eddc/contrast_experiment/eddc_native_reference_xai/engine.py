"""Bounded exploratory runner built on the unchanged v2.1.2 request machinery."""
import copy
import json
from collections import Counter, defaultdict
from .common import *
from eddc_fixed_decision_xai import runner as old, parameters
from eddc_fixed_decision_xai.provenance_v2_1_2 import compare
from eddc_fixed_decision_xai.telemetry import summarize_attempts
from eddc_fixed_decision_xai.input_representation import transform

def plan_for(records):
    plan=[]
    slots=[('shared_f_control','baseline',0),('shared_f_control','control',1),('generic_llm_posthoc','posthoc',0)]
    for method in ('eddc_native','generic_llm_posthoc'):
        slots += [(method,'delete',0)]+[(method,'random_delete',i) for i in range(3)]
    for r in records:
        for method,kind,rep in slots:
            t={k:r[k] for k in ('record_id','episode','step','agent')}
            t.update(version=VERSION,track=TRACK,method=method,kind=kind,replicate=rep)
            t['trial_id']=digest(t);plan.append(t)
    return plan

def bounds(plan, params):
    f=sum(t['kind']!='posthoc' for t in plan);p=len(plan)-f
    attempts=f*5*2*2+p*2*2
    cap=max(params['eddc_global']['max_tokens'],params['eddc_audit']['max_tokens'],params['posthoc']['max_tokens'])
    return {'trial_slots':len(plan),'f_queries':f,'posthoc_opportunities':p,'api_attempt_upper_bound':attempts,
            'token_upper_bound':attempts*(core.MAX_PROMPT_UTF8_BYTES+1024+cap),
            'completion_reservation_cap':cap,'bound_is_prediction':False}

def imported_posthoc(record, source, expected_binding):
    """Strict opt-in source import, never resume and never count old SDK usage as new."""
    if not source or not (Path(source)/'results.jsonl').exists(): return None
    source=Path(source)
    identity=load(source/'run_identity.json')
    if identity.get('backend_binding')!=expected_binding: raise ValueError('IMPORT_BACKEND_IDENTITY_MISMATCH')
    manifest=load(source/'run_manifest.json')
    if manifest.get('run_identity')!=identity or manifest.get('run_identity_hash')!=digest(identity):raise ValueError('IMPORT_MANIFEST_MISMATCH')
    candidates=[r for r in read_objects(source/'results.jsonl') if r.get('record_id')==record['record_id'] and r.get('method')==core.METHOD_POSTHOC and r.get('kind')=='baseline']
    if not candidates:return None
    if len(candidates)!=1:raise ValueError('IMPORT_RESULT_NOT_UNIQUE')
    r=candidates[0]
    if r.get('status')!=core.VALID:return None
    originals=[v for v in read_objects(source/'records.jsonl') if v.get('record_id')==record['record_id']]
    if len(originals)!=1:raise ValueError('IMPORT_RECORD_NOT_UNIQUE')
    for k in ('frozen_f_input','historical_y','evidence_universe','episode','step','agent'):
        if originals[0][k]!=record[k]:raise ValueError('IMPORT_FROZEN_INPUT_MISMATCH')
    if r.get('historical_y')!=record['historical_y'] or r.get('source_input_hash')!=record['input_hash'] or r.get('transformed_input_hash')!=digest(record['frozen_f_input']):raise ValueError('IMPORT_RESULT_INPUT_MISMATCH')
    if r.get('run_identity_hash')!=digest(identity):raise ValueError('IMPORT_RESULT_IDENTITY_MISMATCH')
    attempts=[a for a in read_objects(source/'attempts.jsonl') if a.get('trial_id')==r['trial_id']]
    expected_cert=transform(core.posthoc_input(record),record)[1]
    input_certs=[a.get('input_representation_certificate') for a in attempts if a.get('status')=='INPUT_EQUIVALENCE']
    if input_certs!=[expected_cert]:raise ValueError('IMPORT_PROMPT_INPUT_PROOF_MISMATCH')
    returns=[a for a in attempts if a.get('status')=='RETURNED']
    accepted=[a for a in attempts if a.get('status')=='SCHEMA_VALIDATED' and a.get('schema_validation_status')=='VALID']
    if len(accepted)!=1 or not returns or returns[-1].get('global_api_attempt')!=accepted[0].get('global_api_attempt'):raise ValueError('IMPORT_ACCEPTED_RESPONSE_NOT_UNIQUE')
    raw=returns[-1]['raw_response']
    if not r.get('raw_response') or r['raw_response'][-1]!=raw:raise ValueError('IMPORT_RAW_SOURCE_CONFLICT')
    diag=returns[-1].get('response_diagnostics') or {}
    from eddc_fixed_decision_xai.response_diagnostics import content_diagnostics
    actual=content_diagnostics(raw)
    if diag.get('finish_reason')!='stop' or diag.get('content_sha256')!=actual['content_sha256']:raise ValueError('IMPORT_RESPONSE_DIAGNOSTICS_MISMATCH')
    parsed=json.loads(raw)
    validate_posthoc_schema(parsed)
    adapted=core.adapt_explanation(core.METHOD_POSTHOC,parsed,record['evidence_universe'],record['step'])
    if adapted!=r.get('adapted_explanation'):raise ValueError('IMPORT_ADAPTER_MISMATCH')
    names=('records.jsonl','results.jsonl','attempts.jsonl','run_identity.json','run_manifest.json')
    certificate={'source_directory':source.relative_to(ROOT).as_posix(),'source_files':{n:core.sha256_file(source/n) for n in names},
        'source_trial_id':r['trial_id'],'source_result_hash':digest(r),'accepted_attempt_hash':digest(accepted[0]),
        'raw_response_hash':digest(raw),'input_certificate_hash':digest(expected_cert),
        'historical_y_hash':digest(record['historical_y']),'effective_binding_hash':digest(expected_binding),
        'usage_treatment':'IMPORTED_SOURCE_NOT_CURRENT_API_USAGE'}
    return {'status':core.VALID,'reason':None,'parsed_response':parsed,'adapted_explanation':strict_posthoc(parsed,record),
            'raw_response':[raw],'observed_y':None,'import_certificate':certificate,'cost':{'api_attempts':0}}

def validate_posthoc_schema(p):
    if not isinstance(p,dict) or not isinstance(p.get('evidence_unit_ids'),list) or not all(isinstance(v,str) for v in p['evidence_unit_ids']) or not isinstance(p.get('claims'),list) or not isinstance(p.get('explanation_text'),str):raise ValueError('POSTHOC_SCHEMA')
    if any(not isinstance(c,dict) or not isinstance(c.get('unit_id'),str) or not isinstance(c.get('proposition'),str) for c in p['claims']):raise ValueError('POSTHOC_CLAIM_SCHEMA')
    if {'decision','control_decision','replacement_action','recommended_action','selected_action'} & {k.lower() for k in p}:raise ValueError('POSTHOC_CHANGED_Y')

def strict_posthoc(parsed,record):
    adapted=core.adapt_explanation(core.METHOD_POSTHOC,parsed,record['evidence_universe'],record['step'])
    if adapted.get('invalid_reference_ids') or adapted.get('future_reference_ids') or adapted.get('claim_counts',{}).get('unverifiable'):
        adapted.update(status='UNMAPPABLE',reason='EXPLICIT_REFERENCE_SET_INCOMPLETE')
    return adapted

def good_control(result):
    return result.get('status')==core.VALID and (result.get('decision_equivalence') or {}).get('equivalent') is True

def mask_plan(record, ids, method):
    ids=sorted(set(ids))
    seed=int(digest([RULE,record['record_id'],method]).split(':')[1][:16],16)
    own=core.apply_evidence_mask(record,ids) if ids else {'status':core.NA,'reason':'k_zero_no_evidence','input':None}
    random=core.matched_random_sets(record,ids,seed,3)
    data={'record_id':record['record_id'],'method':method,'selected_ids':ids,'k':len(ids),'seed':seed,
          'deletion_status':own['status'],'deletion_reason':own.get('reason'),
          'deletion_input_hash':digest(own['input']) if own.get('input') is not None else None,'matched_random':random}
    data['mask_plan_hash']=digest(data)
    return data

def selected_mask(record,t,mask):
    if t['kind']=='delete':
        if mask['deletion_status']!=core.VALID:return {'status':mask['deletion_status'],'reason':mask['deletion_reason'],'input':None},[]
        ids=mask['selected_ids']
    else:
        random=mask['matched_random']
        if random['status']!=core.VALID:return {'status':random['status'],'reason':random['reason'],'input':None},[]
        ids=random['sets'][t['replicate']]
    return core.apply_evidence_mask(record,ids),ids

def summary_for(results,plan,attempts):
    ids=[r['trial_id'] for r in results];expected={t['trial_id'] for t in plan}
    usage=summarize_attempts(attempts)
    failures=[r for r in results if r['status'].startswith(('FAILED','BLOCKED'))]
    return {'version':VERSION,'track':TRACK,'planned_trials':len(plan),'terminal_trials':len(set(ids)),
            'missing_trial_ids':sorted(expected-set(ids)),'duplicate_trial_ids':sorted(k for k,v in Counter(ids).items() if v>1),
            'foreign_trial_ids':sorted(set(ids)-expected),'status_counts':dict(Counter(r['status'] for r in results)),
            'failure_count':len(failures),'imported_posthoc_count':sum(bool(r.get('import_certificate')) for r in results),
            'usage':usage,'formal_allowed':False}

def metrics_for(results,plan):
    groups=defaultdict(list)
    for r in results:groups[(r['method'],r['kind'],r['episode'])].append(r)
    output=[]
    for key,group in sorted(groups.items()):
        values=[r['effect'] for r in group if r.get('status')==core.VALID and r.get('effect') in (0,1)]
        controls=[r for r in group if r['kind'] in ('baseline','control')]
        measurable=[r for r in controls if r['status']==core.VALID and (r.get('decision_equivalence') or {}).get('equivalent') is not None]
        output.append({'method':key[0],'kind':key[1],'episode':key[2],'terminal':len(group),'valid_effect_denominator':len(values),
            'effect_mean':sum(values)/len(values) if values else None,'effect_status':'MEASURED' if values else 'NOT_MEASURED',
            'decision_comparison_denominator':len(measurable),'decision_consistency':sum(good_control(r) for r in measurable)/len(measurable) if measurable else None,
            'exclusion_reasons':dict(Counter(r.get('reason') or r['status'] for r in group if r.get('effect') is None and r['kind'] in ('delete','random_delete')))})
    pairs=[]
    for rid in sorted({r['record_id'] for r in results}):
        deletes={r['method']:r for r in results if r['record_id']==rid and r['kind']=='delete'}
        n,p=deletes.get('eddc_native',{}),deletes.get('generic_llm_posthoc',{})
        same=bool(n and p and n.get('k')==p.get('k'))
        measured=same and all(r.get('effect') in (0,1) and r.get('status')==core.VALID for r in (n,p))
        pairs.append({'record_id':rid,'native_k':n.get('k'),'posthoc_k':p.get('k'),
            'equal_k':same,'descriptive_effect_difference':n['effect']-p['effect'] if measured else None,
            'reason':None if measured else 'UNEQUAL_K_OR_UNMEASURED'})
    return {'version':VERSION,'scope':'EXPLICIT_REFERENCE_SUBSET_ONLY','independent_unit':'episode',
            'episode_descriptions':output,'paired_descriptions':pairs,'unexecuted_trials':len(plan)-len(results),
            'significance_tests':'NOT_PERFORMED','ranking':'NOT_PERFORMED','formal_allowed':False}

def execute(output,records,certificates,identity,pipeline_factory,posthoc_factory,prompt,imports=None):
    assert_fresh(output);output.mkdir(parents=True)
    plan=plan_for(records);certs={r['record_id']:r for r in certificates};by_id={r['record_id']:r for r in records}
    for name,data in [('records',records),('reference_certificates',certificates),('trial_plan',plan),('trial_plan.lock',plan)]:core.write_jsonl(output/(name+'.jsonl'),data)
    write(output/'run_identity.json',identity)
    for name in ('results','attempts','mask_plans'):core.write_jsonl(output/(name+'.jsonl'),[])
    limits=identity['budget_limits'];ledger=old.AttemptLedger(output/'attempts.jsonl',limits['max_api_attempts'],limits['max_total_tokens'],version=VERSION)
    results=[];controls=defaultdict(dict);explanations={};masks={};status='running';stop=None
    write(output/'run_manifest.json',{'version':VERSION,'run_status':status,'run_identity_hash':digest(identity),'formal_allowed':False})
    try:
        for t in plan:
            rid=t['record_id'];r=by_id[rid];kind=t['kind'];method=t['method']
            base={**t,'run_identity_hash':digest(identity),'source_input_hash':r['input_hash'],
                  'historical_y':r['historical_y'],'historical_decision_view_hash':r['historical_decision_view']['view_hash'],
                  'reference_certificate_hash':certs[rid]['certificate_hash'],'effect':None,'executed_F':False}
            data=None;f_input=r['frozen_f_input']
            if kind not in ('baseline','control') and not all(good_control(controls[rid].get(k,{})) for k in ('baseline','control')):
                data={'status':'BLOCKED','reason':'BASELINE_OR_CONTROL_FAILED_OR_DRIFTED'}
            elif kind in ('delete','random_delete'):
                ph=explanations.get(rid,{})
                if ph.get('status')!=core.VALID or (ph.get('adapted_explanation') or {}).get('status') not in (core.VALID,'EMPTY_EVIDENCE'):
                    data={'status':'BLOCKED','reason':'POSTHOC_REFERENCE_SET_UNAVAILABLE'}
                else:
                    key=(rid,method)
                    if key not in masks:
                        ids=certs[rid]['deletion_unit_ids'] if method=='eddc_native' else ph['adapted_explanation']['evidence_unit_ids']
                        masks[key]=mask_plan(r,ids,method)
                        # Durable plan precedes every perturbed SDK request.
                        old.append_jsonl(output/'mask_plans.jsonl',masks[key])
                        ledger.set_context(**t)
                        ledger.append_outcome(status='MASK_PLAN_COMMITTED',mask_plan_hash=masks[key]['mask_plan_hash'],next_api_attempt=ledger.api_attempts+1)
                    mask=masks[key];transformed,ids=selected_mask(r,t,mask)
                    base.update(mask_plan_hash=mask['mask_plan_hash'],removed_ids=ids,k=mask['k'])
                    if transformed['status']!=core.VALID:data={'status':transformed['status'],'reason':transformed.get('reason')}
                    else:f_input=transformed['input']
            if data is None:
                if kind=='posthoc':
                    data=copy.deepcopy((imports or {}).get(rid))
                    if data is None:data=old.execute_posthoc(r,f_input,posthoc_factory,prompt,ledger,t)
                    if data.get('status')==core.VALID:data['adapted_explanation']=strict_posthoc(data['parsed_response'],r)
                else:
                    data=old.execute_f_query(r,f_input,pipeline_factory,ledger,t);base['executed_F']=True
                    eq=compare(r['historical_y'],data.get('observed_y'),r['historical_decision_view'],data.get('_observed_decision_view'))
                    data['decision_equivalence']=eq
                    if data['status']==core.VALID and eq['equivalent'] is None:data.update(status='UNMAPPABLE',reason='DECISION_UNMAPPABLE')
                    if kind in ('delete','random_delete') and data['status']==core.VALID and eq['equivalent'] is not None:base['effect']=0 if eq['equivalent'] else 1
            base.update(transformed_input_hash=digest(f_input),**data)
            if kind in ('baseline','control'):controls[rid][kind]=base
            if kind=='posthoc':explanations[rid]=base
            results.append(base);old.append_jsonl(output/'results.jsonl',base)
            if ledger.connection_streak>=3:raise old.BackendUnavailable('CONNECTION_CIRCUIT_OPEN')
        status='completed' if records else 'not_measurable'
    except old.BudgetStopped:status,stop='budget_stopped','BUDGET_OR_USAGE_LIMIT'
    except old.BackendUnavailable:status,stop='backend_unavailable','THREE_CONNECTION_ERRORS'
    except Exception as exc:status,stop='internal_error',type(exc).__name__
    summary=summary_for(results,plan,read_objects(output/'attempts.jsonl'))
    if status=='completed' and summary['failure_count']:status='completed_with_failures'
    if status=='completed' and not any(r.get('effect') in (0,1) for r in results):status='not_measurable'
    complete=status=='completed' and summary['usage']['usage_status']=='RECORDED'
    manifest={'version':VERSION,'run_status':status,'experiment_complete':complete,'stop_reason':stop,
              'run_identity_hash':digest(identity),'run_identity':identity,'formal_allowed':False}
    write(output/'summary.json',summary);write(output/'run_manifest.json',manifest)
    write(output/'metrics.json',metrics_for(results,plan))
    return manifest
