#!/usr/bin/env python3
"""Local audits are hermetic. Live modes require the user's explicit server flag."""
import argparse
import contextlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'eddc'),str(HERE.parent)]
from eddc_native_reference_xai.common import *
from eddc_native_reference_xai import references, engine, validation
from eddc_fixed_decision_xai.network_denied import deny_network
from eddc_fixed_decision_xai.response_diagnostics import exception_diagnostics

def prepare(mode,limits=None,root=ROOT,import_source=None):
    panels,certificates,report=references.audit(root)
    main=panels['main'];selected=references.select_records(main,certificates['main'],mode)
    cert_index={r['record_id']:r for r in certificates['main']};selected_certs=[cert_index[r['record_id']] for r in selected]
    bound=binding(root);bound['reference_audit_hash']=digest(report)
    source=Path(import_source) if import_source else root/legacy.OUTPUTS['smoke']
    imports={}
    for r in selected:
        imported=engine.imported_posthoc(r,source,bound['original_backend'])
        if imported is not None:imports[r['record_id']]=imported
    limits=limits or {'max_api_attempts':240 if mode=='smoke' else 6000,'max_total_tokens':10000000}
    if any(type(v)!=int or v<=0 for v in limits.values()):raise ValueError('POSITIVE_EXPLICIT_BUDGET_REQUIRED')
    plan=engine.plan_for(selected)
    identity={'version':VERSION,'track':TRACK,'mode':mode,'binding':bound,'records_hash':digest(selected),
        'certificates_hash':digest(selected_certs),'plan_hash':digest(plan),'budget_limits':limits,
        'reference_coverage':report['panel_statistics'],
        'original_native_status':report['original_native_readiness']['status'],
        'import_source':source.resolve().relative_to(root.resolve()).as_posix(),'imports_hash':digest(imports),
        'formal_allowed':False,'mock_only':False}
    return {'panels':panels,'certificates':certificates,'report':report,'records':selected,
            'selected_certificates':selected_certs,'identity':identity,'imports':imports,'plan':plan,
            'bounds':engine.bounds(plan,bound['original_backend']['effective_parameters'])}

def receipt_check(receipt,bound):
    if receipt.get('version')!=VERSION or receipt.get('binding')!=bound or receipt.get('status')!='PASS':raise ValueError('MATCHING_V2_2_PREFLIGHT_REQUIRED')
    if receipt.get('actual_api_attempts')!=2 or len(receipt.get('paths',[]))!=2 or {p.get('path') for p in receipt['paths']}!={'eddc_pipeline','posthoc'} or not all(p.get('status')=='PASS' and p.get('usage_status')=='RECORDED' for p in receipt['paths']):raise ValueError('INCOMPLETE_PREFLIGHT')

def preflight(output,prepared,factories=None):
    assert_fresh(output);output.mkdir(parents=True)
    receipt={'version':VERSION,'binding':prepared['identity']['binding'],'status':'FAIL','paths':[],
        'max_api_attempts':2,'max_completion_tokens_per_call':64,'formal_allowed':False,
        'time_utc':datetime.now(timezone.utc).isoformat()}
    try:
        pf,hf=factories if factories is not None else engine.parameters.real_factories(ROOT,load(legacy.CONFIG))
        for name in ('eddc_pipeline','posthoc'):
            ledger=engine.old.AttemptLedger(output/(name+'_attempts.jsonl'),1,2112,version=VERSION)
            ledger.set_context(backend_path=name)
            item={'path':name,'status':'FAIL'}
            try:
                backend=pf(lambda _:None).llm_backend if name=='eddc_pipeline' else hf()
                backend.backend.max_tokens=64;backend.set_api_attempt_guard(ledger.before_api_attempt)
                raw=backend.generate([{'role':'user','content':'Return JSON {"ok":true}.'}])
                usage=engine.summarize_attempts(rows(ledger.path))
                item.update(usage_status=usage['usage_status'],response_nonempty=isinstance(raw,str) and bool(raw.strip()),api_attempts=usage['api_attempts'])
                if item['response_nonempty'] and usage['responses_received']==1 and usage['usage_status']=='RECORDED':item['status']='PASS'
            except (Exception,engine.old.BudgetStopped,engine.old.BackendUnavailable) as exc:item['diagnostics']=exception_diagnostics(exc)
            item['api_attempts']=ledger.api_attempts
            receipt['paths'].append(item)
        if all(p['status']=='PASS' for p in receipt['paths']):receipt['status']='PASS'
    except Exception as exc:receipt['diagnostics']=exception_diagnostics(exc)
    receipt['actual_api_attempts']=sum(p.get('api_attempts',0) for p in receipt['paths'])
    write(output/'backend_preflight_receipt.json',receipt)
    return receipt

def save_audit(parent,report,metrics=None):
    parent=Path(parent).resolve()
    if ROOT not in parent.parents or ROOT/'runs' in parent.parents or parent==ROOT/'runs':raise ValueError('AUDIT_OUTPUT_MUST_BE_OUTSIDE_RUNS')
    destination=parent/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid4().hex[:8])
    destination.mkdir(parents=True,exist_ok=False)
    report=dict(report,report_directory=str(destination));write(destination/'validation.json',report)
    if metrics is not None and report.get('structural_pass'):write(destination/'metrics.json',metrics)
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['reference-audit','dry-run','backend-preflight','smoke','validate','exploratory','audit-run'])
    p.add_argument('--output-dir',type=Path);p.add_argument('--input-dir',type=Path);p.add_argument('--report-dir',type=Path)
    p.add_argument('--receipt',type=Path);p.add_argument('--smoke-dir',type=Path);p.add_argument('--import-source',type=Path)
    p.add_argument('--max-api-attempts',type=int);p.add_argument('--max-total-tokens',type=int)
    p.add_argument('--resume',action='store_true');p.add_argument('--server-execute',action='store_true')
    args=p.parse_args(argv);mode=args.mode
    real=mode in ('backend-preflight','smoke','exploratory');api_boundary_entered=False
    with contextlib.nullcontext() if real else deny_network():
        try:
            if args.resume:raise ValueError('RESUME_UNSUPPORTED_USE_NEW_IDENTITY_DIRECTORY')
            if real and not args.server_execute:raise ValueError('EXPLICIT_USER_SERVER_EXECUTION_REQUIRED')
            if mode in ('validate','audit-run'):
                output=guard(ROOT/(args.input_dir or args.output_dir or OUTPUTS['smoke']))
                before=file_hashes(output);stored=load(output/'run_identity.json')
                if stored.get('version')!=VERSION or stored.get('mode') not in ('smoke','exploratory'):raise ValueError('CROSS_VERSION_RESULTS_FORBIDDEN')
                prepared=prepare(stored['mode'],stored['budget_limits'],import_source=ROOT/stored['import_source'])
                report,metrics=validation.evaluate(output,prepared['records'],prepared['selected_certificates'],prepared['identity'],prepared['imports'])
                report['source_hashes']=before;report['source_files_unchanged']=before==file_hashes(output)
                if not report['source_files_unchanged']:raise ValueError('AUDITED_SOURCE_CHANGED')
                report=save_audit(args.report_dir or HERE/'artifacts/audits',report,metrics)
            else:
                output=guard(ROOT/(args.output_dir or OUTPUTS[mode]));assert_fresh(output)
                selected_mode='smoke' if mode=='smoke' else 'exploratory'
                limits={'max_api_attempts':args.max_api_attempts if args.max_api_attempts is not None else (240 if selected_mode=='smoke' else 6000),
                        'max_total_tokens':args.max_total_tokens if args.max_total_tokens is not None else 10000000}
                prepared=prepare(selected_mode,limits,import_source=args.import_source)
                if mode in ('reference-audit','dry-run'):
                    output.mkdir(parents=True)
                    for panel,certs in prepared['certificates'].items():core.write_jsonl(output/(panel+'_reference_certificates.jsonl'),certs)
                    core.write_jsonl(output/'trial_plan.jsonl',prepared['plan'])
                    core.write_jsonl(output/'selected_records.jsonl',[{k:r[k] for k in ('record_id','episode','step','agent')} for r in prepared['records']])
                    write(output/'run_identity.json',prepared['identity'])
                    report={**prepared['report'],'exit_code':0,'status':'ANALYZED' if mode=='reference-audit' else 'PASS',
                        'selection_rule':'first_eligible_record_id_per_episode_for_smoke; all_eligible_main_for_exploratory',
                        'selected_record_count':len(prepared['records']),'bounds':prepared['bounds'],
                        'exploratory_readiness':'READY' if prepared['records'] else 'NOT_MEASURABLE',
                        'network_backend_instantiated':False}
                    write(output/('reference_audit.json' if mode=='reference-audit' else 'dry_run_manifest.json'),report)
                elif not prepared['records']:
                    output.mkdir(parents=True);report={'version':VERSION,'status':'NOT_MEASURABLE','exit_code':2,'reason':'ZERO_ELIGIBLE_RECORDS','API_called':False,'formal_allowed':False}
                    write(output/'not_measurable.json',report)
                elif mode=='backend-preflight':
                    api_boundary_entered=True
                    report=preflight(output,prepared);report['exit_code']=0 if report['status']=='PASS' else 2
                else:
                    receipt_check(load(ROOT/(args.receipt or OUTPUTS['backend-preflight']/'backend_preflight_receipt.json')),prepared['identity']['binding'])
                    if mode=='exploratory':
                        smoke=guard(ROOT/(args.smoke_dir or OUTPUTS['smoke']));si=load(smoke/'run_identity.json')
                        sp=prepare('smoke',si['budget_limits'],import_source=ROOT/si['import_source'])
                        sr,_=validation.evaluate(smoke,sp['records'],sp['selected_certificates'],sp['identity'],sp['imports'])
                        if sr['status']!='PASS' or si.get('mock_only'):raise ValueError('MATCHING_SUCCESSFUL_REAL_SMOKE_REQUIRED')
                    api_boundary_entered=True
                    factories=engine.parameters.real_factories(ROOT,load(legacy.CONFIG))
                    engine.execute(output,prepared['records'],prepared['selected_certificates'],prepared['identity'],*factories,
                        load(ROOT/load(legacy.CONFIG)['posthoc_prompt']),prepared['imports'])
                    report,metrics=validation.evaluate(output,prepared['records'],prepared['selected_certificates'],prepared['identity'],prepared['imports'])
                    report=save_audit(args.report_dir or HERE/'artifacts/audits',report,metrics)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            report=error_report(exc);report['API_called']=None if api_boundary_entered else False
        except Exception as exc:
            report=error_report(exc,True);report['API_called']=None if api_boundary_entered else False
        # Never print credentials, prompts, raw model responses or exception text.
        display={k:v for k,v in report.items() if k not in ('original_native_readiness','source_hashes','binding')}
        print(json.dumps(display,ensure_ascii=False,indent=2))
        return report.get('exit_code',2)

if __name__=='__main__':raise SystemExit(main())
