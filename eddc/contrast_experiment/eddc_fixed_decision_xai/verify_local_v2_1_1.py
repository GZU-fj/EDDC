"""Hermetic acceptance. Run with python -B; no credentials or real factories."""
import argparse
import contextlib
import io
import json
import sys
import time
import unittest
import zipfile
import hashlib
import types
from uuid import uuid4
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/'eddc'), str(HERE.parent), str(ROOT/'eddc/tests')]
from eddc_fixed_decision_xai.network_denied import deny_network


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emit-release-dry-run',action='store_true')
    args=parser.parse_args(argv)
    artifacts=HERE/'repair_v2_1_1_artifacts'
    started=time.perf_counter()
    with deny_network():
        from eddc_fixed_decision_xai import core, cli_v2_1_1 as cli, semantic_views as sv
        from eddc_fixed_decision_xai import test_repair_v2,test_repair_v2_1,test_repair_v2_1_1,parameters
        from eddc_fixed_decision_xai.offline_audit_v2_1 import representation_audit,historical_regression
        from eddc_fixed_decision_xai.native_evidence import readiness
        from eddc_fixed_decision_xai.audit_run_v2_1_1 import audit_run
        import test_eddc_fixed_decision_xai
        for p in HERE.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
        suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in
             (test_repair_v2,test_repair_v2_1,test_repair_v2_1_1,test_eddc_fixed_decision_xai))
        stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        (artifacts/'complete_unittest_results.txt').write_text(stream.getvalue(),encoding='utf-8')
        if not result.wasSuccessful():
            print(stream.getvalue());return 2
        print('mock_tests_passed='+str(result.testsRun),flush=True)
        frozen=test_repair_v2_1_1.Repair211Tests
        # Compare new behavior to the actual uncommitted v2.1 snapshot, not to
        # older v2 derived diagnostics. Historical F/y/evidence are checked too.
        with zipfile.ZipFile(artifacts/'pre_edit_sources.zip') as archive:
            prefix=HERE.relative_to(ROOT).as_posix()+'/'
            for name in ('native_evidence.py','semantics.py'):
                assert hashlib.sha256(archive.read(prefix+name)).hexdigest()==core.sha256_file(HERE/name)
            before_core=types.ModuleType('eddc_fixed_decision_xai._pre_repair_core')
            before_core.__package__='eddc_fixed_decision_xai'
            exec(compile(archive.read(prefix+'core.py').decode('utf-8'),'pre_edit_sources.zip/core.py','exec'),before_core.__dict__)
        before_smoke={r['record_id']:r for r in before_core.build_records(frozen.gate,ROOT/cli.legacy.DEFAULT_SOURCE_DIR,'smoke')}
        panel_reports={}
        for name,records,old_path in (
            ('main',frozen.main_records,ROOT/cli.PREFIX/'eddc_v1_2_1_fixed_decision_xai_dry_run_v2_1/records.jsonl'),
            ('smoke',frozen.smoke,ROOT/cli.PREFIX/'eddc_v1_2_1_fixed_decision_xai_smoke_v2/records.jsonl')):
            old={r['record_id']:r for r in core.read_jsonl(old_path)}
            certificates=[]
            for r in records:
                before=old[r['record_id']]
                baseline=before_smoke[r['record_id']] if name=='smoke' else before
                fields=('record_id','episode','step','agent','frozen_f_input','historical_y','evidence_universe','historical_native_raw','historical_native_adapted')
                hashes={k:{'before':core.canonical_hash(baseline[k]),'after':core.canonical_hash(r[k])} for k in fields}
                assert all(v['before']==v['after'] for v in hashes.values())
                for key in fields:
                    if key!='historical_native_adapted':assert core.canonical_hash(before[key])==core.canonical_hash(r[key])
                for key in ('status','reason','evidence_unit_ids','proposition_ids'):
                    assert before['historical_native_adapted'].get(key)==r['historical_native_adapted'].get(key)
                assert core.posthoc_input(before)==core.posthoc_input(r)
                certificates.append({'record_id':r['record_id'],'field_hashes':hashes,'posthoc_input_unchanged':True,
                                     'baseline':'PRE_EDIT_WORKING_COPY' if name=='smoke' else 'V2_1_DRY_RUN',
                                     'older_adapter_diagnostics_hash':core.canonical_hash(before['historical_native_adapted']),
                                     'historical_native_acceptance_unchanged':True,
                                     'semantic_view_hash':r['historical_decision_view']['view_hash']})
            core.write_jsonl(artifacts/(name+'_invariant_certificates.jsonl'),certificates)
            core.write_jsonl(artifacts/(name+'_decision_semantic_views.jsonl'),[r['historical_decision_view'] for r in records])
            graph_certs,graph_report=representation_audit(records)
            core.write_jsonl(artifacts/(name+'_input_equivalence_certificates.jsonl'),graph_certs)
            panel_reports[name]={'decision_readiness':sv.readiness(records),'input_representation':graph_report,'raw_invariants_unchanged':True,
                                'unmappable_record_ids':[r['record_id'] for r in records if r['historical_decision_view']['status']!='MAPPED']}
        core.write_json(artifacts/'panel_audit.json',panel_reports)
        native=readiness(frozen.main_records)
        assert native['counts']['mapped']==0 and native['status']=='EVIDENCE_PROTOCOL_BLOCKED'
        core.write_json(artifacts/'native_evidence_readiness.json',native)
        samples,history=historical_regression(ROOT)
        core.write_json(artifacts/'historical_v2_reconstruction.json',history)
        core.write_jsonl(artifacts/'historical_posthoc_regression.jsonl',samples)
        historical_audit=audit_run(ROOT/cli.PREFIX/'eddc_v1_2_1_fixed_decision_xai_smoke_v2',artifacts/'audits')
        remote_audit=audit_run(ROOT/cli.PREFIX/'eddc_v1_2_1_fixed_decision_xai_smoke_v2_1',artifacts/'audits')
        assert remote_audit['status']=='REMOTE_EVIDENCE_REQUIRED'
        params=parameters.effective_parameters(ROOT)
        assert params==cli.load(ROOT/cli.PREFIX/'eddc_v1_2_1_fixed_decision_xai_dry_run_v2_1/effective_parameters.json')
        core.write_json(artifacts/'effective_parameters.json',params)
        mock_output=artifacts/'mock_runs'/('MOCK_ONLY_'+uuid4().hex[:8])
        mock_identity,mock_plan,mock_records,_,mock_calls=test_repair_v2_1_1.Repair211Tests().fixture(mock_output)
        mock_report=cli.validate(mock_output,mock_identity,mock_plan,mock_records)
        assert mock_report['structural_recomputation_pass'] and not mock_report['experiment_success']
        core.write_json(artifacts/'mock_execution_receipt.json',{'mock_only':True,'records':len(mock_records),'trials':len(mock_plan),
                        'fake_sdk_requests':len(mock_calls),'report':mock_report,'output_dir':str(mock_output),'real_API_called':False})
        dry_status='NOT_REQUESTED';identity=None
        if args.emit_release_dry_run:
            with patch.object(cli,'real_factories',side_effect=AssertionError('REAL_FACTORY_FORBIDDEN')),patch.object(parameters,'real_factories',side_effect=AssertionError('REAL_FACTORY_FORBIDDEN')),contextlib.redirect_stdout(io.StringIO()) as captured:
                code=cli.main(['dry-run','--repo-root',str(ROOT)])
            # A truthful data gate is an expected outcome, not a failed assertion
            # to remove or an excuse to skip the rest of local verification.
            assert code==2,captured.getvalue()
            output=ROOT/cli.OUTPUTS['dry-run'];dry=cli.load(output/'dry_run_manifest.json')
            assert dry['status']=='DECISION_PROTOCOL_BLOCKED' and dry['network_backend_instantiated'] is False
            assert dry['plan_summary']['records']==100 and dry['plan_summary']['trial_slots']==1340
            identity=cli.load(output/'run_identity.json')
            assert identity['backend_binding']==cli.backend_binding(ROOT,cli.load(cli.CONFIG))
            dry_status='EXPECTED_DECISION_PROTOCOL_BLOCKED'
        before=cli.load(artifacts/'protected_before.json')
        after={p:core.sha256_file(ROOT/p) for p in before}
        core.write_json(artifacts/'protected_after.json',after)
        assert before==after,'protected file changed'
        report={'status':'PASS','compile_import':'PASS','unit_mock_tests':result.testsRun,'failures':0,'errors':0,
            'global_socket_and_dns_denied':True,'real_factory_calls':0,'protected_file_count':len(before),'protected_hashes_unchanged':True,
            'effective_parameters_unchanged':True,'dry_run':dry_status,'plan_hash':identity['plan_hash'] if identity else None,
            'run_identity_hash':core.canonical_hash(identity) if identity else None,'implementation_hashes':cli.implementation_hashes(ROOT),
            'decision_readiness':{k:v['decision_readiness'] for k,v in panel_reports.items()},
            'native_evidence_status':native['status'],'formal_allowed':False,'smoke_allowed':False,
            'new_server_smoke_evidence':remote_audit['status'],'historical_audit_report':historical_audit['report_directory'],
            'duration_sec':round(time.perf_counter()-started,3),'API_called':False,'SSH_called':False,'files_uploaded':False,'remote_process_started':False}
        core.write_json(artifacts/'complete_local_verification.json',report)
        print(json.dumps({k:v for k,v in report.items() if k!='implementation_hashes'},ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
