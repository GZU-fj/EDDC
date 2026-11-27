"""Full hermetic verification. Never imports or invokes a real SDK client."""
import argparse
import contextlib
import io
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'eddc'),str(HERE.parent),str(ROOT/'eddc/tests')]
from eddc_fixed_decision_xai.network_denied import deny_network


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emit-release-dry-run',action='store_true')
    args=parser.parse_args(argv)
    artifacts=HERE/'repair_v2_1_2_artifacts'
    started=time.perf_counter()
    with deny_network():
        from eddc_fixed_decision_xai import core,cli_v2_1_2 as cli,parameters,provenance_v2_1_2 as sv
        from eddc_fixed_decision_xai import test_repair_v2,test_repair_v2_1,test_repair_v2_1_1,test_repair_v2_1_2
        from eddc_fixed_decision_xai.provenance_audit_v2_1_2 import audit_provenance
        from eddc_fixed_decision_xai.offline_audit_v2_1 import representation_audit,historical_regression
        import test_eddc_fixed_decision_xai
        for p in HERE.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
        modules=(test_repair_v2,test_repair_v2_1,test_repair_v2_1_1,test_eddc_fixed_decision_xai,test_repair_v2_1_2)
        suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
        stream=io.StringIO()
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        (artifacts/'complete_unittest_results.txt').write_text(stream.getvalue(),encoding='utf-8')
        if not result.wasSuccessful():
            print(stream.getvalue()[-18000:]);return 2
        print('mock_tests_passed='+str(result.testsRun),flush=True)
        frozen=test_repair_v2_1_2.Repair212Tests
        old=test_repair_v2_1_1.Repair211Tests
        panel_reports={}
        for name,rows,baseline in [('main',frozen.main_records,old.main_records),('smoke',frozen.smoke,old.smoke)]:
            index={r['record_id']:r for r in baseline};certs=[]
            for r in rows:
                fields=('record_id','episode','step','agent','frozen_f_input','historical_y','evidence_universe','historical_native_raw','historical_native_adapted')
                hashes={k:{'before':core.canonical_hash(index[r['record_id']][k]),'after':core.canonical_hash(r[k])} for k in fields}
                assert all(v['before']==v['after'] for v in hashes.values())
                assert core.posthoc_input(r)==core.posthoc_input(index[r['record_id']])
                certs.append({'record_id':r['record_id'],'field_hashes':hashes,'posthoc_input_unchanged':True,'semantic_view_hash':r['historical_decision_view']['view_hash']})
            core.write_jsonl(artifacts/(name+'_invariant_certificates.jsonl'),certs)
            core.write_jsonl(artifacts/(name+'_decision_semantic_views.jsonl'),[r['historical_decision_view'] for r in rows])
            graphs,stats=representation_audit(rows)
            core.write_jsonl(artifacts/(name+'_input_equivalence_certificates.jsonl'),graphs)
            panel_reports[name]={'decision_readiness':sv.readiness(rows),'input_representation':stats,'raw_invariants_unchanged':True,
                'recovered_actions':sum(r['historical_decision_view']['certificate']['action_recovered'] for r in rows)}
        core.write_json(artifacts/'panel_audit.json',panel_reports)
        core.write_json(artifacts/'native_source_audit.json',frozen.native_audit)
        samples,history=historical_regression(ROOT)
        core.write_json(artifacts/'historical_v2_reconstruction.json',history)
        core.write_jsonl(artifacts/'historical_posthoc_regression.jsonl',samples)
        params=parameters.effective_parameters(ROOT)
        assert params==cli.load(HERE/'repair_v2_1_1_artifacts/effective_parameters.json')
        core.write_json(artifacts/'effective_parameters.json',params)
        output=artifacts/'mock_runs'/('MOCK_ONLY_'+uuid4().hex[:8])
        identity,plan,records,manifest,calls=frozen().fixture(output)
        mock=cli.validate(output,identity,plan,records)
        assert mock['experiment_success'] and mock['decision_measurable'] and not mock['formal_allowed'],mock
        core.write_json(artifacts/'mock_execution_receipt.json',{'mock_only':True,'records':len(records),'trials':len(plan),
            'fake_sdk_requests':len(calls),'real_API_called':False,'output_dir':str(output),'report':mock})
        audit=audit_provenance(ROOT,artifacts/'audits')
        assert audit['exit_code']==0,audit
        dry=None
        if args.emit_release_dry_run and not (ROOT/cli.OUTPUTS['dry-run']).exists():
            with patch.object(cli,'real_factories',side_effect=AssertionError('REAL_FACTORY_FORBIDDEN')),patch.object(parameters,'real_factories',side_effect=AssertionError('REAL_FACTORY_FORBIDDEN')),contextlib.redirect_stdout(io.StringIO()) as captured:
                code=cli.main(['dry-run','--repo-root',str(ROOT)])
            assert code==0,captured.getvalue()
            dry=cli.load(ROOT/cli.OUTPUTS['dry-run']/'dry_run_manifest.json')
            assert dry['status']=='PASS' and dry['decision_readiness']['counts']=={'MAPPED':100}
            assert dry['plan_summary']['records']==100 and dry['plan_summary']['trial_slots']==1340
            assert not dry['network_backend_instantiated'] and not dry['API_called']
        elif (ROOT/cli.OUTPUTS['dry-run']).exists():
            # Read-only revalidation of this release; never overwrite or resume.
            dry=cli.load(ROOT/cli.OUTPUTS['dry-run']/'dry_run_manifest.json')
            current_identity=cli.load(ROOT/cli.OUTPUTS['dry-run']/'run_identity.json')
            assert current_identity['backend_binding']==cli.backend_binding(ROOT,cli.load(cli.CONFIG))
            assert current_identity['records_hash']==core.canonical_hash(frozen.main_records)
            assert current_identity['plan_hash']==core.canonical_hash(cli.build_plan(frozen.main_records,'formal',core.TRACK_PRIMARY))
            assert dry['status']=='PASS' and not dry['API_called']
        before=cli.load(artifacts/'protected_before.json')
        after={p:core.sha256_file(ROOT/p) for p in before}
        core.write_json(artifacts/'protected_after.json',after)
        assert before==after,'protected file changed'
        report={'status':'PASS','compile_import':'PASS','unit_mock_tests':result.testsRun,'failures':0,'errors':0,
            'global_socket_and_dns_denied':True,'protected_file_count':len(before),'protected_hashes_unchanged':True,
            'effective_parameters_unchanged':True,'decision_readiness':{p:v['decision_readiness'] for p,v in panel_reports.items()},
            'native_readiness':frozen.native_audit['native_readiness'],'formal_allowed':False,
            'smoke_data_ready':True,'real_smoke_success':'NOT_MEASURED','dry_run':dry,'provenance_audit':audit['report_directory'],
            'duration_sec':round(time.perf_counter()-started,3),'API_called':False,'SSH_called':False,'files_uploaded':False,'remote_process_started':False}
        core.write_json(artifacts/'complete_local_verification.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in {'native_readiness','dry_run'}},ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
