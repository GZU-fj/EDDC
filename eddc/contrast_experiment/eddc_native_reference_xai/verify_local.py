"""Run existing 87 regressions and new tests without writing legacy artifacts."""
import contextlib
import io
import json
import sys
import time
import unittest
from pathlib import Path
from uuid import uuid4

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'eddc'),str(HERE.parent),str(ROOT/'eddc/tests')]
from eddc_fixed_decision_xai.network_denied import deny_network

def main():
    started=time.monotonic();art=HERE/'artifacts';art.mkdir(exist_ok=True)
    with deny_network():
        from eddc_native_reference_xai import cli,engine,references,validation,test_v2_2
        from eddc_native_reference_xai.common import core,load,write,binding,digest
        from eddc_fixed_decision_xai import test_repair_v2,test_repair_v2_1,test_repair_v2_1_1,test_repair_v2_1_2
        import test_eddc_fixed_decision_xai
        for p in HERE.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
        modules=[test_repair_v2,test_repair_v2_1,test_repair_v2_1_1,test_eddc_fixed_decision_xai,test_repair_v2_1_2,test_v2_2]
        stream=io.StringIO()
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules))
        log=art/('tests_'+uuid4().hex[:8]+'.txt');log.write_text(stream.getvalue(),encoding='utf-8')
        if not result.wasSuccessful():print(stream.getvalue()[-20000:]);return 2
        fixture=test_v2_2.ReferenceTests();cl=test_v2_2.ReferenceTests
        for panel,certs in cl.certificates.items():core.write_jsonl(art/('audit_'+panel+'.jsonl'),certs)
        write(art/'reference_audit.json',cl.audit)
        mocks=[]
        for mode,records in [('smoke',cl.smoke),('exploratory',cl.selected)]:
            output=art/('mock_'+mode+'_'+uuid4().hex[:8])
            report,manifest,calls,identity,selected,certs=fixture.run_mock(output,records=records)
            if report['status']!='PASS':raise AssertionError(report)
            write(output/'validation.json',report)
            mocks.append({'mode':mode,'directory':output.relative_to(ROOT).as_posix(),'records':len(records),
                'trials':len(engine.plan_for(records)),'fake_sdk_requests':len(calls),'status':report['status'],'mock_only':True})
        core.write_jsonl(art/'fixed_smoke_records.jsonl',[{k:r[k] for k in ('record_id','episode','step','agent')} for r in cl.smoke])
        core.write_jsonl(art/'eligible_main_records.jsonl',[{k:r[k] for k in ('record_id','episode','step','agent')} for r in cl.selected])
        before=load(art/'protected_before.json')
        after={p:core.sha256_file(ROOT/p) for p in before}
        write(art/'protected_after.json',after)
        if before!=after:raise AssertionError('PROTECTED_FILE_CHANGED')
        report={'status':'PASS','unit_mock_tests':result.testsRun,'legacy_tests':87,'new_tests':result.testsRun-87,
            'failures':0,'errors':0,'log':log.relative_to(ROOT).as_posix(),'compile_import':'PASS',
            'global_socket_dns_denied':True,'protected_file_count':len(before),'protected_hashes_unchanged':True,
            'reference_audit':cl.audit['panel_statistics'],'mock_runs':mocks,'formal_allowed':False,
            'duration_sec':time.monotonic()-started,'API_called':False,'SSH_called':False,'files_uploaded':False,'remote_process_started':False}
        write(art/'verification.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
