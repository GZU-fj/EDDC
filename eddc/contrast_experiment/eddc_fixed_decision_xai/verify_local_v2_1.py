"""Local acceptance only. Socket/DNS disabled before any application imports."""
import argparse
import contextlib
import io
import json
import sys
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/"eddc"),str(HERE.parent),str(ROOT/"eddc/tests")]
from eddc_fixed_decision_xai.network_denied import deny_network


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-release-dry-run",action="store_true",help="Create new canonical v2.1 dry-run; refuses existing output")
    args=parser.parse_args(argv)
    artifacts=HERE/"repair_v2_1_artifacts"
    started=time.perf_counter()
    with deny_network():
        from eddc_fixed_decision_xai import core, cli_v2_1 as cli, test_repair_v2, test_repair_v2_1
        from eddc_fixed_decision_xai import parameters
        import test_eddc_fixed_decision_xai
        for path in HERE.glob("*.py"):compile(path.read_text(encoding="utf-8"),str(path),"exec")
        suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in
                                (test_repair_v2,test_repair_v2_1,test_eddc_fixed_decision_xai))
        stream=io.StringIO(); result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        (artifacts/"complete_unittest_results.txt").write_text(stream.getvalue(),encoding="utf-8")
        if not result.wasSuccessful():
            print(stream.getvalue());return 2
        print(f"unit_mock_tests={result.testsRun}; failures=0; errors=0",flush=True)
        if args.emit_release_dry_run:
            with patch.object(cli,"real_factories",side_effect=AssertionError("REAL_BACKEND_FORBIDDEN")), patch.object(parameters,"real_factories",side_effect=AssertionError("REAL_BACKEND_FORBIDDEN")), contextlib.redirect_stdout(io.StringIO()):
                assert cli.main(["dry-run","--repo-root",str(ROOT)])==0
        output=ROOT/cli.OUTPUTS["dry-run"]
        dry_run="NOT_REQUESTED"
        identity=None
        if output.exists():
            identity=cli.load(output/"run_identity.json")
            if identity["backend_binding"] != cli.backend_binding(ROOT,cli.load(cli.CONFIG)):
                raise AssertionError("existing release dry-run implementation/config drift; preserve it and issue a new release identity")
            records=core.read_jsonl(output/"records.jsonl");plan=core.read_jsonl(output/"trial_plan.jsonl")
            assert len(records)==100 and len(plan)==1340
            assert len({r["record_id"] for r in records})==100 and len({r["trial_id"] for r in plan})==1340
            assert {r["episode"] for r in records}==set(range(5))
            assert all(t["method"]!=core.METHOD_LIME for t in plan)
            assert core.canonical_hash(plan)==identity["plan_hash"]
            assert core.sha256_file(output/"trial_plan.jsonl")==core.sha256_file(output/"trial_plan.lock.jsonl")
            assert identity["records_hash"]==core.canonical_hash(records)
            certs=core.read_jsonl(output/"input_equivalence_certificates.jsonl")
            assert len(certs)==100 and all(c["restored_hash"]==c["before_hash"] and c["common_evidence_hash"]==c["common_evidence_after_hash"] for c in certs)
            assert cli.load(output/"dry_run_manifest.json")["experiment_complete"] is False
            dry_run="PASS"
        before=json.loads((artifacts/"session_initial_protected.json").read_text(encoding="utf-8-sig"))
        after={path:core.sha256_file(ROOT/path) for path in before}
        core.write_json(artifacts/"session_final_protected.json",after)
        assert before==after,"protected file mutation"
        protected_run_files={p for p in before if p.startswith("runs/")}
        assert all((ROOT/p).exists() for p in protected_run_files)
        protected_other_roots=("eddc/eddc/","eddc/configs/","eddc/contrast_experiment/data_preparation/","eddc/contrast_experiment/ppo_policy_xai/","eddc/paper/my_paper/","paper_assets/")
        assert not [p.relative_to(ROOT).as_posix() for prefix in protected_other_roots for p in (ROOT/prefix).rglob("*") if p.is_file() and p.relative_to(ROOT).as_posix() not in before]
        report={"status":"PASS","compile_import":"PASS","unit_mock_tests":result.testsRun,"failures":0,"errors":0,
                "global_socket_and_dns_denied":True,"real_factory_calls_for_local_release":0,
                "protected_file_count":len(before),"protected_hashes_unchanged":True,"dry_run":dry_run,
                "dry_run_path":cli.OUTPUTS["dry-run"].as_posix(),"implementation_hashes":cli.implementation_hashes(ROOT),
                "effective_parameters":parameters.effective_parameters(ROOT),
                "plan_hash":identity["plan_hash"] if identity else None,
                "run_identity_hash":core.canonical_hash(identity) if identity else None,
                "native_evidence_status":"EVIDENCE_PROTOCOL_BLOCKED","formal_allowed":False,
                "duration_sec":round(time.perf_counter()-started,3),
                "API_called":False,"SSH_called":False,"files_uploaded":False,"remote_process_started":False}
        core.write_json(artifacts/"complete_local_verification.json",report)
        print(json.dumps({k:v for k,v in report.items() if k not in {"implementation_hashes","effective_parameters"}},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
