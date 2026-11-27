"""Offline release verification only; deliberately has no real execution modes."""
import contextlib
import io
import json
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "eddc"), str(HERE.parent), str(ROOT / "eddc/tests")]


def main():
    from eddc_fixed_decision_xai import core, cli_v2
    from eddc_fixed_decision_xai import test_repair_v2
    import test_eddc_fixed_decision_xai
    artifacts = HERE / "repair_v2_artifacts"
    for file in HERE.glob("*.py"):
        compile(file.read_text(encoding="utf-8"), str(file), "exec")
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(module)
                               for module in (test_repair_v2, test_eddc_fixed_decision_xai)])
    with patch.object(socket.socket, "connect", side_effect=AssertionError("NETWORK_FORBIDDEN")), patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS_FORBIDDEN")):
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        (artifacts / "unittest_results.txt").write_text(stream.getvalue(), encoding="utf-8")
        if not result.wasSuccessful():
            print(stream.getvalue()); return 2
        output = cli_v2.PREFIX / "eddc_v1_2_1_fixed_decision_xai_dry_run_release_v2"
        with patch.object(cli_v2.legacy, "_real_factories", side_effect=AssertionError("REAL_BACKEND_FORBIDDEN")), contextlib.redirect_stdout(io.StringIO()):
            cli_v2.main(["dry-run", "--repo-root", str(ROOT), "--output-dir", str(output)])
    release = ROOT / output
    objects, lines = 0, 0
    for file in release.iterdir():
        if file.suffix == ".json":
            assert isinstance(json.loads(file.read_text(encoding="utf-8")), dict); objects += 1
        if file.suffix == ".jsonl":
            for row in core.read_jsonl(file):
                assert isinstance(row, dict); lines += 1
    records, plan = core.read_jsonl(release / "records.jsonl"), core.read_jsonl(release / "trial_plan.jsonl")
    assert len(records) == 100 and len({r["record_id"] for r in records}) == 100
    assert len(plan) == 1340 and len({t["trial_id"] for t in plan}) == 1340
    assert {r["episode"] for r in records} == set(range(5))
    assert not any(t["method"] == core.METHOD_LIME for t in plan)
    assert all(core.normalize if False else t["historical_y"] for t in plan)
    assert core.sha256_file(release / "trial_plan.jsonl") == core.sha256_file(release / "trial_plan.lock.jsonl")
    identity = json.loads((release / "run_identity.json").read_text(encoding="utf-8"))
    assert identity["plan_hash"] == core.canonical_hash(plan)
    old = json.loads((ROOT / "runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_main_v1/run_identity.json").read_text(encoding="utf-8"))
    assert identity["plan_hash"] != old["plan_hash"]
    before = json.loads((artifacts / "protected_before.json").read_text(encoding="utf-8"))
    after = {name: core.sha256_file(ROOT / name) for name in before}
    core.write_json(artifacts / "protected_after.json", after)
    assert before == after
    audit = json.loads((release / "native_evidence_readiness.json").read_text(encoding="utf-8"))
    core.write_json(artifacts / "native_evidence_readiness.json", audit)
    report = {"status": "PASS", "compile_import": "PASS", "unit_mock_tests": result.testsRun,
              "test_failures": len(result.failures), "test_errors": len(result.errors),
              "network_denied": True, "dry_run": "PASS", "json_objects_checked": objects,
              "jsonl_objects_checked": lines, "record_count": len(records), "trial_count": len(plan),
              "protected_files": len(before), "protected_hashes_unchanged": True,
              "old_plan_hash": old["plan_hash"], "new_plan_hash": identity["plan_hash"],
              "implementation_hashes": cli_v2.implementation_hashes(ROOT), "release_output": output.as_posix(),
              "native_evidence_status": audit["status"], "native_evidence_counts": audit["counts"],
              "API_called": False, "SSH_called": False, "files_uploaded": False, "remote_process_started": False}
    core.write_json(artifacts / "local_verification.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "implementation_hashes"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
