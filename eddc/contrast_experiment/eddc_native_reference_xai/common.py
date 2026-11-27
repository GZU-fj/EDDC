import json
from pathlib import Path
from eddc_fixed_decision_xai import core, cli_v2_1_2 as legacy

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
VERSION = "v2.2"
RULE = "accepted-explicit-reference-subset-v2.2"
TRACK = "native_reference_subset_exploratory"
SCRIPT = Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_native_reference_xai_v2_2.sh")
PREFIX = Path("runs/contrast_experiment")
OUTPUTS = {m: PREFIX / ("eddc_v1_2_1_native_reference_xai_" + m.replace('-', '_') + "_v2_2")
           for m in ("reference-audit", "dry-run", "backend-preflight", "smoke", "exploratory")}
digest = core.canonical_hash
load = legacy.load
write = core.write_json
rows = core.read_jsonl

def binding(root=ROOT):
    protocol = load(legacy.CONFIG)
    return {"version": VERSION, "track": TRACK, "rule": RULE,
            "original_backend": legacy.backend_binding(root, protocol),
            "implementation_hashes": {p.relative_to(root).as_posix(): core.sha256_file(p)
                for p in sorted([*HERE.glob('*.py'), HERE/'field_roles.json', root/SCRIPT])},
            "protocol": {"random_controls": 3, "unperturbed_controls": 2,
                "historical_native_regenerated": False, "formal_allowed": False}}

def guard(output, root=ROOT, audit=False):
    output = Path(output).resolve()
    if output.parent != (root/PREFIX).resolve() or not output.name.startswith('eddc_v1_2_1_native_reference_xai_') or not output.name.endswith('_v2_2'):
        raise ValueError('INDEPENDENT_V2_2_OUTPUT_REQUIRED')
    return output

def read_objects(path):
    if not Path(path).is_file(): raise ValueError('MISSING_JSONL')
    result = rows(path)
    if not all(isinstance(r, dict) for r in result): raise ValueError('JSONL_OBJECT_REQUIRED')
    return result

def file_hashes(directory):
    return {p.relative_to(directory).as_posix(): core.sha256_file(p)
            for p in sorted(Path(directory).rglob('*')) if p.is_file()}

def assert_fresh(output):
    if Path(output).exists(): raise FileExistsError('OVERWRITE_AND_RESUME_FORBIDDEN')

def error_report(exc, internal=False):
    import re
    code=str(exc)
    code=code if re.fullmatch('[A-Z][A-Z0-9_]+',code) else 'INPUT_OR_GATE_ERROR'
    return {"status": "FAIL", "exit_code": 3 if internal else 2,
            "error_type": type(exc).__name__, "error_code": "INTERNAL_ERROR" if internal else code,
            "formal_allowed": False, "API_called": False}
