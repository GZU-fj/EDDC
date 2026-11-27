"""Read-only package integrity verification; no imports of model code."""
import hashlib
import json
from pathlib import Path


def main():
    here=Path(__file__).resolve().parent
    root=here.parents[2]
    manifest=json.loads((here/'repair_v2_1_1_artifacts/server_package_manifest.json').read_text(encoding='utf-8'))
    errors=[]
    for relative,expected in {**manifest['files'],**manifest['server_prerequisites']}.items():
        path=(root/relative).resolve()
        if root not in path.parents or not path.is_file():
            errors.append({'file':relative,'status':'MISSING_OR_OUTSIDE_REPO'});continue
        h=hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):h.update(chunk)
        if h.hexdigest()!=expected:errors.append({'file':relative,'status':'HASH_MISMATCH'})
    print(json.dumps({'status':'FAIL' if errors else 'PASS','checked_files':len(manifest['files'])+len(manifest['server_prerequisites']),
                      'errors':errors,'API_called':False,'SSH_called':False},ensure_ascii=False,indent=2))
    return 2 if errors else 0


if __name__=='__main__':raise SystemExit(main())
