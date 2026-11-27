"""Read-only SHA-256 package and existing server prerequisite check; no API."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1048576),b''):h.update(data)
    return h.hexdigest()

def main():
    manifest=json.loads((HERE/'artifacts/server_package_manifest.json').read_text(encoding='utf-8'))
    errors=[];files={**manifest['files'],**manifest['server_prerequisites']}
    for name,expected in files.items():
        p=(ROOT/name).resolve()
        if ROOT not in p.parents or not p.is_file() or sha(p)!=expected:errors.append(name)
    print(json.dumps({'status':'FAIL' if errors else 'PASS','checked_files':len(files),'errors':errors,'API_called':False},indent=2))
    return 2 if errors else 0

if __name__=='__main__':raise SystemExit(main())
