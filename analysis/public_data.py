"""Integrity and identity checks for the public saved-data package. Standard library only."""
import hashlib
import json
from pathlib import Path

FORMAT = 'eddc-paper-public-inputs-v1'


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def lines(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows, key):
    result = {}
    for row in rows:
        require(row[key] not in result, 'Duplicate public ID: ' + str(row[key]))
        result[row[key]] = row
    return result


def verify_package(root, release):
    root, release = Path(root).resolve(), Path(release).resolve()
    manifest = read(root/'manifest.json')
    require(manifest['format'] == FORMAT, 'Unknown public data format')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    require(actual == set(manifest['files']) | {'manifest.json'}, 'Missing or unlisted public input file')
    for rel, info in manifest['files'].items():
        path = root/rel
        require(root in path.resolve().parents and not path.is_symlink(), 'Unsafe public input path')
        require(path.stat().st_size == info['size'] and file_hash(path) == info['sha256'], 'Public input hash mismatch: ' + rel)
    for rel, expected in manifest['helper_files'].items():
        path = release/rel
        require(release in path.resolve().parents, 'Unsafe helper path')
        require(file_hash(path) == expected, 'Analysis helper hash mismatch: ' + rel)
    return manifest


def load_panel(panel, historical):
    from eddc.contrast_experiment.frozen_verifiability_v1.contracts import validate_input
    rows = lines(panel/'inputs.jsonl')
    by_id = index(rows, 'sample_id')
    contexts = index(lines(panel/'contexts.jsonl'), 'sample_id')
    sources = index(lines(panel/'audit/sources.jsonl'), 'sample_id')
    require(set(by_id) == set(contexts) == set(sources), 'Public panel ID mismatch')
    for row in rows:
        validate_input(row)
        sid = row['sample_id']; c, s = contexts[sid], sources[sid]
        require(c['input_hash'] == s['input_hash'] == row['input_hash'], 'Public panel input binding mismatch')
        require(c['context_hash'] == digest({k:v for k,v in c.items() if k != 'context_hash'}), 'Public context hash mismatch')
        require(s['context_hash'] == c['context_hash'], 'Public source/context mismatch')
        require(s['source_sha256'] == historical['source_input_sha256'], 'Historical input source mismatch')
        require(sid == digest([s['source_sha256'], s['capture_record_id']]), 'Historical sample identity mismatch')
    return rows, contexts, sources


def load_run(run, all_rows, sources, historical):
    by_id = index(all_rows, 'sample_id')
    manifest = read(run/'run_manifest.json')
    require(digest(manifest) == historical['run_manifests'][manifest['method']], 'Historical run manifest mismatch')
    ids = manifest['sample_ids']
    require(len(ids) == len(set(ids)) and set(ids) <= set(by_id), 'Assigned public IDs mismatch')
    selected = [by_id[s] for s in ids]
    require(manifest['panel_manifest_hash'] == historical['panel_manifest_digest'], 'Historical panel identity mismatch')
    require(manifest['input_set_hash'] == digest(sorted((r['sample_id'],r['input_hash']) for r in selected)), 'Selected input set mismatch')
    results = index(lines(run/'raw/results.jsonl'), 'sample_id')
    require(set(results) == set(ids), 'Public result IDs mismatch')
    for sid, result in results.items():
        require(result['public_record_hash'] == digest({k:v for k,v in result.items() if k != 'public_record_hash'}), 'Public result hash mismatch')
        require(result['input_hash'] == by_id[sid]['input_hash'] and result['method_id'] == manifest['method']
                and result['method_identity'] == manifest['identity'], 'Public result identity mismatch')
        require(result['source']['capture_record_id'] == sources[sid]['capture_record_id'], 'Public result capture mismatch')
    return selected, manifest, results


def bind_source(source, sources, selected_ids):
    raw = index(lines(source), 'capture_record_id')
    require(set(raw) == {sources[s]['capture_record_id'] for s in selected_ids}, 'Public Full-F selection mismatch')
    for sid in selected_ids:
        s = sources[sid]; record = raw[s['capture_record_id']]
        require(record['historical_input_hash'] == s['capture_input_hash'], 'Historical capture hash mismatch')
        require(record['input_hash'] == digest(record['frozen_f_input']), 'Sanitized Full-F input hash mismatch')
        require(record['episode'] == s['source_episode'], 'Full-F episode mismatch')
    return raw
