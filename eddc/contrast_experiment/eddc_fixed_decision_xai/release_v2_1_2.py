"""Version identity for the additive v2.1.2 offline release."""
from . import core

VERSION = "v2.1.2"
RUNNER_VERSION = "eddc-fixed-decision-xai-runner-" + VERSION
PROTOCOL_VERSION = "eddc-fixed-decision-xai-protocol-" + VERSION
RESULT_SCHEMA = "eddc-fixed-decision-xai-result-" + VERSION


def build_plan(records, mode, experiment_track=core.TRACK_PRIMARY):
    rows = core.build_plan(records, mode, experiment_track)
    for row in rows:
        row.update(schema_version="eddc-fixed-decision-xai-trial-" + VERSION,
                   runner_version=RUNNER_VERSION, protocol_version=PROTOCOL_VERSION)
        row["trial_id"] = core.canonical_hash({
            "schema": row["schema_version"], "runner": RUNNER_VERSION,
            **{k: row[k] for k in ("record_id", "method", "kind", "replicate", "transform_id")}})
    return rows
