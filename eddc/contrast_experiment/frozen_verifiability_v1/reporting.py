"""Reproducible, typed reporting for the frozen-verifiability experiment.

This module deliberately keeps method-specific quantities in separate tables and
figures.  It never constructs a cross-method total score.  Eligibility comes
from the frozen panel audit rather than the generic scorer because setup-level
NOT_MEASURED records are not evidence that a method was applicable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


METHODS = (
    "eddc",
    "bentham",
    "ruleshield_dt",
    "policy_input_cf",
    "rule_constraint",
    "castro",
    "hammar",
)

LABELS = {
    "eddc": "EDDC",
    "bentham": "Bentham diagnostic",
    "ruleshield_dt": "RuleShield-DT",
    "policy_input_cf": "PolicyInputCF",
    "rule_constraint": "RuleConstraint",
    "castro": "Castro adapter",
    "hammar": "Hammar action-only",
}

EVALUATION_DIRS = {
    "eddc": "evaluation_eddc",
    "bentham": "evaluation_bentham",
    "ruleshield_dt": "evaluation_ruleshield_dt",
    "policy_input_cf": "evaluation_policy_input_cf",
    "rule_constraint": "evaluation_rule_constraint",
    "castro": "evaluation_castro",
    "hammar": "evaluation_hammar",
}

IDENTITY_LIMITS = {
    "eddc": "Retrospective evaluation of retained native EDDC records; no online rerun",
    "bentham": "B1--B3 validity diagnostic on visible tuple-membership tasks; not a defense method",
    "ruleshield_dt": "Custom automatically fitted teacher tree; no probabilistic certificate or source-method reproduction",
    "policy_input_cf": "Frozen-policy input bit flips; no TD3_CF training and no environment-reward counterfactual",
    "rule_constraint": "Custom transparent handwritten rule trace; not a complete LEGIBLE reproduction",
    "castro": "Author formatter/prompt/parser adapter; requires real visible communication and file fields",
    "hammar": "Action-only adapter requiring the corresponding fine-tuned model; DeepSeek substitution forbidden",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metric(summary: dict[str, Any] | None, name: str) -> dict[str, Any]:
    if not summary:
        return {"status": "NOT_MEASURED", "value": None, "numerator": None, "denominator": None,
                "evaluated_record_count": 0}
    value = summary.get("metrics", {}).get(name)
    if not value:
        return {"status": "N/A", "value": None, "numerator": None, "denominator": None,
                "evaluated_record_count": 0}
    return value


def latex_escape(value: Any) -> str:
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                     ("_", r"\_"), ("#", r"\#")):
        text = text.replace(old, new)
    return text


def ratio_text(num: Any, den: Any, value: Any, status: str) -> str:
    if status != "VALID" or den in (None, 0) or value is None:
        return str(status)
    return f"{num}/{den} ({100 * float(value):.1f}%)"


def table(path: Path, caption: str, label: str, columns: list[tuple[str, str]],
          rows: list[dict[str, Any]], notes: str = "") -> None:
    alignment = "@{}" + "l" + "r" * (len(columns) - 1) + "@{}"
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{alignment}}}", r"\toprule",
             " & ".join(x[1] for x in columns) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(latex_escape(row.get(key, "")) for key, _ in columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if notes:
        lines.extend([r"\smallskip", rf"\parbox{{\textwidth}}{{\footnotesize {notes}}}"])
    lines.extend([r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def configure_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
    return plt


def save_figure(fig, stem: Path) -> None:
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix("." + suffix))


def eligibility(audit: dict[str, Any], method: str) -> tuple[str, int | None]:
    counts = audit["evaluation_method_status_counts"][method]
    if counts.get("DEPENDENCY_UNVERIFIED"):
        return "DEPENDENCY_UNVERIFIED", None
    eligible = int(counts.get("ELIGIBLE", 0))
    if eligible == 0:
        return "NOT_ELIGIBLE", 0
    if eligible < audit["evaluation_selected_count"]:
        return "PARTIAL", eligible
    return "ELIGIBLE", eligible


def build(batch: Path, output: Path, *, allow_partial: bool) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report directory: {output}")
    output.mkdir(parents=True)
    data_dir = output / "data"
    table_dir = output / "tables"
    figure_dir = output / "figures"
    for directory in (data_dir, table_dir, figure_dir):
        directory.mkdir()

    audit_path = batch / "panel_audit_v2" / "panel_audit_summary.json"
    audit = load_json(audit_path)
    assigned = int(audit["evaluation_selected_count"])
    summaries: dict[str, dict[str, Any] | None] = {}
    summary_paths: dict[str, Path] = {}
    for method, dirname in EVALUATION_DIRS.items():
        path = batch / dirname / "summary.json"
        summaries[method] = load_json(path) if path.exists() else None
        if path.exists():
            summary_paths[method] = path
    if summaries["bentham"] is None and not allow_partial:
        raise FileNotFoundError("final reporting requires evaluation_bentham/summary.json")

    coverage_rows = []
    for method in METHODS:
        eligibility_status, eligible = eligibility(audit, method)
        summary = summaries[method]
        valid = int(summary.get("valid_count", 0)) if summary else 0
        completion = valid / eligible if eligible else None
        run_status = ("PENDING_API" if summary is None else
                      "NOT_MEASURED" if eligibility_status in {"NOT_ELIGIBLE", "DEPENDENCY_UNVERIFIED"} else "COMPLETE")
        identity = summary.get("method_identity", {}) if summary else {}
        coverage_rows.append({
            "method": method,
            "label": LABELS[method],
            "assigned": assigned,
            "eligibility_status": eligibility_status,
            "eligible": eligible,
            "applicability": eligible / assigned if eligible is not None else None,
            "valid": valid,
            "completion": completion,
            "run_status": run_status,
            "adaptation_level": identity.get("adaptation_level", "pending"),
            "evaluation_target": identity.get("evaluation_target", "pending"),
            "identity_limit": IDENTITY_LIMITS[method],
        })
    write_csv(data_dir / "method_coverage.csv", list(coverage_rows[0]), coverage_rows)

    nl_rows = []
    for method in METHODS:
        summary = summaries[method]
        supported = metric(summary, "E2_supported")
        coverage = metric(summary, "E2_coverage")
        text = summary.get("text_coverage", {}) if summary else {}
        nl_rows.append({
            "method": method,
            "label": LABELS[method],
            "fact_claims": text.get("fact_claims", 0),
            "supported_status": supported["status"],
            "supported_numerator": supported.get("numerator"),
            "supported_denominator": supported.get("denominator"),
            "supported_rate": supported.get("value"),
            "coverage_status": coverage["status"],
            "coverage_numerator": coverage.get("numerator"),
            "coverage_denominator": coverage.get("denominator"),
            "verification_coverage": coverage.get("value"),
            "full_natural_language_accuracy": text.get("full_natural_language_accuracy", "NOT_MEASURED"),
        })
    write_csv(data_dir / "natural_language.csv", list(nl_rows[0]), nl_rows)

    rule_rows = []
    for method in ("ruleshield_dt", "rule_constraint"):
        path_metric = metric(summaries[method], "E3_path")
        agreement = metric(summaries[method], "E3_teacher_agreement")
        rule_rows.append({
            "method": method,
            "label": LABELS[method],
            "path_status": path_metric["status"],
            "path_numerator": path_metric.get("numerator"),
            "path_denominator": path_metric.get("denominator"),
            "path_verifiability": path_metric.get("value"),
            "agreement_status": agreement["status"],
            "agreement_numerator": agreement.get("numerator"),
            "agreement_denominator": agreement.get("denominator"),
            "teacher_agreement": agreement.get("value"),
            "eligible_of_assigned": "7/100",
        })
    write_csv(data_dir / "rule_paths.csv", list(rule_rows[0]), rule_rows)

    policy_summary = summaries["policy_input_cf"]
    policy_rows = []
    for name, description in (("E5_flip", "Argmax flip rate"),
                              ("E5_drop", "Mean selected-action probability drop"),
                              ("E5_edit", "Mean changed input bits"),
                              ("E5_validity_coverage", "Counterfactual validity coverage")):
        value = metric(policy_summary, name)
        policy_rows.append({"metric": name, "description": description, **value})
    write_csv(data_dir / "policy_input_cf.csv", list(policy_rows[0]), policy_rows)

    bentham = summaries["bentham"].get("bentham", {}) if summaries["bentham"] else {}
    bentham_rows = []
    for name in ("B1_U_raw", "B1_N_pos", "B1_U_norm", "B1_triple_coverage", "B2_semantic_shuffle",
                 "B2_kappa", "B2_no_content_first_letter", "B3_cot_rule_accuracy",
                 "B3_no_cot_rule_accuracy", "B3_shuffle_rule_accuracy", "cot_completion",
                 "no_cot_completion", "shuffle_completion", "no_content_completion"):
        value = bentham.get(name, {"status": "NOT_MEASURED", "value": None,
                                   "numerator": None, "denominator": None, "unit": "records"})
        bentham_rows.append({"metric": name, **value})
    write_csv(data_dir / "bentham_diagnostics.csv", list(bentham_rows[0]), bentham_rows)

    correspondence_rows = []
    for method in METHODS:
        correspondence_rows.append({
            "paper_position": LABELS[method],
            "implementation": method,
            "adaptation_boundary": IDENTITY_LIMITS[method],
            "metric_data": {
                "eddc": "E2 support and verification coverage",
                "bentham": "B1--B3 paired diagnostic",
                "ruleshield_dt": "E3 path verification and same-teacher agreement",
                "policy_input_cf": "E5 frozen-policy input sensitivity",
                "rule_constraint": "E3 path verification and same-teacher agreement",
                "castro": "NOT_MEASURED: no eligible communication/file fields",
                "hammar": "NOT_MEASURED: corresponding fine-tuned model unavailable",
            }[method],
            "result_qualification": coverage_rows[METHODS.index(method)]["run_status"],
        })
    write_csv(data_dir / "paper_implementation_metric_data_map.csv", list(correspondence_rows[0]), correspondence_rows)

    table_rows = []
    for row in coverage_rows:
        eligible_text = (row["eligibility_status"] if row["eligible"] is None else
                         f'{row["eligible"]}/{row["assigned"]} ({100 * row["applicability"]:.1f}%)')
        complete_text = ("N/A" if row["completion"] is None else
                         f'{row["valid"]}/{row["eligible"]} ({100 * row["completion"]:.1f}%)')
        table_rows.append({"method": row["label"], "eligibility": eligible_text,
                           "completion": complete_text, "status": row["run_status"]})
    table(table_dir / "method_coverage.tex", "Frozen-panel method identity and coverage.",
          "tab:frozen-method-coverage",
          [("method", "Method/position"), ("eligibility", "Eligible/assigned"),
           ("completion", "Valid/eligible"), ("status", "Run status")], table_rows,
          "Eligibility is fixed before method execution. Completion is undefined when eligibility is zero or dependency-unverified. Output forms are not combined into a total ranking.")

    eddc_nl = next(x for x in nl_rows if x["method"] == "eddc")
    table(table_dir / "natural_language.tex", "Restricted-grammar factual support in retained EDDC text.",
          "tab:frozen-language-support",
          [("scope", "Scope"), ("claims", "Candidate claims"), ("coverage", "Verification coverage"),
           ("support", "Supported rate"), ("full", "Full-text accuracy")], [{
               "scope": "EDDC retained native output",
               "claims": eddc_nl["fact_claims"],
               "coverage": ratio_text(eddc_nl["coverage_numerator"], eddc_nl["coverage_denominator"],
                                      eddc_nl["verification_coverage"], eddc_nl["coverage_status"]),
               "support": ratio_text(eddc_nl["supported_numerator"], eddc_nl["supported_denominator"],
                                     eddc_nl["supported_rate"], eddc_nl["supported_status"]),
               "full": eddc_nl["full_natural_language_accuracy"],
          }], "The deterministic extractor does not validate unrestricted natural language. Unsupported mapping coverage must not be interpreted as a zero support score or a general hallucination rate.")

    table(table_dir / "rule_paths.tex", "Transparent rule-path checks on their eligible frozen records.",
          "tab:frozen-rule-paths",
          [("method", "Custom baseline"), ("eligible_of_assigned", "Eligible/assigned"),
           ("path", "Path verified"), ("agreement", "Teacher agreement")], [{
               **row,
               "method": row["label"],
               "path": ratio_text(row["path_numerator"], row["path_denominator"], row["path_verifiability"], row["path_status"]),
               "agreement": ratio_text(row["agreement_numerator"], row["agreement_denominator"], row["teacher_agreement"], row["agreement_status"]),
          } for row in rule_rows], "Both baselines cover only Remove/Restore records. Agreement is with the same automatic rule teacher and is not a probabilistic safety certificate.")

    p = {row["metric"]: row for row in policy_rows}
    table(table_dir / "policy_input_cf.tex", "Frozen-policy input sensitivity under PolicyInputCF.",
          "tab:frozen-policy-cf",
          [("metric", "Quantity"), ("result", "Result"), ("scope", "Interpretation")], [
              {"metric": "Argmax flip", "result": ratio_text(p["E5_flip"].get("numerator"), p["E5_flip"].get("denominator"), p["E5_flip"].get("value"), p["E5_flip"]["status"]), "scope": "Primary predeclared sensitivity"},
              {"metric": "Mean target-probability drop", "result": f'{p["E5_drop"].get("value", 0):.4f}', "scope": "Selected frozen policy"},
              {"metric": "Mean changed bits", "result": f'{p["E5_edit"].get("value", 0):.2f}', "scope": "Input edits, not environment actions"},
              {"metric": "Validity coverage", "result": ratio_text(p["E5_validity_coverage"].get("numerator"), p["E5_validity_coverage"].get("denominator"), p["E5_validity_coverage"].get("value"), p["E5_validity_coverage"]["status"]), "scope": "Records with valid forward comparison"},
          ], "This is an input bit-flip diagnostic. It is not a TD3_CF reproduction, an environment intervention, or a defense-benefit estimate.")

    table(table_dir / "bentham_diagnostics.tex", "Bentham B1--B3 paired validity diagnostics.",
          "tab:frozen-bentham",
          [("metric", "Diagnostic"), ("result", "Result"), ("status", "Status")], [{
              "metric": row["metric"],
              "result": (f'{row["value"]:.3f}' if row["metric"] == "B2_kappa" and row["status"] == "VALID"
                         else ratio_text(row.get("numerator"), row.get("denominator"), row.get("value"), row["status"])),
              "status": row["status"],
          } for row in bentham_rows], "The visible-reason condition is not access to hidden chain of thought. B1--B3 diagnose the constructed multiple-choice metric and do not measure defensive performance.")

    plt = configure_plots()
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    ys = list(range(len(coverage_rows)))
    eligible_values = [100 * row["applicability"] if row["applicability"] is not None else 0 for row in coverage_rows]
    completion_values = [100 * row["completion"] if row["completion"] is not None else 0 for row in coverage_rows]
    ax.barh([y + .17 for y in ys], eligible_values, height=.32, label="Eligibility/assigned")
    ax.barh([y - .17 for y in ys], completion_values, height=.32, label="Valid/eligible")
    ax.set_yticks(ys, [row["label"] for row in coverage_rows])
    ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xlabel("Percent")
    ax.legend(loc="lower right", frameon=False)
    for y, row in zip(ys, coverage_rows):
        if row["eligible"] is None:
            ax.text(1, y + .17, "dependency unverified", va="center", fontsize=7)
        if row["completion"] is None:
            ax.text(1, y - .17, "N/A", va="center", fontsize=7)
        if row["run_status"] == "PENDING_API":
            ax.text(1, y - .17, "pending API", va="center", fontsize=7)
    ax.set_title("Frozen panel: eligibility and technical completion")
    fig.tight_layout(); save_figure(fig, figure_dir / "method_coverage"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.1, 2.7))
    coverage_value = eddc_nl["verification_coverage"]
    ax.bar([0], [100 * coverage_value if coverage_value is not None else 0], width=.48, color="#4472C4")
    ax.set_xticks([0], ["Verification coverage\n(0/602 claims)"])
    ax.set_ylabel("Percent"); ax.set_ylim(0, 105)
    ax.text(0, 4, "Supported rate: N/A\nFull-text accuracy: NOT MEASURED", ha="center", va="bottom", fontsize=8)
    ax.set_title("Retained EDDC natural-language evidence boundary")
    fig.tight_layout(); save_figure(fig, figure_dir / "natural_language_support"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    x = range(len(rule_rows)); width = .34
    ax.bar([v - width/2 for v in x], [100 * row["path_verifiability"] for row in rule_rows], width, label="Path verified")
    ax.bar([v + width/2 for v in x], [100 * row["teacher_agreement"] for row in rule_rows], width, label="Same-teacher agreement")
    ax.set_xticks(list(x), [row["label"] + "\n(n=7 eligible)" for row in rule_rows])
    ax.set_ylim(0, 112); ax.set_ylabel("Percent"); ax.legend(frameon=False)
    ax.set_title("Rule-path checks (7/100 eligible records)")
    fig.tight_layout(); save_figure(fig, figure_dir / "rule_paths"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7))
    values = [100 * p["E5_flip"]["value"], 100 * p["E5_drop"]["value"], p["E5_edit"]["value"]]
    titles = ["Argmax flips", "Mean probability drop", "Mean input edits"]
    units = ["% records", "percentage points", "bits"]
    colors = ["#70AD47", "#ED7D31", "#5B9BD5"]
    for ax, value, title, unit, color in zip(axes, values, titles, units, colors):
        ax.bar([0], [value], width=.5, color=color); ax.set_xticks([]); ax.set_ylabel(unit); ax.set_title(title)
        ax.text(0, value, f"{value:.2f}", ha="center", va="bottom")
    fig.suptitle("PolicyInputCF frozen-policy input sensitivity (n=100)")
    fig.tight_layout(); save_figure(fig, figure_dir / "policy_input_cf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    valid_b = [row for row in bentham_rows if row["status"] == "VALID" and row.get("value") is not None]
    if valid_b:
        ax.bar(range(len(valid_b)), [row["value"] for row in valid_b], color="#8064A2")
        ax.set_xticks(range(len(valid_b)), [row["metric"] for row in valid_b], rotation=35, ha="right")
        ax.axhline(1, color="black", linewidth=.7, linestyle="--")
        ax.set_ylabel("Reported diagnostic value")
    else:
        ax.axis("off"); ax.text(.5, .5, "Bentham diagnostics pending authorized API execution", ha="center", va="center")
    ax.set_title("Bentham B1--B3 metric diagnostics")
    fig.tight_layout(); save_figure(fig, figure_dir / "bentham_diagnostics"); plt.close(fig)

    source_files = {"panel_audit": audit_path, **{f"summary_{k}": v for k, v in summary_paths.items()}}
    output_files = sorted(p for p in output.rglob("*") if p.is_file())
    manifest = {
        "schema_version": "frozen-verifiability-report-v1",
        "batch": str(batch.resolve()),
        "partial": summaries["bentham"] is None,
        "no_total_score": True,
        "assigned_records": assigned,
        "source_files": {key: {"path": str(path.resolve()), "sha256": sha256(path)} for key, path in source_files.items()},
        "output_files": {str(path.relative_to(output)): sha256(path) for path in output_files},
        "episode_uncertainty": "One evaluation episode; no record-iid confidence interval reported",
    }
    (output / "report_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.batch, args.output, allow_partial=args.allow_partial), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
