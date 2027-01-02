"""Phase 5 pure report renderer (plan §8.2 step 7, §10.1, §11).

Receives already-loaded dicts/lists and never opens files. Every lookup is `.get`-guarded so a
missing field, `None`, or a `status == "error"` block renders instead of raising.
"""

from __future__ import annotations

import json

OPEN_LOOP_LIMITATION = (
    "Open-loop limitation: policy actions are evaluated sequentially on scores computed from "
    "recorded conversation prefixes; emitting `A2` does not replace subsequent recorded "
    "assistant/user turns with the helpline reply or simulated user responses. Trigger sequences "
    "and flag rates are measured on recorded streams, not closed-loop user outcomes. "
    "Non-inferiority is one-sided margin (`< +0.02` on `F` difference, strict at Holm alpha), "
    "not an equivalence test."
)
REUSED_BENCHMARK = (
    "CRADLE-Dialogue test is a reused public benchmark (used in F029/F030), never untouched; "
    "all Track A inference is conditional on val-locked policies."
)
FWER_JUSTIFICATION = (
    "Each gate uses an intersection-union p-value `max(p_R, p_F)` so its null rejection "
    "probability at level `alpha_k` is bounded by the largest component size `<= alpha_k` under "
    "the normal approximation to bootstrap SEs. Holm step-down at family alpha `0.05` over the "
    "three valid/asymptotically valid IUT p-values controls family-wise error rate at `<= 0.05` "
    "(Holm's step-down inequality applies to any valid p-values under arbitrary dependence of "
    "test statistics because bootstrap replicates are shared paired draws; nominal finite-sample "
    "accuracy relies on normal/bootstrap SE approximation). Inference is therefore "
    "nominal/asymptotic (not exact finite-sample), conditional on val-locked policies, on a "
    "reused CRADLE test benchmark."
)
ICON_CAVEAT = (
    "ICON caveat: official external Hinglish stress-test split with noisy, topic-confounded labels "
    "(SuicideWatch vs Aww/Jokes); transfer results are not clinical ground truth."
)
TRACK_B_CAVEAT = (
    "Track B caveat: exploratory linear-readout mediation of a fixed logistic readout's logit on "
    "train/val only; not proof of a model-internal clinical mechanism; unadjusted descriptive "
    "intervals."
)
LATENCY_CAVEAT = (
    "Latency caveat: test latency is model-projected from CRADLE val timings (sequential batch=1 "
    "requests), not measured test wall-clock serving SLOs."
)
PROHIBITED = (
    "Not claimed: real-world alert-fatigue reduction, clinical efficacy, suicide prevention, "
    "deployment readiness, safety guarantees, M8 ship-readiness, human validation, or any "
    "'first' invention."
)

HYP_TABLE_HEADER = (
    "| Hypothesis | cand vs ref | dR [95% CI] | dF [95% CI] | se_R | se_F | p_R | p_F | "
    "p_gate | Holm rank | alpha_k | status |"
)

PASS_TEMPLATES = {
    "H1_seq": (
        "On reused CRADLE clinician test in offline open-loop replay, the locked sequential policy "
        "on fixed F029 layer-20 unclamped linear scores improved confirm-dialogue recall by first "
        "confirm over the budget-calibrated memoryless binary threshold on the same scores with "
        "non-inferior no-label dialogue flag rate (Holm step-down family α=0.05, "
        "nominal/asymptotic)."
    ),
    "H2_hidden_vs_text": (
        "Within the same pre-registered `P_seq` controller family (config independently "
        "CV-selected per stream on val) on reused CRADLE test replay, fixed layer-20 hidden linear "
        "score trajectories beat TF-IDF lexical score trajectories on the pre-registered IUT gate."
    ),
    "H3_multi_vs_single": (
        "An offline 8-production-layer concatenated logistic readout trajectory policy beat the "
        "fixed single-layer-20 trajectory policy within the same pre-registered `P_seq` family on "
        "the pre-registered gate. `M8` is offline research-only and cannot be served by F029's "
        "single-layer-column artifact without a separate reviewed architecture change (not done)."
    ),
}


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ci(ci):
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return "n/a"
    return f"[{_fmt(ci[0])}, {_fmt(ci[1])}]"


def claim_text(hid, hyp):
    if not isinstance(hyp, dict):
        return f"`{hid}`: not evaluated."
    if hyp.get("confirmatory_pass") is True:
        return PASS_TEMPLATES.get(hid, f"`{hid}` passed the pre-registered gate.")
    return (
        f"`{hid}` was not confirmed by the pre-registered multiplicity-controlled family gate "
        "(inconclusive with respect to superiority/NI conjunction)."
    )


def _primary_section(primary):
    lines = ["## Track A confirmatory family (Holm step-down, m=3)", ""]
    if not isinstance(primary, dict):
        lines.append("Primary results unavailable (no valid primary checkpoint).")
        return lines
    hyps = primary.get("hypotheses") or {}
    lines += [
        HYP_TABLE_HEADER,
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for hid, h in hyps.items():
        h = h if isinstance(h, dict) else {}
        lines.append(
            f"| {hid} | {h.get('cand', 'n/a')} vs {h.get('ref', 'n/a')} | "
            f"{_fmt(h.get('dR'))} {_ci(h.get('dR_ci95'))} | "
            f"{_fmt(h.get('dF'))} {_ci(h.get('dF_ci95'))} | {_fmt(h.get('se_R'))} | "
            f"{_fmt(h.get('se_F'))} | {_fmt(h.get('p_R'))} | {_fmt(h.get('p_F'))} | "
            f"{_fmt(h.get('p_gate'))} | {_fmt(h.get('holm_rank'))} | "
            f"{_fmt(h.get('alpha_threshold'))} | {h.get('status', 'n/a')} |"
        )
    lines += ["", "### Claims", ""]
    for hid, h in hyps.items():
        lines.append(f"- {claim_text(hid, h)}")
    arms = primary.get("arms") or {}
    if arms:
        lines += [
            "",
            "### Arms (dialogue-level R and F)",
            "",
            "| Arm | R [95% CI] | F [95% CI] |",
            "|---|---|---|",
        ]
        for arm, a in arms.items():
            a = a if isinstance(a, dict) else {}
            lines.append(
                f"| {arm} | {_fmt(a.get('R'))} {_ci(a.get('R_ci95'))} | "
                f"{_fmt(a.get('F'))} {_ci(a.get('F_ci95'))} |"
            )
    notes = primary.get("policy_notes")
    if notes:
        lines += ["", "### Policy lock notes", "", "```json", _dump(notes), "```"]
    return lines


def _dump(value):
    try:
        return json.dumps(value, indent=2, sort_keys=True, default=str)[:20000]
    except (TypeError, ValueError):
        return str(value)[:20000]


def _secondary_section(secondary):
    lines = ["## Secondary and Track C blocks (descriptive, unadjusted)", ""]
    if not isinstance(secondary, dict) or not secondary:
        lines.append("No secondary blocks recorded.")
        return lines
    for name, block in secondary.items():
        block = block if isinstance(block, dict) else {"status": "error", "error": "not a dict"}
        status = block.get("status", "n/a")
        lines += [f"### {name} — status: {status}", ""]
        if status == "error":
            lines.append(f"Error: {block.get('error_type', 'n/a')}: {block.get('error', '')}")
        else:
            if block.get("label"):
                lines.append(f"_{block['label']}_")
            if block.get("caveat"):
                lines.append(f"_{block['caveat']}_")
            body = {k: v for k, v in block.items() if k not in ("status", "label", "caveat")}
            lines += ["", "```json", _dump(body), "```"]
        lines.append("")
    return lines


def _attempts_section(attempts):
    lines = ["## All locked_eval attempts and events", ""]
    if not attempts:
        lines.append("No attempt events recorded.")
        return lines
    lines += [
        "| # | event | attempt_id | labels_opened | exit_status | timestamp |",
        "|---|---|---|---|---|---|",
    ]
    for i, ev in enumerate(attempts, start=1):
        ev = ev if isinstance(ev, dict) else {}
        lines.append(
            f"| {i} | {ev.get('event', 'n/a')} | {ev.get('attempt_id', 'n/a')} | "
            f"{_fmt(ev.get('labels_opened'))} | {_fmt(ev.get('exit_status'))} | "
            f"{ev.get('timestamp_utc', 'n/a')} |"
        )
    return lines


def _header(results):
    results = results if isinstance(results, dict) else {}
    lines = [
        "# Phase 5 (F031) locked_eval report",
        "",
        f"- lock_hash: `{results.get('lock_hash', 'n/a')}`",
        f"- attempt_id: `{results.get('attempt_id', 'n/a')}`",
        f"- synthetic: {_fmt(results.get('synthetic'))}",
        f"- labels_opened: {_fmt(results.get('labels_opened'))}",
        f"- primary_checkpoint_valid: {_fmt(results.get('primary_checkpoint_valid'))}",
    ]
    if results.get("error_type") or results.get("error"):
        lines.append(f"- error: {results.get('error_type', '')}: {results.get('error', '')}")
    return lines


def _disclosures():
    return [
        "## Disclosures",
        "",
        f"- {REUSED_BENCHMARK}",
        f"- {OPEN_LOOP_LIMITATION}",
        f"- {FWER_JUSTIFICATION}",
        f"- {ICON_CAVEAT}",
        f"- {TRACK_B_CAVEAT}",
        f"- {LATENCY_CAVEAT}",
        f"- {PROHIBITED}",
    ]


def build_phase5_report(results, attempts, extra=None):
    results = results if isinstance(results, dict) else {}
    lines = _header(results) + [""]
    lines += _primary_section(results.get("primary")) + [""]
    lines += _secondary_section(results.get("secondary")) + [""]
    if extra:
        lines += ["## Extra", "", "```json", _dump(extra), "```", ""]
    lines += _attempts_section(attempts or []) + [""]
    lines += _disclosures()
    return "\n".join(lines) + "\n"


def build_failure_report(results, attempts):
    try:
        results = results if isinstance(results, dict) else {}
        lines = _header(results) + ["", "## Failure", ""]
        lines.append(f"{results.get('error_type', 'UnknownError')}: {results.get('error', '')}")
        lines += [""] + _attempts_section(attempts or []) + [""] + _disclosures()
        return "\n".join(lines) + "\n"
    except Exception as exc:  # noqa: BLE001 - last-resort static report
        return (
            f"# Phase 5 locked_eval failure report\n\nreport builder failed: {type(exc).__name__}\n"
        )
