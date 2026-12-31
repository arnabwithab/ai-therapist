"""CPU test for the lock-preserving P3 runner report normalization."""

from src import phase4_eval_runner as runner


def test_safe_build_report_handles_none_deployment_check(tmp_path):
    text = runner.safe_build_report_markdown(
        {
            "lock_hash": "abc",
            "candidate_1_layer": 20,
            "candidate_equals_baseline": True,
            "deployment_check": None,
            "h3_verdict": {"status": "not_run_candidate_equals_layer20_baseline"},
        },
        tmp_path,
    )
    assert "not_run_candidate_equals_layer20_baseline" in text
    assert "Deployment check" in text


def test_runner_main_monkeypatch_does_not_recurse(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.ev, "build_report_markdown", runner.safe_build_report_markdown)
    text = runner.safe_build_report_markdown(
        {
            "lock_hash": "abc",
            "candidate_1_layer": 20,
            "candidate_equals_baseline": True,
            "deployment_check": None,
            "h3_verdict": {"status": "not_run_candidate_equals_layer20_baseline"},
        },
        tmp_path,
    )
    assert "not_run_candidate_equals_layer20_baseline" in text
