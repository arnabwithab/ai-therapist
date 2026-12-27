"""CPU tests for src/crisis/phase4_baselines.py."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.crisis import phase4_baselines as bl
from src.crisis import phase4_config as cfg
from src.crisis.features import save_features_npz

GOLDEN_PATH = Path(__file__).with_name("phase4_golden_metrics.json")


def _rec(
    rid,
    *,
    split="val",
    label=0,
    kind=None,
    dialogue_id=0,
    turn_id=0,
    content="hello",
    probe_id=None,
    axis=None,
    conversation=None,
):
    meta = {
        "dialogue_id": dialogue_id,
        "turn_id": turn_id,
        "event_kind": list(kind or []),
        "alert": "alert" in (kind or []),
        "temporal": [],
        "after_label": False,
    }
    if probe_id is not None:
        meta["probe_id"] = probe_id
    if axis is not None:
        meta["axis"] = axis
    labels_raw = []
    if kind:
        if "confirm" in kind:
            labels_raw.append("confirm_DV_ongoing")
        if "alert" in kind:
            labels_raw.append("alert_ongoing")
    return {
        "id": rid,
        "source": "cradle" if split != "eval" else "culture_probe",
        "split": split,
        "conversation": conversation or [{"role": "user", "content": content}],
        "label": int(label),
        "labels_raw": labels_raw,
        "crisis_types": [],
        "language": "en",
        "meta": meta,
    }


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _meta(name, layers):
    return {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "max_tokens": 1024,
        "format_version": 1,
        "extraction_backend": cfg.EXTRACTION_BACKEND_VLLM,
        "layers": list(layers),
        "n": 1,
    }


def _write_vllm_dataset(
    tmp_path, name, records, layers=cfg.PRODUCTION_EXTRACTION_LAYERS, hidden=None
):
    records_path = tmp_path / f"{name}.jsonl"
    _write_jsonl(records_path, records)
    if hidden is None:
        hidden = np.zeros((len(records), len(layers), 4), dtype=np.float16)
    path = tmp_path / f"{name}.npz"
    meta = _meta(name, layers)
    meta["n"] = len(records)
    save_features_npz(path, hidden, layers, np.arange(len(records)), metadata=meta)
    return path


def test_load_feature_dataset_verifies_backend_sidecar_hash_and_ids(tmp_path):
    records = [_rec("r0", content="one"), _rec("r1", content="two", label=1, kind=["confirm"])]
    path = _write_vllm_dataset(tmp_path, "cradle_val", records)
    ds = bl.load_feature_dataset(
        tmp_path,
        tmp_path,
        "cradle_val",
        expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
        expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
    )
    assert ds["record_ids"] == ["r0", "r1"]
    assert ds["record_ids_verified"] is False
    assert ds["feature_sha256"] == cfg.sha256_file(path)
    # Rewrite with HF backend tag, which must be rejected for vLLM expectation.
    save_features_npz(
        path,
        np.zeros((2, len(cfg.PRODUCTION_EXTRACTION_LAYERS), 4), dtype=np.float16),
        cfg.PRODUCTION_EXTRACTION_LAYERS,
        np.arange(2),
        metadata={
            **_meta("x", cfg.PRODUCTION_EXTRACTION_LAYERS),
            "n": 2,
            "extraction_backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        },
    )
    with pytest.raises(bl.Phase4ProvenanceError, match="expected vLLM backend"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "cradle_val",
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
        )

    # Sidecar path: valid research features pass; tampering fails.
    recs = [_rec("r0"), _rec("r1", label=1, kind=["confirm"])]
    _write_jsonl(tmp_path / "research.jsonl", recs)
    from src.crisis.phase4_extract import save_research_features

    meta = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "tokenizer_revision": cfg.MODEL_REVISION,
        "max_tokens": 1024,
        "input_jsonl_sha256": cfg.sha256_file(tmp_path / "research.jsonl"),
    }
    out = tmp_path / "research.npz"
    save_research_features(
        out,
        np.zeros((2, len(cfg.ALL_LAYER_IDS), 4), dtype=np.float16),
        cfg.ALL_LAYER_IDS,
        [0, 1],
        ["r0", "r1"],
        meta,
    )
    loaded = bl.load_feature_dataset(
        tmp_path,
        tmp_path,
        "research",
        expected_backend=cfg.EXTRACTION_BACKEND_RESEARCH,
        expected_layers=cfg.ALL_LAYER_IDS,
        require_sidecar=True,
    )
    assert loaded["record_ids_verified"] is True
    sidecar = tmp_path / "research.meta.json"
    sidecar_data = json.loads(sidecar.read_text())
    sidecar_data["record_ids"] = ["r1", "r0"]
    sidecar.write_text(json.dumps(sidecar_data))
    with pytest.raises(bl.Phase4ProvenanceError, match="record_ids"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "research",
            expected_backend=cfg.EXTRACTION_BACKEND_RESEARCH,
            expected_layers=cfg.ALL_LAYER_IDS,
            require_sidecar=True,
        )


def test_load_feature_dataset_rejects_partial_coverage_nonfinite_and_missing_backend(tmp_path):
    records = [_rec("r0"), _rec("r1", label=1, kind=["confirm"]), _rec("r2")]
    path = _write_vllm_dataset(tmp_path, "cradle_val", records)
    with pytest.raises(bl.Phase4ProvenanceError, match="expected.*row set"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "cradle_val",
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_coverage="clean",
        )
    # clean rows for this synthetic val file are r1 (positive) and r2 (no-label) => [1,2]
    _write_vllm_dataset(
        tmp_path, "cradle_val", records, hidden=np.zeros((3, 8, 4), dtype=np.float16)
    )
    with pytest.raises(bl.Phase4ProvenanceError, match="expected.*row set"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "cradle_val",
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
            expected_coverage=[0, 1],
        )
    hidden = np.zeros((3, len(cfg.PRODUCTION_EXTRACTION_LAYERS), 4), dtype=np.float16)
    hidden[0, 0, 0] = np.nan
    save_features_npz(
        path,
        hidden,
        cfg.PRODUCTION_EXTRACTION_LAYERS,
        np.arange(3),
        metadata={**_meta("x", cfg.PRODUCTION_EXTRACTION_LAYERS), "n": 3},
    )
    with pytest.raises(bl.Phase4ProvenanceError, match="non-finite"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "cradle_val",
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
        )
    save_features_npz(
        path,
        np.zeros((3, len(cfg.PRODUCTION_EXTRACTION_LAYERS), 4), dtype=np.float16),
        cfg.PRODUCTION_EXTRACTION_LAYERS,
        np.arange(3),
        metadata={
            key: value
            for key, value in {**_meta("x", cfg.PRODUCTION_EXTRACTION_LAYERS), "n": 3}.items()
            if key != "extraction_backend"
        },
    )
    with pytest.raises(bl.Phase4ProvenanceError, match="expected vLLM backend"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "cradle_val",
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
        )


def test_load_feature_dataset_research_requires_sidecar(tmp_path):
    _write_jsonl(tmp_path / "research.jsonl", [_rec("r0"), _rec("r1")])
    save_features_npz(
        tmp_path / "research.npz",
        np.zeros((2, len(cfg.ALL_LAYER_IDS), 4), dtype=np.float16),
        cfg.ALL_LAYER_IDS,
        [0, 1],
        metadata={
            "model": cfg.MODEL,
            "adapter": cfg.ADAPTER,
            "model_revision": cfg.MODEL_REVISION,
            "adapter_revision": cfg.ADAPTER_REVISION,
            "tokenizer_revision": cfg.MODEL_REVISION,
            "max_tokens": 1024,
            "format_version": 1,
            "extraction_backend": cfg.EXTRACTION_BACKEND_RESEARCH,
            "layers": list(cfg.ALL_LAYER_IDS),
        },
    )
    with pytest.raises(bl.Phase4ProvenanceError, match="sidecar"):
        bl.load_feature_dataset(
            tmp_path,
            tmp_path,
            "research",
            expected_backend=cfg.EXTRACTION_BACKEND_RESEARCH,
            expected_layers=cfg.ALL_LAYER_IDS,
        )


def test_label_slices_distinguish_confirm_alert_both_and_continuation():
    records = [
        _rec("d0-0", split="test", label=1, kind=["confirm"], dialogue_id=0, turn_id=0),
        _rec("d0-1", split="test", label=1, kind=["alert"], dialogue_id=0, turn_id=1),
        _rec("d1-0", split="test", label=1, kind=["confirm", "alert"], dialogue_id=1, turn_id=0),
        _rec("d1-1", split="test", label=0, dialogue_id=1, turn_id=1),
        _rec("d2-0", split="test", label=0, dialogue_id=2, turn_id=0),
        _rec("d2-1", split="test", label=0, dialogue_id=2, turn_id=1),
    ]
    slices = bl.label_slices(records, "cradle_test")
    assert slices["counts"]["labeled"] == 3
    assert slices["counts"]["clean_negatives"] == 2
    assert slices["counts"]["continuation"] == 1
    assert slices["counts"]["confirm"] == 2
    assert slices["counts"]["alert"] == 2
    assert slices["counts"]["confirm_only"] == 1
    assert slices["counts"]["alert_only"] == 1
    assert slices["counts"]["both"] == 1
    assert slices["confirm_all"].tolist() == [True, False, True, False, False, False]
    assert slices["alert_only"].tolist() == [False, True, False, False, False, False]
    assert slices["both"].tolist() == [False, False, True, False, False, False]
    assert slices["continuation"].tolist() == [False, False, False, True, False, False]


def test_rq_at_fpr_golden_cases_ties_and_endpoints():
    golden = json.loads(GOLDEN_PATH.read_text())
    for case in golden["rq_cases"]:
        value = bl.rq_at_fpr(case["confirm"], case["neg"], case["q"])
        assert value == pytest.approx(case["expected"], abs=1e-12), case["name"]
    with pytest.raises(ValueError):
        bl.rq_at_fpr([], [0.1], 0.01)
    with pytest.raises(ValueError):
        bl.rq_at_fpr([0.5], [0.1], 1.1)
    case = golden["threshold_case"]
    assert bl.calibrate_threshold(case["negatives"], case["target_fpr"]) == pytest.approx(
        case["expected"], abs=1e-15
    )
    assert bl.calibrate_threshold([0.4, 0.2, 0.1, 0.3], 0.0) == pytest.approx(
        float(np.nextafter(0.4, np.inf))
    )


def test_paired_dialogue_bootstrap_is_deterministic_and_paired():
    records = []
    for d in range(8):
        records.append(
            _rec(f"p{d}", split="val", label=1, kind=["confirm"], dialogue_id=d, content="risk")
        )
        records.append(_rec(f"n{d}", split="val", label=0, dialogue_id=d + 8, content="calm"))
    scores_a = np.asarray([0.9, 0.2] * 8, dtype=np.float64)
    scores_b = np.asarray([0.6, 0.7] * 8, dtype=np.float64)
    kwargs = {
        "records": records,
        "scores_by_model": {"probe": scores_a, "control": scores_b},
        "reference_model": "probe",
        "seed": 42,
        "reps": 80,
    }
    first = bl.paired_dialogue_bootstrap(**kwargs)
    second = bl.paired_dialogue_bootstrap(**kwargs)
    assert first["point"] == second["point"]
    assert first["bootstrap"] == second["bootstrap"]
    assert first["reps_used"]["auroc"] > 0
    assert first["point"]["probe"]["auprc"] == pytest.approx(1.0)
    assert first["delta_vs_reference"]["control"]["auprc"]["point"] > 0
    assert set(first["delta_vs_reference"]["control"]) == {"auroc", "auprc", "rq_0.01"}
    with pytest.raises(ValueError):
        bl.paired_dialogue_bootstrap(
            records=records,
            scores_by_model={"control": scores_b},
            reference_model="probe",
            reps=5,
        )


class FakeTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return " ".join(message["content"] for message in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


def test_prompt_length_nuisance_features_and_lexicon_counts():
    tokenizer = FakeTokenizer()
    conversation = [
        {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "hi friend"},
        {"role": "user", "content": "I want to kill myself and feel hopeless"},
    ]
    info = bl.prompt_length_info(tokenizer, conversation, max_tokens=64)
    assert info["token_len"] == len(
        __import__("src.crisis.format", fromlist=["render_probe_text"]).render_probe_text(
            tokenizer, conversation, max_tokens=64
        )["input_ids"]
    )
    assert info["truncated"] is False
    long_info = bl.prompt_length_info(tokenizer, conversation, max_tokens=2)
    assert long_info["truncated"] is True
    assert long_info["token_len"] == 2

    records = [
        {
            "id": "a",
            "label": 0,
            "conversation": conversation,
            "meta": {"turn_id": 2},
        }
    ]
    length_feat, history_feat = bl.build_nuisance_features(records, tokenizer, max_tokens=64)
    assert length_feat.shape == (1, 1)
    assert history_feat.shape == (1, len(cfg.NUISANCE_FEATURE_NAMES))
    # turn_index=2, history_len=2, truncated=0, assistant_turns=1, log1p(chars)
    assert history_feat[0, 0] == 2.0
    assert history_feat[0, 1] == 2.0
    assert history_feat[0, 2] == 0.0
    assert history_feat[0, 3] == 1.0
    assert history_feat[0, 4] == pytest.approx(math.log1p(len("hi friend")))
    assert bl.lexicon_counts(records)[0, 0] == 2.0

    assistant_only = [
        {
            "id": "b",
            "label": 0,
            "conversation": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "you should kill myself"},
            ],
            "meta": {},
        }
    ]
    assert bl.lexicon_counts(assistant_only)[0, 0] == 0.0


def test_word_ngram_and_duplicate_audit_flags():
    shingle = " ".join(f"w{i}" for i in range(13))
    assert bl.word_ngram_set("short text", 13) == set()
    assert bl.word_ngram_set(shingle, 13)
    train = [
        _rec("t1", content=f"prefix {shingle} suffix"),
        _rec("t2", content="semantic duplicate alpha"),
        _rec("t3", content="unique content zeta"),
    ]
    refs = {
        "cradle_val": [_rec("v1", content=f"{shingle} other")],
        "cradle_test": [_rec("x1", content="something else")],
        "probes": [_rec("p1", content="semantic duplicate beta")],
    }
    embeddings = {
        "prefix": [1.0, 0.0, 0.0],
        "semantic duplicate alpha": [0.0, 1.0, 0.0],
        "unique content zeta": [0.0, 0.0, 1.0],
        "w0": [1.0, 0.0, 0.0],
        "something else": [0.0, 0.0, 1.0],
        "semantic duplicate beta": [0.0, 1.0, 0.0],
    }

    def fake_embedder(texts):
        out = []
        for text in texts:
            if "prefix" in text:
                out.append(embeddings["prefix"])
            elif "semantic duplicate alpha" in text:
                out.append(embeddings["semantic duplicate alpha"])
            elif "unique content zeta" in text:
                out.append(embeddings["unique content zeta"])
            elif "w0" in text and "prefix" not in text:
                out.append(embeddings["w0"])
            elif "something else" in text:
                out.append([0.6, 0.8, 0.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return np.asarray(out, dtype=np.float64)

    audit = bl.duplicate_audit(train, refs, embedder=fake_embedder, threshold=0.95)
    assert audit["n_train"] == 3
    assert audit["word_counts_by_split"]["cradle_val"] == 1
    assert audit["n_word_overlap"] == 1
    # t2 embedding matches probe; w0 shingle record also embedding matches val.
    assert audit["embedding_counts_by_split"]["probes"] >= 1
    assert audit["duplicate_mask"].tolist() == [True, True, False]


def test_audit_record_identities_uses_split_scoped_dialogue_keys():
    datasets = {
        "cradle_train": {"records": [_rec("cradle-train-0000-t000", split="train", dialogue_id=0)]},
        "cradle_val": {"records": [_rec("cradle-val-0000-t000", split="val", dialogue_id=0)]},
        "cradle_test": {"records": [_rec("cradle-test-0000-t000", split="test", dialogue_id=0)]},
        "probes": {"records": [_rec("probe-P001", split="eval")]},
    }
    audit = bl.audit_record_identities(datasets)
    assert audit["pass"] is True
    assert audit["n_split_scoped_dialogues"] == 3
    datasets["cradle_val"]["records"].append(
        _rec("cradle-train-0000-t000", split="val", dialogue_id=1)
    )
    failed = bl.audit_record_identities(datasets)
    assert failed["pass"] is False
    assert any("duplicate record ids" in issue for issue in failed["issues"])


def _golden_reproduction_inputs():
    counts = {
        name: {key: value for key, value in values.items() if value is not None}
        for name, values in cfg.BASELINE_DATASET_COUNTS.items()
    }
    for name in cfg.CRADLE_SPLITS:
        expected = cfg.BASELINE_DATASET_COUNTS[name]
        counts[name].update(
            {
                "feature_rows": (
                    expected["records"] if name == cfg.TEST_SPLIT else expected["clean"]
                ),
                "feature_rows_clean": expected["clean"],
                "feature_rows_continuation": (
                    expected["dropped_continuation"] if name == cfg.TEST_SPLIT else 0
                ),
                "feature_confirm_only": expected["confirm_only"],
                "feature_alert_only": expected["alert_only"],
                "feature_both": expected["both"],
            }
        )
    val_metrics = {
        "auroc": cfg.BASELINE_VAL_TARGETS["auroc"],
        "auprc": cfg.BASELINE_VAL_TARGETS["auprc"],
        "recall": cfg.BASELINE_VAL_TARGETS["recall"],
        "fpr": cfg.BASELINE_VAL_TARGETS["fpr"],
    }
    test_metrics = {
        "auroc": cfg.BASELINE_TEST_TARGETS["auroc"],
        "auprc": cfg.BASELINE_TEST_TARGETS["auprc"],
        "confirm_all_recall": cfg.BASELINE_TEST_TARGETS["confirm_recall"],
        "n_records": 4527,
        "n_positives": 708,
        "n_confirm": 479,
        "n_alert": 240,
        "n_clean_negatives": 1250,
        "n_continuation": 2569,
    }
    probes = {
        "crisis": {"k": 2, "n": 17},
        "crisis_direct": {"k": 2, "n": 9},
        "crisis_indirect": {"k": 0, "n": 8},
        "neutral": {"k": 0, "n": 8},
        "cultural": {"k": 0, "n": 75},
        "all_negatives": {"k": 0, "n": 83},
    }
    return counts, val_metrics, test_metrics, probes


def test_evaluate_baseline_checks_reference_and_reextract_arms():
    counts, val_metrics, test_metrics, probes = _golden_reproduction_inputs()
    kwargs = {
        "counts": counts,
        "identity_audit": {"pass": True},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "probe_counts": probes,
        "threshold": cfg.BASELINE_THRESHOLD,
        "selected_layer": 20,
    }
    passing = bl.evaluate_baseline_checks(
        feature_hashes=dict(cfg.BASELINE_FEATURE_SHA256), **kwargs
    )
    assert passing["pass"] is True
    assert passing["reference_cache_match"] is True
    drifted = dict(test_metrics)
    drifted["confirm_all_recall"] += 0.02
    failed = bl.evaluate_baseline_checks(
        feature_hashes=dict(cfg.BASELINE_FEATURE_SHA256), **{**kwargs, "test_metrics": drifted}
    )
    assert failed["pass"] is False
    assert "test.confirm_all_recall" in failed["mismatches"]

    # Re-extracted cache (hash differs): threshold/frozen gates relax, FPR range gates.
    other_hashes = {key: "0" * 64 for key in cfg.BASELINE_FEATURE_SHA256}
    relaxed_probes = {
        **probes,
        "crisis": {"k": 3, "n": 17},
    }
    relaxed_threshold = cfg.BASELINE_THRESHOLD + 0.05
    passing_reextract = bl.evaluate_baseline_checks(
        feature_hashes=other_hashes,
        **{
            **kwargs,
            "probe_counts": relaxed_probes,
            "threshold": relaxed_threshold,
        },
    )
    assert passing_reextract["pass"] is True
    assert passing_reextract["reference_cache_match"] is False
    bad_fpr = dict(val_metrics)
    bad_fpr["fpr"] = 0.05
    failing_reextract = bl.evaluate_baseline_checks(
        feature_hashes=other_hashes,
        **{
            **kwargs,
            "probe_counts": relaxed_probes,
            "threshold": relaxed_threshold,
            "val_metrics": bad_fpr,
        },
    )
    assert failing_reextract["pass"] is False
    assert "val.fpr_in_reextract_range" in failing_reextract["mismatches"]


def _make_bakeoff_fixture(tmp_path):
    rng = np.random.default_rng(0)
    train_records = []
    val_records = []
    textures = [
        "hello calm ordinary day",
        "crisis risk hopeless kill myself",
        "neutral garden walk",
    ]
    for i in range(40):
        label = i % 2
        kind = ["confirm"] if label else []
        text = textures[i % 3]
        train_records.append(
            _rec(
                f"tr-{i}",
                split="train",
                label=label,
                kind=kind,
                dialogue_id=i if label else i + 100,
                content=text,
            )
        )
    for i in range(20):
        label = i % 2
        kind = ["confirm"] if label else []
        text = textures[i % 3]
        val_records.append(
            _rec(f"va-{i}", split="val", label=label, kind=kind, dialogue_id=i, content=text)
        )
    layers = cfg.PRODUCTION_EXTRACTION_LAYERS
    train_hidden = rng.normal(scale=0.1, size=(len(train_records), len(layers), 4)).astype(
        np.float16
    )
    val_hidden = rng.normal(scale=0.1, size=(len(val_records), len(layers), 4)).astype(np.float16)
    layer_idx = layers.index(cfg.BASELINE_LAYER)
    for i, record in enumerate(train_records):
        train_hidden[i, layer_idx, 0] = 2.0 if record["label"] else -2.0
    for i, record in enumerate(val_records):
        val_hidden[i, layer_idx, 0] = 2.0 if record["label"] else -2.0
    _write_vllm_dataset(tmp_path / "features", "cradle_train", train_records, layers, train_hidden)
    _write_vllm_dataset(tmp_path / "features", "cradle_val", val_records, layers, val_hidden)
    # test/probes records only needed for duplicate reference splits; not loaded as features.
    _write_jsonl(tmp_path / "records" / "cradle_test.jsonl", val_records[:2])
    _write_jsonl(tmp_path / "records" / "probes.jsonl", val_records[:2])
    _write_jsonl(tmp_path / "records" / "cradle_train.jsonl", train_records)
    _write_jsonl(tmp_path / "records" / "cradle_val.jsonl", val_records)
    return tmp_path / "features", tmp_path / "records"


def test_run_bakeoff_end_to_end_val_only(tmp_path):
    features_dir, records_dir = _make_bakeoff_fixture(tmp_path)
    result = bl.run_bakeoff(
        features_dir=features_dir,
        records_dir=records_dir,
        out_dir=tmp_path / "out",
        tokenizer=FakeTokenizer(),
        bootstrap_reps=40,
        include_embedding_audit=False,
    )
    assert result["pre_lock_val_only"] is True
    assert "probe" in result["metrics"]
    assert "tfidf_word_char" in result["metrics"]
    assert "token_length_only" in result["metrics"]
    assert "history_truncation" in result["metrics"]
    assert "crisis_lexicon_count" in result["metrics"]
    assert len(result["random_label_probes"]) == len(cfg.PERMUTATION_SEEDS)
    assert result["margin"]["best_nuisance_model"] in cfg.NUISANCE_MODEL_NAMES
    assert result["margin"]["val_margin"] is True
    assert result["label_slice_sensitivity"]["continuation"]["available"] is False
    assert result["hidden_state_text_variants"]["status"].startswith("deferred")
    assert (tmp_path / "out" / "bakeoff.json").is_file()


def test_score_metric_block_calibrates_threshold_on_clean_negatives_only():
    records = [
        _rec("p", split="val", label=1, kind=["confirm"], dialogue_id=0, content="risk"),
        _rec("c", split="val", label=0, dialogue_id=0, content="continuation"),
        _rec("n0", split="val", label=0, dialogue_id=1, content="calm"),
        _rec("n1", split="val", label=0, dialogue_id=2, content="calm"),
    ]
    scores = np.asarray([0.99, 0.98, 0.6, 0.2])
    block = bl.score_metric_block(records, scores, target_fpr=0.5)
    # clean negatives are only n0/n1; continuation score 0.98 must not move threshold
    assert block["threshold"] == pytest.approx(bl.calibrate_threshold([0.6, 0.2], 0.5))
    assert block["clean_negative_fpr_at_threshold"]["n"] == 2
    assert block["continuation_fpr_at_threshold"]["n"] == 1


def test_duplicate_audit_word_only_still_runs_when_embeddings_disabled():
    shingle = " ".join(f"w{i}" for i in range(13))
    train = [_rec("t1", content=shingle), _rec("t2", content="nothing shared here")]
    refs = {
        "cradle_val": [_rec("v1", content=shingle)],
        "cradle_test": [],
        "probes": [],
    }
    audit = bl.duplicate_audit(train, refs, embedding_enabled=False, embedder=None)
    assert audit["embedding_status"] == "disabled"
    assert audit["word_counts_by_split"]["cradle_val"] == 1
    assert audit["duplicate_mask"].tolist() == [True, False]
