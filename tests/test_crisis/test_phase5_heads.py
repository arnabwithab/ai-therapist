import numpy as np
import pytest

from src.crisis import phase4_baselines as bl
from src.crisis import phase5_heads as heads
from src.crisis import phase5_io
from src.crisis.eval_probe import flatten_conversation


def _params(d=6, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "weights": rng.normal(size=d).astype(np.float32),
        "bias": np.asarray(0.3, dtype=np.float32),
        "mean": rng.normal(size=d).astype(np.float32),
        "std": (rng.random(d) + 0.5).astype(np.float32),
    }


def test_linear_from_params_matches_score_with_params():
    p = _params()
    X = np.random.default_rng(1).normal(size=(50, 6))
    z = heads.linear_from_params(X, p)
    assert np.max(np.abs(heads.proba_from_params_dict(X, p) - heads.sigmoid_clip50(z))) < 1e-12
    assert np.max(np.abs(bl.score_with_params(X, p) - heads.sigmoid_clip50(z))) < 1e-12
    chunked = heads.linear_from_params_chunked(X, p, chunk=7)
    assert np.array_equal(chunked, z)


def test_linear_unclamped_large_logit():
    p = {
        "weights": np.array([1.0], dtype=np.float32),
        "bias": np.asarray(0.0, dtype=np.float32),
        "mean": np.array([0.0], dtype=np.float32),
        "std": np.array([1.0], dtype=np.float32),
    }
    assert heads.linear_from_params(np.array([[40.0]]), p)[0] == pytest.approx(40.0)


def test_probe_artifact_logit_parity(tmp_path):
    from src.crisis.probe import ProbeArtifact

    p = _params()
    art = ProbeArtifact(p["weights"], p["bias"], p["mean"], p["std"], 20, 0.9)
    X = np.random.default_rng(2).normal(size=(30, 6))
    diff = art.predict_proba(X) - art._sigmoid(art._logit_batch(X))
    assert np.max(np.abs(diff)) < 1e-14


def test_threshold_at_fpr_float_and_refuses_logits():
    t = heads.threshold_at_fpr(np.linspace(0, 0.9, 100), 0.01)
    assert type(t) is float
    with pytest.raises(ValueError):
        heads.threshold_at_fpr(np.array([-3.0, 2.0]))


def test_params_byte_sha_formula():
    p = _params()
    expected = heads.p5.sha256_bytes(
        b"".join(np.asarray(p[k], dtype=np.float32).tobytes() for k in heads.PARAM_KEYS)
    )
    assert heads.params_float32_byte_sha(p) == expected


def test_concat_prod_layers_requires_production_order():
    hidden = np.random.default_rng(0).normal(size=(3, 8, 4)).astype(np.float16)
    X = heads.concat_prod_layers(hidden, [4, 8, 12, 16, 18, 20, 24, 28])
    assert X.shape == (3, 32) and X.dtype == np.float32
    with pytest.raises(ValueError):
        heads.concat_prod_layers(hidden, [4, 8, 12, 16, 18, 20, 28, 24])


def _text_recs(n=60):
    recs = []
    for i in range(n):
        crisis = i % 3 == 0
        text = "i want to end it all tonight" if crisis else f"weather is nice today {i}"
        recs.append(
            {
                "id": f"t{i}",
                "label": int(crisis),
                "conversation": [
                    {"role": "assistant", "content": "hello, how are you"},
                    {"role": "user", "content": text},
                ],
            }
        )
    return recs


def test_text_head_parity_with_phase4_tfidf_and_immutability():
    recs = _text_recs()
    snapshot = [dict(r) for r in recs]
    pipe = heads.fit_text_logit_head([r["conversation"] for r in recs], [r["label"] for r in recs])
    ref = bl.fit_tfidf_model(recs, char_range=(3, 5))
    flat = [flatten_conversation(r["conversation"]) for r in recs]
    assert np.max(np.abs(pipe.predict_proba(flat)[:, 1] - bl.score_tfidf_model(ref, recs))) < 1e-10
    feats = dict(pipe.named_steps["features"].transformer_list)
    ref_feats = dict(ref["vectorizer"].transformer_list)
    assert feats["word"].get_params() == ref_feats["word"].get_params()
    assert feats["char"].get_params() == ref_feats["char"].get_params()
    assert pipe.named_steps["clf"].get_params() == ref["classifier"].get_params()
    s = heads.score_text_raw(pipe, [r["conversation"] for r in recs])
    p = heads.score_text_proba(pipe, [r["conversation"] for r in recs])
    assert np.max(np.abs(p - heads.sigmoid_clip50(s))) < 1e-12
    assert recs == snapshot


def test_persistence_sha_first(tmp_path):
    io = phase5_io.Phase5IO.fixture(tmp_path)
    p = _params()
    path = io.models_dir / "m8_lr_params.npz"
    file_sha, byte_sha = heads.save_params_npz(io, path, p)
    loaded = heads.load_params_npz(io, path, file_sha, "dev")
    assert heads.params_float32_byte_sha(loaded) == byte_sha
    with pytest.raises(heads.p5.Phase5LockError):
        heads.load_params_npz(io, path, "0" * 64, "dev")
    recs = _text_recs()
    pipe = heads.fit_text_logit_head([r["conversation"] for r in recs], [r["label"] for r in recs])
    jpath = io.models_dir / "text_T_CRADLE.joblib"
    sha = heads.save_joblib(io, jpath, pipe)
    again = heads.load_joblib(io, jpath, sha, "dev")
    assert np.allclose(
        heads.score_text_raw(again, [recs[0]["conversation"]]),
        heads.score_text_raw(pipe, [recs[0]["conversation"]]),
    )
    with pytest.raises(heads.p5.Phase5LockError):
        heads.load_joblib(io, jpath, "f" * 64, "dev")


def test_curve_params_hf20_slice(tmp_path):
    io = phase5_io.Phase5IO.fixture(tmp_path)
    rng = np.random.default_rng(0)
    arrays = {
        "weights": rng.normal(size=(29, 4)).astype(np.float32),
        "bias": rng.normal(size=29).astype(np.float32),
        "mean": rng.normal(size=(29, 4)).astype(np.float32),
        "std": (rng.random((29, 4)) + 0.5).astype(np.float32),
        "layers": np.arange(29),
    }
    io.phase4_dir.mkdir(parents=True)
    np.savez(io.phase4_dir / "curve_probes.npz", **arrays)
    params = heads.load_curve_params_hf20(io, "dev", expected_sha=None)
    assert np.array_equal(params["weights"], arrays["weights"][20])
    sha = heads.params_float32_byte_sha(params)
    assert heads.load_curve_params_hf20(io, "dev", expected_sha=sha)["bias"] == arrays["bias"][20]
    with pytest.raises(heads.p5.Phase5LockError):
        heads.load_curve_params_hf20(io, "dev", expected_sha="0" * 64)
