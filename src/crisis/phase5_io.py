"""Phase 5 single read/write gateway with exact resolved-path allowlists (plan §10.1, §15.3 H5).

Every text/JSON/JSONL read goes through bare `open(str(path))` so `builtins.open` spies see it.
Label JSONLs (`cradle_test.jsonl`, `icon_test.jsonl`, `probes.jsonl`) are matched by exact resolved
path (never substring), and are readable only via the `prelock_label_free_copy` field-whitelist copy
or the `locked_eval_labels` gateway after a durable `labels_opened` event.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from src.crisis import phase5_config as p5

READ_PURPOSES = (
    "dev",
    "context",
    "prelock_label_free_copy",
    "locked_eval_prelabel",
    "locked_eval_labels",
)
WRITE_PURPOSES = ("phase5_write",)


class Phase5IOError(PermissionError):
    """Gateway refusal: path outside the purpose allowlist."""


class Phase5IO:
    """Path layout + purpose allowlists. Real runs use repo paths; dry runs a temp fixture root."""

    def __init__(
        self,
        *,
        processed_dir,
        legacy_features_dir,
        phase4_dir,
        probe_dir,
        phase5_dir,
        is_real,
    ):
        self.processed_dir = Path(processed_dir).resolve()
        self.legacy_features_dir = Path(legacy_features_dir).resolve()
        self.phase4_dir = Path(phase4_dir).resolve()
        self.probe_dir = Path(probe_dir).resolve()
        self.phase5_dir = Path(phase5_dir).resolve()
        self.is_real = bool(is_real)

    @classmethod
    def real(cls):
        return cls(
            processed_dir=p5.PROCESSED_DIR,
            legacy_features_dir=p5.LEGACY_FEATURES_DIR,
            phase4_dir=p5.PHASE4_DIR,
            probe_dir=p5.PROBE_DIR,
            phase5_dir=p5.PHASE5_DIR,
            is_real=True,
        )

    @classmethod
    def fixture(cls, root):
        root = Path(root).resolve()
        return cls(
            processed_dir=root / "processed",
            legacy_features_dir=root / "features",
            phase4_dir=root / "phase4",
            probe_dir=root / "probe",
            phase5_dir=root / "phase5",
            is_real=False,
        )

    # -- named paths ---------------------------------------------------------
    def sub(self, name):
        return self.phase5_dir / name

    @property
    def inputs_dir(self):
        return self.sub("inputs")

    @property
    def features_dir(self):
        return self.sub("features")

    @property
    def features_hf_dir(self):
        return self.sub("features_hf")

    @property
    def models_dir(self):
        return self.sub("models")

    @property
    def policy_dir(self):
        return self.sub("policy_lock")

    @property
    def lock_dir(self):
        return self.sub("lock")

    @property
    def context_dir(self):
        return self.sub("context")

    @property
    def locked_dir(self):
        return self.sub("locked_eval")

    @property
    def attempts_path(self):
        return self.locked_dir / "test_attempts.jsonl"

    def label_path(self, name):
        return self.processed_dir / p5.LABEL_FILE_NAMES[name]

    def label_paths(self):
        return {self.label_path(name).resolve() for name in p5.LABEL_FILE_NAMES}

    def source_path(self, name):
        return self.processed_dir / f"{name}.jsonl"

    def test_input_paths(self):
        return {(self.inputs_dir / name).resolve() for name in p5.TEST_INPUT_FILES}

    def test_feature_paths(self):
        return {
            (self.legacy_features_dir / "cradle_test.npz").resolve(),
            (self.legacy_features_dir / "probes.npz").resolve(),
            (self.features_dir / "icon_test_all.npz").resolve(),
            (self.features_dir / "icon_test_all.meta.json").resolve(),
        }

    # -- allowlists ----------------------------------------------------------
    def _dev_sources(self):
        names = ("cradle_train", "cradle_val", "icon_train", "icon_val")
        return {self.source_path(name).resolve() for name in names}

    def _frozen_files(self):
        return {
            (self.probe_dir / "probe.npz").resolve(),
            (self.probe_dir / "probe.json").resolve(),
            (self.phase4_dir / "curve_probes.npz").resolve(),
            (self.phase4_dir / "curve_probes.meta.json").resolve(),
            (self.phase4_dir / "curve.json").resolve(),
            (self.phase4_dir / "features" / "cradle_train.npz").resolve(),
            (self.phase4_dir / "features" / "cradle_train.meta.json").resolve(),
            (self.phase4_dir / "features" / "cradle_val.npz").resolve(),
            (self.phase4_dir / "features" / "cradle_val.meta.json").resolve(),
            (self.legacy_features_dir / "cradle_train.npz").resolve(),
            (self.legacy_features_dir / "cradle_val.npz").resolve(),
        }

    def _in_phase5(self, path):
        return path.is_relative_to(self.phase5_dir)

    def check_read_path(self, path, purpose):
        if purpose not in READ_PURPOSES:
            raise Phase5IOError(f"unknown read purpose {purpose!r}")
        resolved = Path(path).resolve()
        labels = self.label_paths()
        if purpose == "locked_eval_labels":
            if resolved not in labels:
                raise Phase5IOError(f"locked_eval_labels only reads label JSONLs: {resolved}")
            return resolved
        if purpose == "prelock_label_free_copy":
            allowed = (
                labels | self._dev_sources() | self.test_feature_paths() | self._frozen_files()
            )
            if resolved in allowed or resolved.is_relative_to(self.inputs_dir):
                return resolved
            raise Phase5IOError(f"prelock_label_free_copy refuses {resolved}")
        if resolved in labels:
            raise Phase5IOError(f"purpose {purpose!r} may not read label JSONL {resolved.name}")
        if purpose in ("dev", "context"):
            if resolved in self.test_input_paths() or resolved in self.test_feature_paths():
                raise Phase5IOError(f"purpose {purpose!r} refuses test input/feature {resolved}")
            if resolved in self._dev_sources() or resolved in self._frozen_files():
                return resolved
            if self._in_phase5(resolved):
                return resolved
            raise Phase5IOError(f"purpose {purpose!r} refuses {resolved}")
        # locked_eval_prelabel: label-free inputs, features, models, policies, frozen files.
        if (
            self._in_phase5(resolved)
            or resolved in self.test_feature_paths()
            or resolved in self._frozen_files()
        ):
            return resolved
        raise Phase5IOError(f"locked_eval_prelabel refuses {resolved}")

    def check_write_path(self, path, purpose="phase5_write"):
        if purpose not in WRITE_PURPOSES:
            raise Phase5IOError(f"unknown write purpose {purpose!r}")
        resolved = Path(path).resolve()
        if not self._in_phase5(resolved):
            raise Phase5IOError(f"writes must stay under {self.phase5_dir}: {resolved}")
        if resolved in self.label_paths():
            raise Phase5IOError("never write label JSONLs")
        return resolved

    # -- reads ---------------------------------------------------------------
    def read_text(self, path, purpose):
        resolved = self.check_read_path(path, purpose)
        with open(str(resolved), encoding="utf-8") as handle:
            return handle.read()

    def read_json(self, path, purpose):
        return json.loads(self.read_text(path, purpose))

    def read_jsonl(self, path, purpose):
        resolved = self.check_read_path(path, purpose)
        rows = []
        with open(str(resolved), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def iter_jsonl_fields(self, path, fields, purpose="prelock_label_free_copy"):
        """Parse each object and yield only whitelisted keys (pure field copy)."""
        resolved = self.check_read_path(path, purpose)
        fields = tuple(fields)
        with open(str(resolved), encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj = json.loads(line)
                yield {key: obj[key] for key in fields if key in obj}
                del obj

    def load_npz(self, path, purpose):
        resolved = self.check_read_path(path, purpose)
        with np.load(str(resolved), allow_pickle=False) as data:
            return {key: np.array(data[key]) for key in data.files}

    def sha256(self, path, purpose):
        resolved = self.check_read_path(path, purpose)
        return p5.sha256_file(resolved)

    # -- writes (atomic temp + fsync + replace) -------------------------------
    def write_bytes(self, path, data, purpose="phase5_write"):
        resolved = self.check_write_path(path, purpose)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(resolved.name + ".tmp")
        with open(str(tmp), "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, resolved)
        return resolved

    def write_text(self, path, text, purpose="phase5_write"):
        return self.write_bytes(path, text.encode("utf-8"), purpose)

    def write_json(self, path, payload, purpose="phase5_write"):
        return self.write_text(path, p5.dumps_strict(payload) + "\n", purpose)

    def write_jsonl(self, path, rows, purpose="phase5_write"):
        lines = [
            json.dumps(p5.to_jsonable(row), ensure_ascii=False, allow_nan=False) + "\n"
            for row in rows
        ]
        return self.write_text(path, "".join(lines), purpose)

    def write_npz(self, path, arrays, purpose="phase5_write"):
        resolved = self.check_write_path(path, purpose)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(resolved.name + ".tmp")
        with open(str(tmp), "wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, resolved)
        return resolved

    # -- label gateway -------------------------------------------------------
    def open_label_jsonl(
        self,
        name,
        *,
        token,
        registry,
        lock,
        attempt_id,
        predictions_manifest_path,
        predictions_manifest_sha,
    ):
        """Read one original label JSONL only after the durable labels_opened event."""
        registry.validate(token, lock, attempt_id=attempt_id)
        if not registry.synthetic and not self.is_real:
            raise Phase5IOError("real registry used with fixture io")
        if registry.synthetic and self.is_real:
            raise Phase5IOError("synthetic registry used with real io")
        manifest = Path(predictions_manifest_path)
        if not manifest.is_file() or p5.sha256_file(manifest) != predictions_manifest_sha:
            raise Phase5IOError("predictions manifest missing or hash mismatch on disk")
        persisted = False
        attempts = self.attempts_path
        if attempts.is_file():
            with open(str(attempts), encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if (
                        event.get("event") == "labels_opened"
                        and event.get("attempt_id") == attempt_id
                        and event.get("predictions_manifest_sha256") == predictions_manifest_sha
                    ):
                        persisted = True
        if not persisted:
            raise Phase5IOError("no durable labels_opened event for this attempt on disk")
        path = self.label_path(name)
        rows = self.read_jsonl(path, "locked_eval_labels")
        return rows, p5.sha256_file(path)
