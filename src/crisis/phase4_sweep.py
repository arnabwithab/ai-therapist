"""Phase 4 P1 all-layer validation sweep, controls, variants, and lock inputs.

P1 pre-lock code uses train/val labels only for fitting/selection; test metrics
are computed later by phase4_eval inside locked_eval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.crisis import phase4_baselines as bl
from src.crisis import phase4_config as cfg


def allocate_proportional(counts, total):
    """Deterministic largest-remainder allocation of ``total`` across strata."""
    keys = sorted(counts)
    available = sum(int(counts[key]) for key in keys)
    if total <= 0:
        return {key: 0 for key in keys}
    if total > available:
        raise ValueError("requested allocation exceeds available rows")
    quotas = {}
    remainders = []
    assigned = 0
    for key in keys:
        exact = total * counts[key] / available
        floor = int(exact)
        quotas[key] = floor
        assigned += floor
        remainders.append((exact - floor, key))
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders:
        if assigned >= total:
            break
        if quotas[key] < counts[key]:
            quotas[key] += 1
            assigned += 1
    while assigned < total:
        for key in keys:
            if assigned >= total:
                break
            if quotas[key] < counts[key]:
                quotas[key] += 1
                assigned += 1
    return quotas


def _dialogue_strata(records, split):
    """Return strata dict -> list of (dialogue_id, sorted clean record ids)."""
    slices = bl.label_slices(records, dataset_name=split)
    by_dialogue = {}
    for index, record in enumerate(records):
        if not slices["primary"][index]:
            continue
        dialogue_id = bl.record_dialogue_id(record, index)
        label = int(slices["y"][index])
        entry = by_dialogue.setdefault(dialogue_id, {"labels": set(), "ids": []})
        entry["labels"].add(label)
        entry["ids"].append(str(record.get("id", index)))
    strata = {}
    for dialogue_id in sorted(by_dialogue):
        entry = by_dialogue[dialogue_id]
        labels = entry["labels"]
        if len(labels) != 1:
            raise ValueError(
                f"{split} dialogue {dialogue_id} has mixed clean labels {sorted(labels)}"
            )
        label = next(iter(labels))
        stratum = f"{split}:{'clean_positive' if label == 1 else 'clean_negative'}"
        strata.setdefault(stratum, []).append((int(dialogue_id), sorted(entry["ids"])))
    return strata


def select_control_subset(
    records_by_split,
    *,
    target_rows=cfg.CONTROL_SUBSET_TARGET_ROWS,
    seed=cfg.CONTROL_SUBSET_SEED,
    splits=cfg.CONTROL_SUBSET_SPLITS,
):
    """Whole-dialogue stratified subset toward target_rows, deterministic seed."""
    if not isinstance(target_rows, int) or isinstance(target_rows, bool) or target_rows < 1:
        raise ValueError("target_rows must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")  # noqa: TRY004
    strata = {}
    for split in splits:
        if split not in records_by_split:
            raise ValueError(f"missing split records for {split!r}")
        strata.update(_dialogue_strata(records_by_split[split], split))
    if not strata:
        raise ValueError("no clean rows available for control subset")
    counts = {
        stratum: sum(len(ids) for _, ids in dialogues) for stratum, dialogues in strata.items()
    }
    quotas = allocate_proportional(counts, min(int(target_rows), sum(counts.values())))
    rng = np.random.default_rng(int(seed))
    selected = []
    by_stratum = {}
    for stratum in sorted(strata):
        dialogues = sorted(strata[stratum], key=lambda item: item[0])
        target = quotas.get(stratum, 0)
        if target <= 0:
            by_stratum[stratum] = {"rows": 0, "dialogues": 0, "target_rows": target}
            continue
        order = rng.permutation(len(dialogues))
        chosen_dialogues = []
        chosen_rows = 0
        for position in order:
            dialogue_id, ids = dialogues[int(position)]
            chosen_dialogues.append((dialogue_id, ids))
            chosen_rows += len(ids)
            if chosen_rows >= target:
                break
        by_stratum[stratum] = {
            "rows": chosen_rows,
            "dialogues": len(chosen_dialogues),
            "target_rows": target,
            "dialogues_list": [dialogue_id for dialogue_id, _ in chosen_dialogues],
        }
        split = stratum.split(":", 1)[0]
        for dialogue_id, ids in chosen_dialogues:
            for record_id in ids:
                selected.append(
                    {
                        "split": split,
                        "dialogue_id": int(dialogue_id),
                        "record_id": record_id,
                    }
                )
    selected.sort(key=lambda row: (row["split"], row["record_id"]))
    record_ids_sorted = [row["record_id"] for row in selected]
    if len(set(record_ids_sorted)) != len(record_ids_sorted):
        raise ValueError("control subset contains duplicate record ids")
    by_split = {}
    for split in splits:
        by_split[split] = sum(1 for row in selected if row["split"] == split)
    return {
        "schema_version": 1,
        "seed": int(seed),
        "target_rows": int(target_rows),
        "splits": list(splits),
        "rows": selected,
        "record_ids_sorted": record_ids_sorted,
        "counts": {
            "total_rows": len(selected),
            "by_split": by_split,
            "by_stratum": {
                key: {k: v for k, v in value.items() if k != "dialogues_list"}
                for key, value in by_stratum.items()
            },
            "n_dialogues": sum(value["dialogues"] for value in by_stratum.values()),
        },
        "all_clean_rows_per_selected_dialogue": True,
    }


def write_control_subset_manifest(
    records_dir,
    out_path,
    *,
    target_rows=cfg.CONTROL_SUBSET_TARGET_ROWS,
    seed=cfg.CONTROL_SUBSET_SEED,
):
    from src.crisis.features import read_jsonl

    records_dir = Path(records_dir)
    records_by_split = {}
    input_hashes = {}
    for split in cfg.CONTROL_SUBSET_SPLITS:
        path = records_dir / f"{split}.jsonl"
        records_by_split[split] = read_jsonl(path)
        input_hashes[split] = cfg.sha256_file(path)
    manifest = select_control_subset(records_by_split, target_rows=target_rows, seed=seed)
    manifest["input_record_hashes"] = input_hashes
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bl.write_json_atomic(out_path, manifest)
    manifest["manifest_sha256"] = cfg.sha256_file(out_path)
    return manifest


def _parser():
    parser = argparse.ArgumentParser(description="Phase 4 P1 sweep utilities.")
    parser.add_argument("--mode", choices=["manifest"], default="manifest")
    parser.add_argument("--records-dir", default=str(cfg.RECORDS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.DEFAULT_DATA_DIR))
    parser.add_argument("--target-rows", type=int, default=cfg.CONTROL_SUBSET_TARGET_ROWS)
    parser.add_argument("--seed", type=int, default=cfg.CONTROL_SUBSET_SEED)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.mode == "manifest":
        manifest = write_control_subset_manifest(
            args.records_dir,
            Path(args.out_dir) / cfg.CONTROL_SUBSET_MANIFEST_FILENAME,
            target_rows=args.target_rows,
            seed=args.seed,
        )
        print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
        print("manifest_sha256", manifest["manifest_sha256"])
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
