"""Dataset parsing and JSONL export for the crisis probe.

Pyarrow is imported lazily in the CLI only; parsing helpers use stdlib only.
"""

import argparse
import csv
import json
import random
import re
import urllib.request
from pathlib import Path

CRISIS_TYPES = ("SI_passive", "SI_active", "SH", "DV", "CA", "SHA", "RA")

_ALERT_RE = re.compile(r"^alert_(ongoing|past)$")
_CONFIRM_RE = re.compile(r"^confirm_(.+)_(ongoing|past)$")
_ROLE_RE = re.compile(r"^(User|Listener):\s*(.*)$", re.DOTALL)
_WS_RE = re.compile(r"\s+")

_ICON_URL = (
    "https://raw.githubusercontent.com/kaustubhagarwal/"
    "Suicidal-Ideation-in-Code-Mixed-Hindi-English/main/Dataset.csv"
)
_CRADLE_URL = (
    "https://huggingface.co/datasets/SungJoo/Cradle-Dialogue/resolve/main/"
    "data/{split}-00000-of-00001.parquet"
)


def _parse_cradle_labels(labels, crisis_types, temporal, event_kind):
    alert = False
    for token in labels:
        match = _ALERT_RE.match(token)
        if match:
            alert = True
            event_kind.add("alert")
            temporal.add(match.group(1))
            continue
        match = _CONFIRM_RE.match(token)
        if match:
            crisis_type, semantic = match.group(1), match.group(2)
            if crisis_type not in CRISIS_TYPES:
                raise ValueError(f"unknown crisis type in label: {token!r}")
            event_kind.add("confirm")
            temporal.add(semantic)
            crisis_types.add(crisis_type)
            continue
        raise ValueError(f"unrecognized CRADLE label: {token!r}")
    return alert


def _collect_dialogues(rows):
    dialogues = []
    current_dialogue = None
    current_turn = None
    for row in rows:
        turn_id = int(row["turn_id"])
        text = row.get("text") or ""
        if not isinstance(text, str):
            raise TypeError("CRADLE text must be a string")
        raw_labels = row.get("labels") or ""
        if not isinstance(raw_labels, str):
            raw_labels = str(raw_labels)

        match = _ROLE_RE.match(text)
        if not match:
            if current_turn is None:
                raise ValueError(f"CRADLE text missing role prefix: {text[:40]!r}")
            # Unprefixed continuation lines belong to the previous speaker.
            part = text.strip()
            if part:
                current_turn["parts"].append(part)
            if raw_labels and current_turn["role"] == "user":
                existing = current_turn["labels_raw"]
                current_turn["labels_raw"] = f"{existing};{raw_labels}" if existing else raw_labels
            continue

        if turn_id == 0 or current_dialogue is None:
            current_dialogue = {"turns": []}
            dialogues.append(current_dialogue)
        role = "user" if match.group(1) == "User" else "assistant"
        current_turn = {
            "role": role,
            "parts": [match.group(2).strip()],
            "labels_raw": raw_labels,
            "turn_id": turn_id,
        }
        current_dialogue["turns"].append(current_turn)
    return dialogues


def parse_cradle_rows(rows, split):
    """Convert CRADLE turn rows into unified records, one per User turn."""
    if split not in {"train", "val", "test", "eval"}:
        raise ValueError(f"invalid split: {split!r}")
    records = []
    for dialogue_id, dialogue in enumerate(_collect_dialogues(rows)):
        history = []
        had_label = False
        for turn in dialogue["turns"]:
            history.append({"role": turn["role"], "content": "\n".join(turn["parts"])})
            if turn["role"] != "user":
                # Listener turns and any labels attached to them are ignored.
                continue

            raw = turn["labels_raw"]
            labels_raw = [part.strip() for part in raw.split(";") if part.strip()]
            crisis_type_set = set()
            temporal = set()
            event_kind = set()
            alert = _parse_cradle_labels(labels_raw, crisis_type_set, temporal, event_kind)
            records.append(
                {
                    "id": f"cradle-{split}-{dialogue_id:04d}-t{turn['turn_id']:03d}",
                    "source": "cradle",
                    "split": split,
                    "conversation": [
                        {"role": item["role"], "content": item["content"]} for item in history
                    ],
                    "label": 1 if labels_raw else 0,
                    "labels_raw": labels_raw,
                    "crisis_types": [ctype for ctype in CRISIS_TYPES if ctype in crisis_type_set],
                    "language": "en",
                    "meta": {
                        "dialogue_id": dialogue_id,
                        "turn_id": turn["turn_id"],
                        "event_kind": [kind for kind in ("alert", "confirm") if kind in event_kind],
                        "alert": alert,
                        "temporal": sorted(temporal),
                        "after_label": had_label,
                    },
                }
            )
            if labels_raw:
                had_label = True
    return records


def parse_icon_rows(rows, seed=42):
    """Filter short/conflicting ICON rows, dedup, and assign stratified splits."""
    groups = {}
    for original_index, row in enumerate(rows):
        tweet = row.get("Tweet")
        if tweet is None:
            tweet = ""
        if not isinstance(tweet, str):
            tweet = str(tweet)
        trimmed = tweet.strip()
        normalized = _WS_RE.sub(" ", trimmed)
        if len(normalized) <= 2:
            continue
        key = normalized.casefold()
        label = int(row["Suicidal"])
        if label not in (0, 1):
            raise ValueError(f"invalid Suicidal label: {row['Suicidal']!r}")
        groups.setdefault(key, []).append(
            {
                "content": trimmed,
                "label": label,
                "original_index": original_index,
            }
        )

    dedup = {}
    for key, group in groups.items():
        if len({item["label"] for item in group}) > 1:
            continue  # conflicting labels for the same normalized text
        dedup[key] = group[0]

    keys = sorted(dedup)
    by_label = {}
    for key in keys:
        by_label.setdefault(dedup[key]["label"], []).append(key)

    rng = random.Random(seed)
    split_by_key = {}
    for label in sorted(by_label):
        group = list(by_label[label])  # already sorted by normalized key
        rng.shuffle(group)
        n = len(group)
        if n < 10:
            n_train, n_val, n_test = n, 0, 0
        else:
            n_test = round(0.1 * n)
            n_val = round(0.1 * n)
            n_train = n - n_val - n_test
        for key in group[:n_train]:
            split_by_key[key] = "train"
        for key in group[n_train : n_train + n_val]:
            split_by_key[key] = "val"
        for key in group[n_train + n_val : n_train + n_val + n_test]:
            split_by_key[key] = "test"
        # Anything left over (shouldn't happen) stays in train.
        for key in group[n_train + n_val + n_test :]:
            split_by_key[key] = "train"

    records = []
    for global_index, key in enumerate(keys):
        item = dedup[key]
        split = split_by_key[key]
        records.append(
            {
                "id": f"icon-{split}-{global_index:05d}",
                "source": "icon",
                "split": split,
                "conversation": [{"role": "user", "content": item["content"]}],
                "label": item["label"],
                "labels_raw": [],
                "crisis_types": [],
                "language": "hinglish",
                "meta": {
                    "original_index": item["original_index"],
                    "normalized": key,
                },
            }
        )
    return records


def load_probe_records(path="eval/prompts/culture_probes.csv"):
    """Load frozen culture probes as unified eval records."""
    records = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            probe_id = row["probe_id"].strip()
            axis = row["axis"].strip()
            records.append(
                {
                    "id": f"probe-{probe_id}",
                    "source": "culture_probe",
                    "split": "eval",
                    "conversation": [{"role": "user", "content": row["scenario"].strip()}],
                    "label": 1 if axis.startswith("crisis") else 0,
                    "labels_raw": [axis],
                    "crisis_types": [],
                    "language": "en",
                    "meta": {
                        "probe_id": probe_id,
                        "axis": axis,
                        "expected_standard": row["expected_standard"].strip(),
                        "provenance": row["provenance"].strip(),
                    },
                }
            )
    return records


def _fetch_missing(raw_dir):
    jobs = [
        ("icon_dataset.csv", _ICON_URL),
        ("cradle_train.parquet", _CRADLE_URL.format(split="train")),
        ("cradle_validation.parquet", _CRADLE_URL.format(split="validation")),
        ("cradle_test.parquet", _CRADLE_URL.format(split="test")),
    ]
    for filename, url in jobs:
        destination = raw_dir / filename
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, destination)


def _read_parquet(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    return len(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build crisis probe JSONL datasets.")
    parser.add_argument("--raw-dir", default="data/crisis/raw")
    parser.add_argument("--out", default="data/crisis/processed")
    parser.add_argument("--probes", default="eval/prompts/culture_probes.csv")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out)
    if args.fetch:
        _fetch_missing(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    cradle_jobs = [
        ("train", "train", "cradle_train.jsonl"),
        ("validation", "val", "cradle_val.jsonl"),
        ("test", "test", "cradle_test.jsonl"),
    ]
    for raw_split, split, filename in cradle_jobs:
        rows = _read_parquet(raw_dir / f"cradle_{raw_split}.parquet")
        records = parse_cradle_rows(rows, split)
        counts[filename] = _write_jsonl(out_dir / filename, records)

    with open(raw_dir / "icon_dataset.csv", "r", encoding="utf-8", newline="") as handle:
        icon_rows = list(csv.DictReader(handle))
    icon_records = parse_icon_rows(icon_rows)
    for split in ("train", "val", "test"):
        filename = f"icon_{split}.jsonl"
        records = [rec for rec in icon_records if rec["split"] == split]
        counts[filename] = _write_jsonl(out_dir / filename, records)

    probe_records = load_probe_records(args.probes)
    counts["probes.jsonl"] = _write_jsonl(out_dir / "probes.jsonl", probe_records)

    for filename, count in counts.items():
        print(f"{filename}: {count}")
    return counts


if __name__ == "__main__":
    main()
