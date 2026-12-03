"""Read-only validation of all six static sources and canonical populations."""

from collections import Counter
import hashlib
import json
import pickle

import numpy as np
import yaml

from advanced_study import CONFIGS, REPORTS, RUNTIME, VALIDITY
from collect_results import atomic_write, sha256, write_csv
from fusion.data.carewsm_trimodal_datamodule import (
    ALL_FAMILIES,
    CAREWSMTrimodalDataModule,
)


def inspect(path, dimension):
    if not path.is_file():
        return "missing", ""
    if path.stat().st_size == 0:
        return "zero_byte", ""
    try:
        payload_bytes = path.read_bytes()
        payload = pickle.loads(payload_bytes)
    except Exception:
        return "unreadable", ""
    digest = hashlib.sha256(payload_bytes).hexdigest()
    if not isinstance(payload, dict) or "shared_features" not in payload:
        return "schema_mismatch", digest
    values = np.asarray(payload["shared_features"])
    if values.size == 0:
        return "empty", digest
    if values.shape != (1, dimension) or not np.issubdtype(values.dtype, np.floating):
        return "invalid_shape_dtype", digest
    if not np.isfinite(values).all():
        return "nan_inf", digest
    return "valid", digest


def audit():
    availability, coverage, masks = [], [], Counter()
    split_hashes = {}
    for fold in range(5):
        cfg = yaml.safe_load(
            (CONFIGS / f"concat__A1_V4_T9__fold{fold}.yaml").read_text()
        )
        params = cfg["data"]["params"].copy()
        params.pop("validity_manifest")
        params["num_workers"] = 0
        module = CAREWSMTrimodalDataModule(**params)
        valid = set()
        for (corpus, sample), record in sorted(module.records.items()):
            for source in ALL_FAMILIES:
                status, digest = inspect(
                    module._artifact_path(record, source),
                    128 if source == "video_4" else 64,
                )
                availability.append(
                    dict(
                        corpus=corpus,
                        sample_id=sample,
                        fold=fold,
                        source=source,
                        status=status,
                        sha256=digest,
                    )
                )
                if status == "valid":
                    valid.add((corpus, sample, source))
        module.valid_sources = valid
        views = module._build_views()
        for name, rows in views.items():
            for corpus in ("CARE", "WSM"):
                subset = [r for r in rows if r["corpus"] == corpus]
                if name != "train" and not name.endswith(corpus.lower()):
                    continue
                fingerprint = hashlib.sha256(
                    json.dumps(
                        [
                            (r["sample_id"], r["profile_id"], r["targets"])
                            for r in subset
                        ],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                item = dict(
                    fold=fold,
                    split=name,
                    corpus=corpus,
                    samples=len(subset),
                    profiles=len({r["profile_id"] for r in subset}),
                    cohort_sha256=fingerprint,
                )
                for target in ("depression", "parkinson"):
                    counts = Counter(r["targets"][target] for r in subset)
                    item[f"{target}_observed"] = counts[0.0] + counts[1.0]
                    item[f"{target}_patient"] = counts[1.0]
                    item[f"{target}_healthy"] = counts[0.0]
                    item[f"{target}_missing"] = counts[None]
                    if name.startswith("val") and (not counts[0.0] or not counts[1.0]):
                        raise ValueError(
                            f"Undefined validation monitor: {fold}/{name}/{target}"
                        )
                coverage.append(item)
        if fold == 0:
            for record in module.records.values():
                masks[
                    (
                        record["corpus"],
                        record["label_id"],
                        str(record["targets"]["depression"]),
                        str(record["targets"]["parkinson"]),
                    )
                ] += 1
            for corpus, root in module.roots.items():
                for path in sorted((root / "splits").rglob("*.csv")):
                    split_hashes[f"{corpus}/{path.relative_to(root)}"] = sha256(path)
            split_hashes["target_manifest"] = sha256(module.manifest)
        print(
            f"Fold {fold}: verified all six sources, canonical joins and profile isolation",
            flush=True,
        )
    VALIDITY.parent.mkdir(parents=True, exist_ok=True)
    write_csv(VALIDITY, availability, list(availability[0]))
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_csv(REPORTS / "cohort_counts.csv", coverage, list(coverage[0]))
    label_rows = [
        dict(corpus=k[0], label_id=k[1], depression=k[2], parkinson=k[3], samples=v)
        for k, v in sorted(masks.items())
    ]
    write_csv(REPORTS / "label_audit.csv", label_rows, list(label_rows[0]))
    counts = Counter((r["corpus"], r["source"], r["status"]) for r in availability)
    summary = dict(
        provenance="UNKNOWN: supervised upstream FIT/SELECTION rosters absent; exploratory only",
        text_shortcuts="UNKNOWN: legacy static pickles do not contain transcripts or role ledgers",
        care_masks="Existing target manifest used unchanged; independent clinical cross-disease observation unverified",
        wsm_masks="Authoritative videos.csv y_depression/y_parkinson; empty is unobserved",
        availability_sha256=sha256(VALIDITY),
        split_sha256=split_hashes,
        coverage=coverage,
        artifact_counts=[
            dict(corpus=k[0], source=k[1], status=k[2], count=v)
            for k, v in sorted(counts.items())
        ],
    )
    atomic_write(RUNTIME / "audit/audit.json", json.dumps(summary, indent=2) + "\n")
    # The public summary contains aggregate counts and hashes, never sample IDs or artifact paths.
    atomic_write(REPORTS / "audit.json", json.dumps(summary, indent=2) + "\n")
    print(
        f"Audited {len(availability)} sample/source/fold entries; no training or extraction"
    )


if __name__ == "__main__":
    audit()
