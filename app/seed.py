"""Deterministic seed checkpoint for first boot and the reset action.

The seed gives the console a real, already-trained starting point: four defect
labels with stable ids ``L1..L4`` and three committed momentum steps on a
fixed synthetic batch.  Everything is derived from fixed seeds so verification
runs and demos are reproducible.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .classifier import momentum_step

FEATURE_NAMES = [
    "面积",
    "长宽比",
    "灰度均值",
    "边缘强度",
    "纹理粗糙度",
    "圆度",
]

INITIAL_LABELS = [
    ("L1", "划痕"),
    ("L2", "凹陷"),
    ("L3", "污渍"),
    ("L4", "裂纹"),
]

# Class prototype vectors in the six normalized feature dimensions.
_PROTOTYPES = np.array(
    [
        [0.82, 0.35, 0.55, 0.90, 0.78, 0.20],  # L1 划痕: elongated, strong edge/texture
        [0.45, 0.80, 0.42, 0.35, 0.30, 0.85],  # L2 凹陷: round, low edge
        [0.70, 0.55, 0.18, 0.25, 0.62, 0.45],  # L3 污渍: dark grey, mild texture
        [0.60, 0.92, 0.60, 0.95, 0.88, 0.15],  # L4 裂纹: very elongated + edge/texture
    ],
    dtype=float,
)

SEED_LR = 0.10
SEED_MOMENTUM = 0.90
SEED_STEPS = 12


def now_iso() -> str:
    """UTC timestamp with second precision, e.g. 2026-12-06T08:45:00+00:00."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _seed_batch(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    for class_idx in range(len(INITIAL_LABELS)):
        for _ in range(6):  # six samples per defect class -> batch of 24
            row = _PROTOTYPES[class_idx] + rng.normal(0.0, 0.06, size=len(FEATURE_NAMES))
            features.append(np.clip(row, 0.02, 0.98).tolist())
            labels.append(class_idx)
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=int)


def build_initial_state() -> dict:
    """Build the fresh checkpoint document (plain JSON-safe Python types)."""
    rng = np.random.default_rng(20261206)
    d_plus_1 = len(FEATURE_NAMES) + 1
    k = len(INITIAL_LABELS)

    w = rng.normal(0.0, 0.18, size=(d_plus_1, k))
    m = np.zeros_like(w)
    x, y = _seed_batch(rng)

    events: list[dict] = [
        {
            "seq": 1,
            "at": now_iso(),
            "type": "checkpoint-seeded",
            "detail": {
                "message": "确定性种子检查点初始化",
                "labels": [{"id": lid, "name": name} for lid, name in INITIAL_LABELS],
                "seed_steps": SEED_STEPS,
                "batch_size": int(x.shape[0]),
            },
        }
    ]

    for step_index in range(1, SEED_STEPS + 1):
        result = momentum_step(w, m, x, y, SEED_LR, SEED_MOMENTUM)
        w, m = result["W"], result["M"]
        events.append(
            {
                "seq": step_index + 1,
                "at": now_iso(),
                "type": "seed-train",
                "detail": {
                    "step": step_index,
                    "lr": SEED_LR,
                    "momentum": SEED_MOMENTUM,
                    "batch_size": int(x.shape[0]),
                    "loss_before": round(result["loss_before"], 6),
                    "loss_after": round(result["loss_after"], 6),
                    "accuracy_after": round(result["accuracy_after"], 4),
                },
            }
        )

    return {
        "format": "qc-head-migration/1",
        # revision: optimistic-concurrency token; bumped by committed mutations
        # (training commit, applied migration, reset). Staging a step does NOT
        # bump it because the live checkpoint value is untouched.
        "revision": 1,
        # schema_version: the classification-head version; bumped only when the
        # label set/order actually switches (migration applied).
        "schema_version": 1,
        "event_seq": len(events),
        "next_label_seq": len(INITIAL_LABELS) + 1,  # next new id is L5
        "feature_names": list(FEATURE_NAMES),
        "labels": [{"id": lid, "name": name} for lid, name in INITIAL_LABELS],
        "W": w.tolist(),
        "M": m.tolist(),
        "optimizer": {"lr": SEED_LR, "momentum": SEED_MOMENTUM},
        "step": SEED_STEPS,  # number of committed optimizer steps
        "staged": None,
        "migration_request": None,
        "events": events,
    }
