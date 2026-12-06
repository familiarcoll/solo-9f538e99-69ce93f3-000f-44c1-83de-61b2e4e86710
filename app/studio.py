"""Domain state machine for the classification-head migration console.

State machine
-------------

* The **checkpoint** (``state["W"]`` / ``state["M"]`` / ``state["labels"]``) is
  the only live, committed model.  A training call computes one optimizer step
  against the committed checkpoint and stores the candidate in
  ``state["staged"]`` (暂扣).  The checkpoint is byte-for-byte untouched.
* While a staged step exists, label edits are submitted as a **migration
  request** (``state["migration_request"]``).  The head does NOT switch yet.
* Resolving the staged step:

  - ``commit_staged()`` posts the candidate W/M as the latest booked state
    (入账, ``revision += 1``, ``step += 1``).  If a migration request is
    queued it is applied immediately afterwards, inheriting from the
    just-booked W/M by stable label id.
  - ``discard_staged()`` drops the candidate; the checkpoint stays at its last
    booked values.  If a migration request is queued it is then applied to
    those values.
* Applying a migration rebuilds the columns of W and M in the new label
  order: kept stable ids copy their latest booked column, new labels get
  all-zero columns in both W and M, deleted ids are dropped.
* Every form carries ``base_revision`` / ``base_schema_version``.  A form
  whose token does not match the current checkpoint is rejected with HTTP 409
  ``stale_form`` and mutates nothing ("换版后拒收旧训练表单，当前检查点保持原值").
"""

from __future__ import annotations

import copy
import math
import threading
import uuid
from typing import Any

import numpy as np

from .classifier import momentum_step
from .seed import build_initial_state, now_iso
from .store import JsonCheckpointStore

MAX_BATCH = 64
MAX_LABELS = 32
MAX_NAME_LEN = 24
MAX_EVENTS = 200


class StudioError(Exception):
    """Base class for expected API errors mapped to JSON responses."""

    code = "studio_error"
    status = 400

    def __init__(self, message: str = "", code: str | None = None, status: int | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status


class ValidationError(StudioError):
    code = "validation_error"
    status = 400


class StaleFormError(StudioError):
    """The submitted form is based on an older checkpoint/head version."""

    code = "stale_form"
    status = 409


class ConflictError(StudioError):
    code = "conflict"
    status = 409


class Studio:
    def __init__(self, store: JsonCheckpointStore):
        self.store = store
        self._lock = threading.RLock()
        state = store.load()
        if state is None:
            state = build_initial_state()
            store.save(state)
        self.state: dict[str, Any] = state

    # ------------------------------------------------------------------ views

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe deep copy of the current state."""
        with self._lock:
            return copy.deepcopy(self.state)

    def booked_head_snapshot(self) -> dict[str, Any]:
        """Return the BOOKED head (latest committed W/M), never a staged candidate.

        The acceptance sampler runs against this snapshot so a staged training
        step cannot influence trial results, and the result stays attributable
        to one concrete checkpoint revision / head schema version.
        """
        with self._lock:
            return {
                "revision": int(self.state["revision"]),
                "schema_version": int(self.state["schema_version"]),
                "labels": copy.deepcopy(self.state["labels"]),
                "W": copy.deepcopy(self.state["W"]),
            }

    def record_event(self, event_type: str, detail: dict[str, Any]) -> None:
        """Append an activity-log entry and persist it (used by the acceptance tool)."""
        with self._lock:
            self._event(self.state, event_type, detail)
            self.store.save(self.state)

    # ----------------------------------------------------------------- events

    def _event(self, state: dict[str, Any], event_type: str, detail: dict[str, Any]) -> None:
        state["event_seq"] = int(state.get("event_seq", len(state.get("events", [])))) + 1
        state.setdefault("events", []).append(
            {"seq": state["event_seq"], "at": now_iso(), "type": event_type, "detail": detail}
        )
        if len(state["events"]) > MAX_EVENTS:
            del state["events"][:-MAX_EVENTS]

    # ------------------------------------------------------------- versioning

    @staticmethod
    def _coerce_token(value: Any, field: str) -> int:
        if value is None:
            raise ValidationError(f"表单缺少 {field} 版本令牌，请刷新页面后重试。")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{field} 版本令牌无效。") from exc

    def _check_token(
        self, state: dict[str, Any], base_revision: Any, base_schema_version: Any
    ) -> None:
        revision = self._coerce_token(base_revision, "base_revision")
        current_revision = int(state["revision"])
        if revision != current_revision:
            schema_msg = ""
            if base_schema_version is not None:
                old_schema = self._coerce_token(base_schema_version, "base_schema_version")
                current_schema = int(state["schema_version"])
                if old_schema != current_schema:
                    schema_msg = (
                        f"分类头已换版（标签头 v{old_schema} → v{current_schema}）；"
                    )
            raise StaleFormError(
                f"{schema_msg}旧表单基于检查点 revision={revision}，"
                f"当前为 revision={current_revision}，已拒收且当前检查点保持原值。请刷新页面。"
            )
        if base_schema_version is not None:
            schema = self._coerce_token(base_schema_version, "base_schema_version")
            if schema != int(state["schema_version"]):
                raise StaleFormError(
                    f"分类头已换版（标签头 v{schema} → v{state['schema_version']}），"
                    "旧训练表单已拒收，当前检查点保持原值。请刷新页面。"
                )

    # ----------------------------------------------------------------- train

    def train(
        self,
        base_revision: Any,
        base_schema_version: Any,
        features: Any,
        label_ids: Any,
        lr: Any = None,
        momentum: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            state = self.state
            self._check_token(state, base_revision, base_schema_version)

            if state.get("staged") is not None:
                raise ConflictError(
                    "已有暂扣的实训结果：请先【提交入账】或【丢弃】该步骤，再开始新的一步。",
                    code="staged_exists",
                )

            feature_count = len(state["feature_names"])
            x_values = self._validate_batch(features, feature_count, label_ids, state)

            optimizer = state.get("optimizer", {})
            lr_value = float(lr) if lr is not None else float(optimizer.get("lr", 0.1))
            mu_value = (
                float(momentum) if momentum is not None else float(optimizer.get("momentum", 0.9))
            )
            if not math.isfinite(lr_value) or not (0.0 < lr_value <= 10.0):
                raise ValidationError("学习率必须是 (0, 10] 内的有限数。")
            if not math.isfinite(mu_value) or not (0.0 <= mu_value < 1.0):
                raise ValidationError("动量系数必须是 [0, 1) 内的有限数。")

            w_before = np.asarray(state["W"], dtype=float)
            m_before = np.asarray(state["M"], dtype=float)
            label_index = {label["id"]: i for i, label in enumerate(state["labels"])}
            y_index = np.asarray([label_index[lid] for lid in label_ids], dtype=int)

            result = momentum_step(
                w_before, m_before, np.asarray(x_values, dtype=float), y_index, lr_value, mu_value
            )

            staged = {
                "id": "stg-" + uuid.uuid4().hex[:8],
                "created_at": now_iso(),
                "base_revision": int(state["revision"]),
                "base_schema_version": int(state["schema_version"]),
                "base_label_ids": [label["id"] for label in state["labels"]],
                "batch": {"features": x_values, "label_ids": list(label_ids)},
                "batch_size": len(x_values),
                "lr": lr_value,
                "momentum": mu_value,
                "W_before": w_before.tolist(),
                "M_before": m_before.tolist(),
                "W_after": result["W"].tolist(),
                "M_after": result["M"].tolist(),
                "metrics_before": {
                    "loss": result["loss_before"],
                    "accuracy": result["accuracy_before"],
                },
                "metrics_after": {
                    "loss": result["loss_after"],
                    "accuracy": result["accuracy_after"],
                },
                "grad_norm": result["grad_norm"],
                "momentum_norm": result["momentum_norm"],
            }
            state["staged"] = staged
            self._event(
                state,
                "train-staged",
                {
                    "staged_id": staged["id"],
                    "batch_size": staged["batch_size"],
                    "lr": lr_value,
                    "momentum": mu_value,
                    "loss_before": round(result["loss_before"], 6),
                    "loss_after": round(result["loss_after"], 6),
                    "accuracy_before": round(result["accuracy_before"], 4),
                    "accuracy_after": round(result["accuracy_after"], 4),
                    "grad_norm": round(result["grad_norm"], 6),
                },
            )
            self.store.save(state)
            return self.snapshot()

    @staticmethod
    def _validate_batch(
        features: Any, feature_count: int, label_ids: Any, state: dict[str, Any]
    ) -> list[list[float]]:
        if not isinstance(features, list) or not features:
            raise ValidationError("小批样本不能为空：至少提供 1 条样本。")
        if len(features) > MAX_BATCH:
            raise ValidationError(f"单批最多 {MAX_BATCH} 条样本。")
        if not isinstance(label_ids, list) or len(label_ids) != len(features):
            raise ValidationError("label_ids 必须与 features 等长，逐条给出带标签编号。")

        known_ids = {label["id"] for label in state["labels"]}
        x_values: list[list[float]] = []
        for row_index, row in enumerate(features):
            if not isinstance(row, list) or len(row) != feature_count:
                raise ValidationError(
                    f"第 {row_index + 1} 条样本需要恰好 {feature_count} 个特征数值。"
                )
            numeric_row: list[float] = []
            for value in row:
                # bool is a subclass of int but is not a meaningful feature.
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValidationError(f"第 {row_index + 1} 条样本存在非数值特征。")
                number = float(value)
                if not math.isfinite(number):
                    raise ValidationError(f"第 {row_index + 1} 条样本的特征必须是有限数。")
                numeric_row.append(number)
            x_values.append(numeric_row)

        for position, label_id in enumerate(label_ids):
            if not isinstance(label_id, str) or label_id not in known_ids:
                raise ValidationError(
                    f"第 {position + 1} 条样本的标签编号 {label_id!r} 不属于当前标签头；"
                    "若页面经历过换版，请刷新后使用新编号。"
                )
        return x_values

    # -------------------------------------------------------- staged resolution

    def commit_staged(self) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            state = self.state
            staged = state.get("staged")
            if not staged:
                raise ConflictError("当前没有暂扣的实训结果可提交。", code="no_staged")

            # The candidate is computed from the booked W/M and the checkpoint
            # has not moved while the step was staged, so posting it is exact.
            state["W"] = staged["W_after"]
            state["M"] = staged["M_after"]
            state["step"] = int(state.get("step", 0)) + 1
            state["revision"] += 1
            self._event(
                state,
                "train-committed",
                {
                    "staged_id": staged["id"],
                    "step": state["step"],
                    "revision": state["revision"],
                    "batch_size": staged["batch_size"],
                    "loss_after": round(staged["metrics_after"]["loss"], 6),
                    "accuracy_after": round(staged["metrics_after"]["accuracy"], 4),
                },
            )
            state["staged"] = None

            migration_summary = None
            request = state.get("migration_request")
            if request is not None:
                migration_summary = self._apply_migration_locked(
                    state,
                    request["target_labels"],
                    reason="after-commit",
                )
                state["migration_request"] = None
                self._event(
                    state,
                    "migration-switched",
                    {"trigger": "staged-commit", "migration": migration_summary},
                )

            self.store.save(state)
            action = {
                "committed": True,
                "discarded": False,
                "staged_id": staged["id"],
                "migrated": migration_summary is not None,
                "migration": migration_summary,
            }
            return self.snapshot(), action

    def discard_staged(self) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            state = self.state
            staged = state.get("staged")
            if not staged:
                raise ConflictError("当前没有暂扣的实训结果可丢弃。", code="no_staged")

            self._event(
                state,
                "train-discarded",
                {
                    "staged_id": staged["id"],
                    "batch_size": staged["batch_size"],
                    "loss_before": round(staged["metrics_before"]["loss"], 6),
                    "loss_after_candidate": round(staged["metrics_after"]["loss"], 6),
                    "note": "候选 W/M 未入账，检查点保持原值",
                },
            )
            state["staged"] = None

            migration_summary = None
            request = state.get("migration_request")
            if request is not None:
                # The queued switch now applies to the last BOOKED checkpoint
                # (the discarded candidate never reached W/M).
                migration_summary = self._apply_migration_locked(
                    state,
                    request["target_labels"],
                    reason="after-discard",
                )
                state["migration_request"] = None
                self._event(
                    state,
                    "migration-switched",
                    {"trigger": "staged-discard", "migration": migration_summary},
                )

            self.store.save(state)
            action = {
                "committed": False,
                "discarded": True,
                "staged_id": staged["id"],
                "migrated": migration_summary is not None,
                "migration": migration_summary,
            }
            return self.snapshot(), action

    # ------------------------------------------------------------- migration

    def submit_migration(
        self,
        base_revision: Any,
        base_schema_version: Any,
        target_labels: Any,
        note: Any = "",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            state = self.state
            self._check_token(state, base_revision, base_schema_version)
            target = self._normalize_target(state, target_labels)

            request = {
                "id": "mig-" + uuid.uuid4().hex[:8],
                "requested_at": now_iso(),
                "base_revision": int(state["revision"]),
                "base_schema_version": int(state["schema_version"]),
                "target_labels": target,
                "note": str(note or "")[:200],
            }

            if state.get("staged") is not None:
                replaced = state.get("migration_request") is not None
                state["migration_request"] = request
                self._event(
                    state,
                    "migration-request-updated" if replaced else "migration-queued",
                    {
                        "request_id": request["id"],
                        "target_count": len(target),
                        "staged_id": state["staged"]["id"],
                        "note": "迁移申请已暂扣，等待实训步骤提交或丢弃后切换",
                    },
                )
                self.store.save(state)
                return self.snapshot(), {
                    "applied": False,
                    "queued": True,
                    "request": copy.deepcopy(request),
                }

            summary = self._apply_migration_locked(state, target, reason="immediate")
            state["migration_request"] = None
            self._event(
                state,
                "migration-applied-immediate",
                {"migration": summary},
            )
            self.store.save(state)
            return self.snapshot(), {
                "applied": True,
                "queued": False,
                "migration": summary,
            }

    def cancel_migration_request(self) -> dict[str, Any]:
        with self._lock:
            state = self.state
            request = state.get("migration_request")
            if not request:
                raise ConflictError("当前没有排队中的迁移申请。", code="no_migration_request")
            state["migration_request"] = None
            self._event(
                state,
                "migration-cancelled",
                {"request_id": request.get("id"), "target_count": len(request.get("target_labels", []))},
            )
            self.store.save(state)
            return self.snapshot()

    @staticmethod
    def _normalize_target(state: dict[str, Any], target_labels: Any) -> list[dict[str, str | None]]:
        if not isinstance(target_labels, list) or not target_labels:
            raise ValidationError("标签目标列表不能为空：至少保留 1 个标签。")
        if len(target_labels) > MAX_LABELS:
            raise ValidationError(f"标签数量最多 {MAX_LABELS} 个。")

        current_ids = {label["id"] for label in state["labels"]}
        normalized: list[dict[str, str | None]] = []
        seen_ids: set[str] = set()
        seen_names: set[str] = set()

        for position, item in enumerate(target_labels):
            if not isinstance(item, dict):
                raise ValidationError(f"第 {position + 1} 个标签必须是 {{id, name}} 对象。")
            raw_name = item.get("name")
            name = str(raw_name).strip() if raw_name is not None else ""
            if not name:
                raise ValidationError(f"第 {position + 1} 个标签的名称不能为空。")
            if len(name) > MAX_NAME_LEN:
                raise ValidationError(f"标签名称最长 {MAX_NAME_LEN} 个字符：{name!r}")
            if name in seen_names:
                raise ValidationError(f"标签名称重复：{name!r}（名称需唯一）。")
            seen_names.add(name)

            raw_id = item.get("id")
            if raw_id is None or raw_id == "":
                normalized.append({"id": None, "name": name})
                continue

            label_id = str(raw_id)
            if label_id not in current_ids:
                raise ValidationError(
                    f"标签编号 {label_id!r} 不在当前标签头中；新增标签请留空 id。"
                )
            if label_id in seen_ids:
                raise ValidationError(f"标签编号 {label_id!r} 在目标列表中重复出现。")
            seen_ids.add(label_id)
            normalized.append({"id": label_id, "name": name})

        return normalized

    def _apply_migration_locked(
        self,
        state: dict[str, Any],
        target: list[dict[str, str | None]],
        reason: str,
    ) -> dict[str, Any]:
        """Switch the head to ``target`` in place; caller holds ``self._lock``."""
        old_labels = state["labels"]
        old_ids = [label["id"] for label in old_labels]
        old_position = {label_id: i for i, label_id in enumerate(old_ids)}

        w_old = np.asarray(state["W"], dtype=float)
        m_old = np.asarray(state["M"], dtype=float)
        rows = w_old.shape[0]
        if m_old.shape != w_old.shape:
            raise StudioError("检查点 W/M 形状不一致，拒绝迁移。")

        new_w_columns: list[np.ndarray] = []
        new_m_columns: list[np.ndarray] = []
        new_labels: list[dict[str, str]] = []
        kept: list[str] = []
        added: list[dict[str, str]] = []
        next_seq = int(state.get("next_label_seq", len(old_ids) + 1))

        for item in target:
            label_id = item.get("id")
            name = str(item["name"])
            if label_id is not None and label_id in old_position:
                source = old_position[label_id]
                # Stable-id inheritance: the column follows the label regardless
                # of reordering, and carries the LATEST BOOKED W and M.
                new_w_columns.append(w_old[:, source].copy())
                new_m_columns.append(m_old[:, source].copy())
                new_labels.append({"id": label_id, "name": name})
                kept.append(label_id)
            else:
                # Brand-new label: weights AND momentum start from zero.
                new_id = f"L{next_seq}"
                next_seq += 1
                new_w_columns.append(np.zeros(rows, dtype=float))
                new_m_columns.append(np.zeros(rows, dtype=float))
                new_labels.append({"id": new_id, "name": name})
                added.append({"id": new_id, "name": name})

        target_id_set = {item["id"] for item in target if item.get("id") is not None}
        removed = [
            {"id": label["id"], "name": label["name"]}
            for label in old_labels
            if label["id"] not in target_id_set
        ]

        w_new = (
            np.column_stack(new_w_columns)
            if new_w_columns
            else np.zeros((rows, 0), dtype=float)
        )
        m_new = (
            np.column_stack(new_m_columns)
            if new_m_columns
            else np.zeros((rows, 0), dtype=float)
        )

        order_changed = old_ids != [label["id"] for label in new_labels]

        state["labels"] = new_labels
        state["W"] = w_new.tolist()
        state["M"] = m_new.tolist()
        state["next_label_seq"] = next_seq
        state["schema_version"] = int(state["schema_version"]) + 1
        state["revision"] += 1

        return {
            "reason": reason,
            "schema_version": int(state["schema_version"]),
            "revision": int(state["revision"]),
            "order_changed": order_changed,
            "kept": kept,
            "added": added,
            "removed": removed,
            "target_order": [label["id"] for label in new_labels],
        }

    # ------------------------------------------------------------------ reset

    def reset(self) -> dict[str, Any]:
        with self._lock:
            fresh = build_initial_state()
            self.state = fresh
            self.store.save(fresh)
            return self.snapshot()
