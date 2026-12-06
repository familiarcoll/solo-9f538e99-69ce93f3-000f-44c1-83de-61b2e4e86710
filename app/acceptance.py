"""分类验收样例试算引擎（acceptance sampling for the booked classification head）.

质检员为 6 项特征分别填写允许的**离散读数**，并给出本轮最多试算的组合数
（``max_trials``）。引擎用「开跑时已入账的分类头」（booked head：当前检查点的
``W`` 与标签列序，**不含**暂扣中的候选步）枚举读数组合，为每个标签找一组实际
argmax 判中它的读数；多个标签 logit 并列时取列序最靠前的标签
（``numpy.argmax`` 即首个最大值）。

关键规则（与需求逐条对应）

* 组合空间按需懒枚举（``itertools.product`` + 分块 NumPy 评估），从不一次性展开
  全表；空间很大时只取需要的前若干块。
* 每个标签的三种结论：

  - ``hit`` 命中：找到读数组合，argmax 实算到该标签编号；
  - ``unreachable`` 不可达：允许组合已全部试完，没有任何组合判中它；
  - ``pending`` 待核：试算额度（``max_trials``）用尽，仍未找到且空间未枚举完。
* 新一轮可先重验上一轮的命中样例：读数仍在本轮允许范围内、且在当前已入账头上
  实算仍命中**原标签编号**才算覆盖（``reverified``）。每次复测本身也是一次分类
  实算，**同样占用额度**。检查点在样例生成后发生过变化（revision 推进或换版）时，
  旧样例标记为 stale，结果归属原版，当前版需重验。
* 引擎只读已入账检查点；试算过程中检查点即使变化，本轮结果仍绑定开跑时快照的
  ``revision`` / ``schema_version``（结果归原版）。
"""

from __future__ import annotations

import copy
import itertools
import math
import threading
import uuid
from typing import Any

import numpy as np

from .seed import now_iso
from .store import JsonCheckpointStore

FEATURE_COUNT = 6
CHUNK_SIZE = 2048
MAX_DOMAIN_SIZE = 50
MAX_TRIALS = 1_000_000
MAX_ROUNDS = 30


class AcceptanceError(Exception):
    """Expected validation failure mapped to a JSON 400 response."""

    code = "validation_error"
    status = 400

    def __init__(self, message: str, code: str | None = None, status: int | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status


# --------------------------------------------------------------------- parsing


def parse_domains(raw: Any, feature_names: list[str]) -> list[list[float]]:
    """Validate the six per-feature discrete-reading domains.

    Each entry may be a list of numbers, or a comma/space separated string.
    Values are de-duplicated while preserving ascending numeric order.
    """
    if not isinstance(raw, list):
        raise AcceptanceError("特征读数域必须是含 6 个列表的数组。")
    if len(raw) != FEATURE_COUNT:
        raise AcceptanceError(
            f"需要恰好 {FEATURE_COUNT} 个特征的离散读数域，实际收到 {len(raw)} 个。"
        )

    domains: list[list[float]] = []
    for index, entry in enumerate(raw):
        name = feature_names[index] if index < len(feature_names) else f"f{index + 1}"
        values: list[Any]
        if isinstance(entry, str):
            values = [part.strip() for part in entry.replace("，", ",").replace(" ", ",").split(",")]
            values = [part for part in values if part != ""]
        elif isinstance(entry, list):
            # A list may mix numeric elements and comma/space separated strings.
            values = []
            for element in entry:
                if isinstance(element, str):
                    parts = [
                        part.strip()
                        for part in element.replace("，", ",").replace(" ", ",").split(",")
                    ]
                    values.extend(part for part in parts if part != "")
                else:
                    values.append(element)
        else:
            raise AcceptanceError(f"特征「{name}」的读数域必须是列表或逗号分隔字符串。")

        if not values:
            raise AcceptanceError(f"特征「{name}」的允许读数不能为空：至少填写 1 个离散读数。")

        numbers: list[float] = []
        seen: set[float] = set()
        for raw_value in values:
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, str)):
                raise AcceptanceError(f"特征「{name}」存在非数值读数：{raw_value!r}。")
            try:
                number = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise AcceptanceError(
                    f"特征「{name}」的读数 {raw_value!r} 不是有效数字。"
                ) from exc
            if not math.isfinite(number):
                raise AcceptanceError(f"特征「{name}」的读数必须是有限数：{raw_value!r}。")
            if number not in seen:
                seen.add(number)
                numbers.append(number)

        numbers.sort()
        if len(numbers) > MAX_DOMAIN_SIZE:
            raise AcceptanceError(
                f"特征「{name}」的离散读数最多 {MAX_DOMAIN_SIZE} 个（当前 {len(numbers)} 个）。"
            )
        domains.append(numbers)
    return domains


def parse_budget(raw: Any) -> int:
    if isinstance(raw, bool):
        raise AcceptanceError("试算额度必须是正整数。")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not float(raw).is_integer():
            raise AcceptanceError("试算额度必须是正整数（不接受小数）。")
        budget = int(raw)
    else:
        try:
            budget = int(raw)
        except (TypeError, ValueError) as exc:
            raise AcceptanceError("本轮最多试算组合数必须是正整数。") from exc
    if budget <= 0:
        raise AcceptanceError("试算额度必须 ≥ 1（复测命中样例与枚举组合都会占用额度）。")
    if budget > MAX_TRIALS:
        raise AcceptanceError(f"试算额度上限为 {MAX_TRIALS:,}，请缩小读数域或分批试算。")
    return budget


# --------------------------------------------------------------------- engine


def classify_chunk(W: np.ndarray, combos: np.ndarray) -> np.ndarray:
    """Return the argmax label index for every row in ``combos``.

    ``combos`` has shape ``(b, D)``; the bias-one column is appended before the
    matmul.  ``np.argmax`` resolves ties toward the smallest column index, which
    is exactly "同分取列序靠前的标签".
    """
    batch = combos.shape[0]
    augmented = np.concatenate(
        [combos, np.ones((batch, 1), dtype=float)], axis=1
    )
    logits = augmented @ W
    return np.argmax(logits, axis=1)


def _space_size(domains: list[list[float]]) -> int:
    total = 1
    for domain in domains:
        total *= len(domain)
    return total


class AcceptanceService:
    """Owns the acceptance-round document and runs sampling against booked heads."""

    def __init__(self, studio, store: JsonCheckpointStore):
        self.studio = studio
        self.store = store
        self._lock = threading.RLock()
        doc = store.load()
        if doc is None:
            doc = {"format": "qc-acceptance/1", "round_seq": 0, "rounds": []}
            store.save(doc)
        doc.setdefault("format", "qc-acceptance/1")
        doc.setdefault("round_seq", len(doc.get("rounds", [])))
        doc.setdefault("rounds", [])
        self.doc: dict[str, Any] = doc

    # ------------------------------------------------------------------ views

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._decorate(copy_rounds=self.doc["rounds"])

    def _decorate(self, copy_rounds: list[dict[str, Any]]) -> dict[str, Any]:
        """Deep-copy rounds and annotate staleness against the live checkpoint."""
        current = self.studio.booked_head_snapshot()
        current_rev = int(current["revision"])
        current_schema = int(current["schema_version"])
        rounds = copy.deepcopy(copy_rounds)
        for round_doc in rounds:
            stale = (
                int(round_doc["head_revision"]) != current_rev
                or int(round_doc["head_schema_version"]) != current_schema
            )
            round_doc["stale"] = stale
            for label in round_doc["labels"]:
                sample = label.get("sample")
                if sample is not None:
                    sample["stale"] = stale
        return {
            "format": self.doc.get("format", "qc-acceptance/1"),
            "round_seq": int(self.doc.get("round_seq", 0)),
            "current_revision": current_rev,
            "current_schema_version": current_schema,
            "current_labels": [dict(item) for item in current["labels"]],
            "rounds": rounds,
        }

    # ------------------------------------------------------------- head access

    def _booked_head(self) -> dict[str, Any]:
        head = self.studio.booked_head_snapshot()
        if not head["labels"]:
            raise AcceptanceError("当前分类头没有任何标签，无法生成验收样例。")
        return head

    # ------------------------------------------------------------- round logic

    def run_round(
        self,
        domains_raw: Any,
        max_trials_raw: Any,
        reverify: Any = True,
    ) -> dict[str, Any]:
        domains = parse_domains(domains_raw, self.studio.state["feature_names"])
        budget = parse_budget(max_trials_raw)
        do_reverify = bool(reverify) if reverify is not None else True

        with self._lock:
            # Snapshot the BOOKED head at run start.  A staged training candidate
            # is deliberately excluded; later checkpoint changes cannot rewrite
            # this round — its results stay bound to this snapshot (结果归原版).
            head = self._booked_head()
            W = np.asarray(head["W"], dtype=float)
            labels = head["labels"]
            k_classes = len(labels)
            label_ids = [label["id"] for label in labels]
            current_index_by_id = {label_id: i for i, label_id in enumerate(label_ids)}

            space_size = _space_size(domains)
            trials_used = 0
            labels_out: list[dict[str, Any]] = [
                {
                    "label_id": label["id"],
                    "label_name": label["name"],
                    "column_index": index,
                    "status": "pending",
                    "sample": None,
                    "checked_combinations": 0,
                }
                for index, label in enumerate(labels)
            ]
            hit_columns: set[int] = set()
            recheck_stats = {"attempted": 0, "covered": 0, "out_of_domain": 0, "mismatch": 0}

            # 1) Re-verify previous round's hit samples first — each evaluation
            #    costs one trial, including misses (复测也占额度).
            previous = self.doc["rounds"][0] if self.doc["rounds"] else None
            recheck_records: list[dict[str, Any]] = []
            if do_reverify and previous is not None:
                for prev_label in previous["labels"]:
                    prev_sample = prev_label.get("sample")
                    if prev_sample is None or prev_sample.get("source") != "enumeration":
                        continue
                    label_id = prev_label["label_id"]
                    record: dict[str, Any] = {
                        "label_id": label_id,
                        "label_name": prev_label["label_name"],
                        "readings": list(prev_sample["readings"]),
                        "in_domain": self._in_domain(prev_sample["readings"], domains),
                        "covered": False,
                        "hit_index": None,
                        "charged": False,
                        "reason": "",
                    }
                    if not record["in_domain"]:
                        recheck_stats["out_of_domain"] += 1
                        record["reason"] = "读数超出本轮允许范围，未复测"
                        recheck_records.append(record)
                        continue
                    target_index = current_index_by_id.get(label_id)
                    if target_index is None:
                        # The label was removed by a head migration: nothing in
                        # the current head can cover its stable id any more.
                        record["reason"] = "标签已在换版中删除，无法覆盖"
                        recheck_records.append(record)
                        continue
                    if trials_used >= budget:
                        record["reason"] = "额度已用尽，未复测"
                        recheck_records.append(record)
                        continue
                    combo = np.asarray([prev_sample["readings"]], dtype=float)
                    hit_index = int(classify_chunk(W, combo)[0])
                    trials_used += 1
                    record["charged"] = True
                    record["hit_index"] = hit_index
                    recheck_stats["attempted"] += 1
                    if hit_index == target_index:
                        record["covered"] = True
                        recheck_stats["covered"] += 1
                        hit_columns.add(target_index)
                        labels_out[target_index]["status"] = "hit"
                        labels_out[target_index]["sample"] = {
                            "source": "reverify",
                            "readings": list(prev_sample["readings"]),
                            "hit_label_id": label_id,
                            "hit_label_name": prev_label["label_name"],
                            "hit_column_index": hit_index,
                            "from_round_id": previous["round_id"],
                            "stale": False,
                        }
                        labels_out[target_index]["checked_combinations"] = 1
                    else:
                        recheck_stats["mismatch"] += 1
                        record["reason"] = (
                            f"当前头实算命中列 {hit_index}（{label_ids[hit_index]}），"
                            f"未命中原标签 {label_id}"
                        )
                    recheck_records.append(record)

            # 2) Lazy enumeration of the Cartesian product, chunk by chunk.
            #    itertools.product is a generator: the full table is never built.
            enumerated = 0
            product = itertools.product(*domains)

            def fill_chunk() -> list[tuple]:
                chunk: list[tuple] = []
                for combo in product:
                    chunk.append(combo)
                    if len(chunk) >= CHUNK_SIZE:
                        break
                return chunk

            while len(hit_columns) < k_classes and trials_used < budget:
                chunk = fill_chunk()
                if not chunk:
                    break
                take = min(len(chunk), budget - trials_used)
                chunk = chunk[:take]
                combo_array = np.asarray(chunk, dtype=float)
                hit_indices = classify_chunk(W, combo_array)
                charged = len(chunk)
                trials_used += charged
                enumerated += charged

                for row_offset, hit_index in enumerate(hit_indices):
                    hit_index = int(hit_index)
                    if hit_index not in hit_columns:
                        hit_columns.add(hit_index)
                        readings = [float(value) for value in combo_array[row_offset].tolist()]
                        labels_out[hit_index]["status"] = "hit"
                        labels_out[hit_index]["sample"] = {
                            "source": "enumeration",
                            "readings": readings,
                            "hit_label_id": label_ids[hit_index],
                            "hit_label_name": labels[hit_index]["name"],
                            "hit_column_index": hit_index,
                            "from_round_id": None,
                            "stale": False,
                        }
                        labels_out[hit_index]["checked_combinations"] = (
                            enumerated - charged + row_offset + 1
                        )

            # The space is fully covered only if every combination was evaluated.
            exhausted = enumerated >= space_size

            for index, label_out in enumerate(labels_out):
                if label_out["status"] == "hit":
                    continue
                label_out["status"] = "unreachable" if exhausted else "pending"

            if len(hit_columns) == k_classes:
                stop_reason = "all_labels_hit"
            elif exhausted:
                stop_reason = "space_exhausted"
            else:
                stop_reason = "budget_exhausted"

            self.doc["round_seq"] = int(self.doc.get("round_seq", 0)) + 1
            round_id = f"run-{self.doc['round_seq']:04d}-{uuid.uuid4().hex[:6]}"
            round_doc = {
                "round_id": round_id,
                "round_seq": self.doc["round_seq"],
                "created_at": now_iso(),
                "domains": [list(domain) for domain in domains],
                "max_trials": budget,
                "trials_used": trials_used,
                "space_size": space_size,
                "enumerated_combinations": enumerated,
                "stop_reason": stop_reason,
                "head_revision": int(head["revision"]),
                "head_schema_version": int(head["schema_version"]),
                "head_label_ids": list(label_ids),
                "reverify_requested": do_reverify,
                "recheck": {
                    "stats": recheck_stats,
                    "records": recheck_records,
                    "previous_round_id": previous["round_id"] if previous else None,
                },
                "labels": labels_out,
                "summary": {
                    "hit": sum(1 for item in labels_out if item["status"] == "hit"),
                    "unreachable": sum(1 for item in labels_out if item["status"] == "unreachable"),
                    "pending": sum(1 for item in labels_out if item["status"] == "pending"),
                },
            }
            self.doc["rounds"].insert(0, round_doc)
            if len(self.doc["rounds"]) > MAX_ROUNDS:
                del self.doc["rounds"][MAX_ROUNDS:]
            self.store.save(self.doc)

            self._event(
                "acceptance-round",
                {
                    "round_id": round_id,
                    "trials_used": trials_used,
                    "max_trials": budget,
                    "space_size": space_size,
                    "stop_reason": stop_reason,
                    **round_doc["summary"],
                    "head_revision": round_doc["head_revision"],
                    "head_schema_version": round_doc["head_schema_version"],
                },
            )
            return self.snapshot()

    def clear(self) -> dict[str, Any]:
        with self._lock:
            self.doc["rounds"] = []
            self.store.save(self.doc)
            self._event("acceptance-cleared", {"remaining_rounds": 0})
            return self.snapshot()

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _in_domain(readings: list[float], domains: list[list[float]]) -> bool:
        if len(readings) != len(domains):
            return False
        for value, domain in zip(readings, domains):
            if float(value) not in set(domain):
                return False
        return True

    def _event(self, event_type: str, detail: dict[str, Any]) -> None:
        # Acceptance events are recorded in the studio activity log so operators
        # see them alongside training/migration events, but never mutate W/M.
        self.studio.record_event(event_type, detail)
