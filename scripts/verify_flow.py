#!/usr/bin/env python3
"""End-to-end verification for the QC classification-head migration console.

Runs entirely against the real HTTP service (spawning ``run.py`` by default on
an isolated temp checkpoint), and independently recomputes the NumPy SGD
momentum step to prove that migration inherits the exact latest-booked W/M
columns by stable label id.

Covered scenarios
-----------------
A. Train one staged step -> queue a reorder+add+delete migration -> COMMIT
   the staged step -> the queued head switch applies on the just-booked W/M.
B. Train one staged step -> queue migration -> DISCARD the step -> the switch
   applies on the last booked checkpoint (candidate never posted).
C. After a head version change, replay an old training / migration form with
   stale tokens -> HTTP 409 ``stale_form`` and the checkpoint document is
   byte-for-byte unchanged.  A second train while a stage is open -> 409.
D. Immediate migration (no staged step), queued migration cancel, validation
   errors, static assets and the rendered page.
E. Restart persistence: the checkpoint file is reloaded with the final state.

Usage:
    python scripts/verify_flow.py                 # spawn own server on :8011
    python scripts/verify_flow.py --base-url URL  # test an already running server
    python scripts/verify_flow.py --port 8012
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.classifier import momentum_step  # noqa: E402
from app.seed import SEED_STEPS as EXPECTED_SEED_STEPS  # noqa: E402


# ---------------------------------------------------------------- HTTP helpers


def http_request(base: str, method: str, path: str, body=None, timeout: int = 20):
    url = base.rstrip("/") + path
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else None), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = {"_raw": raw[:500]}
        return exc.code, payload, dict(exc.headers)


def get_json(base: str, path: str):
    status, payload, _ = http_request(base, "GET", path)
    return status, payload


def post_json(base: str, path: str, body):
    status, payload, _headers = http_request(base, "POST", path, body=body)
    return status, payload


def wait_health(base: str, timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    last_error = None
    while time.time() < deadline:
        try:
            status, payload = get_json(base, "/api/health")
            if status == 200 and payload and payload.get("ok"):
                return
            last_error = f"health status={status} payload={payload}"
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_error = str(exc)
        time.sleep(0.4)
    raise RuntimeError(f"server did not become healthy at {base}: {last_error}")


# ------------------------------------------------------------------ reporting


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def section(self, title: str) -> None:
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed += 1
            self.failures.append(name)
            print(f"  [FAIL] {name}" + (f"  -> {detail}" if detail else ""))

    def allclose_column(self, state_matrix, column, expected_array, tol=1e-10) -> bool:
        return bool(np.allclose(np.asarray(state_matrix)[:, column], expected_array, atol=tol))

    def zero_column(self, state_matrix, column) -> bool:
        return bool(np.all(np.asarray(state_matrix)[:, column] == 0.0))


# ------------------------------------------------------------------- server


class SpawnedServer:
    def __init__(self, port: int):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.tmpdir = tempfile.mkdtemp(prefix="qc-verify-")
        self.checkpoint = Path(self.tmpdir) / "checkpoint.json"
        self.log_path = Path(self.tmpdir) / "server.log"
        self.proc: subprocess.Popen | None = None
        self.log_handle = None

    def start(self) -> None:
        self.log_handle = self.log_path.open("ab")
        env = os.environ.copy()
        env["QC_PORT"] = str(self.port)
        env["QC_HOST"] = "127.0.0.1"
        env["QC_CHECKPOINT"] = str(self.checkpoint)
        env["QC_DATA_DIR"] = self.tmpdir
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "run.py")],
            cwd=str(ROOT),
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_health(self.base)
        except Exception:
            self.stop()
            raise RuntimeError(f"server boot failed; log tail:\n{self.log_path.read_text(errors='replace')[-3000:]}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None

    def restart(self) -> None:
        self.stop()
        self.start()


# ------------------------------------------------------------------ batches


BATCH_A_X = [
    [0.80, 0.34, 0.56, 0.91, 0.77, 0.21],
    [0.84, 0.38, 0.52, 0.88, 0.80, 0.18],
    [0.46, 0.79, 0.43, 0.36, 0.31, 0.84],
    [0.44, 0.82, 0.40, 0.33, 0.29, 0.87],
    [0.71, 0.54, 0.17, 0.24, 0.63, 0.46],
    [0.69, 0.57, 0.20, 0.27, 0.60, 0.44],
    [0.61, 0.93, 0.61, 0.96, 0.89, 0.16],
    [0.58, 0.90, 0.59, 0.94, 0.87, 0.14],
]
BATCH_A_Y = ["L1", "L1", "L2", "L2", "L3", "L3", "L4", "L4"]

BATCH_B_X = [
    [0.59, 0.91, 0.62, 0.97, 0.90, 0.17],
    [0.62, 0.94, 0.58, 0.93, 0.86, 0.12],
    [0.47, 0.78, 0.44, 0.34, 0.32, 0.86],
    [0.43, 0.81, 0.41, 0.37, 0.28, 0.83],
    [0.81, 0.36, 0.54, 0.89, 0.79, 0.19],
    [0.79, 0.33, 0.57, 0.92, 0.76, 0.22],
    [0.72, 0.56, 0.19, 0.26, 0.61, 0.47],
    [0.68, 0.53, 0.16, 0.23, 0.64, 0.43],
]
BATCH_B_Y = ["L4", "L4", "L2", "L2", "L1", "L1", "L3", "L3"]

BATCH_C_X = BATCH_B_X[:4]
BATCH_C_Y = BATCH_B_Y[:4]

LR_A, MU_A = 0.08, 0.90
LR_B, MU_B = 0.07, 0.85


# ------------------------------------------------------------------- tests


def test_static_and_boot(base: str, rep: Report) -> None:
    rep.section("0. 页面与静态资源 / 初始检查点")
    with urllib.request.urlopen(base + "/", timeout=10) as resp:
        html = resp.read().decode("utf-8")
        rep.check("GET / 返回 200", resp.status == 200)
    rep.check("页面标题与核心文案存在", "缺陷分类头迁移控制台" in html and "boot-state" in html)
    for asset in ("/static/app.js", "/static/styles.css"):
        with urllib.request.urlopen(base + asset, timeout=10) as resp:
            rep.check(f"静态资源 {asset} -> 200", resp.status == 200)

    status, payload = get_json(base, "/api/health")
    rep.check("GET /api/health ok", status == 200 and payload.get("ok") is True)

    status, payload = get_json(base, "/api/state")
    s = payload["state"]
    ids = [l["id"] for l in s["labels"]]
    rep.check("初始标签为 L1..L4 且名称正确", ids == ["L1", "L2", "L3", "L4"], str(ids))
    rep.check("W/M 形状为 (7, 4)（6 特征 + 偏置）",
              len(s["W"]) == 7 and all(len(row) == 4 for row in s["W"])
              and len(s["M"]) == 7 and all(len(row) == 4 for row in s["M"]),
              f"W={len(s['W'])}x{len(s['W'][0])}")
    rep.check(f"初始 revision=1 / schema_version=1 / 已入账 {EXPECTED_SEED_STEPS} 步种子训练",
              s["revision"] == 1 and s["schema_version"] == 1 and s["step"] == EXPECTED_SEED_STEPS,
              f"rev={s['revision']} schema={s['schema_version']} step={s['step']}")
    rep.check("种子动量 M 非零（已有训练成果可继承）",
              float(np.abs(np.asarray(s["M"])).max()) > 0.0,
              f"max|M|={float(np.abs(np.asarray(s['M'])).max())}")


def scenario_commit_then_migrate(base: str, rep: Report) -> None:
    rep.section("A. 实训暂扣 → 申请迁移排队 → 【提交】暂扣步 → 自动按编号换版继承")
    _, payload = post_json(base, "/api/reset", {})
    s0 = payload["state"]
    r0, sv0 = s0["revision"], s0["schema_version"]
    w0 = np.asarray(s0["W"], dtype=float)
    m0 = np.asarray(s0["M"], dtype=float)
    old_pos = {l["id"]: i for i, l in enumerate(s0["labels"])}

    status, payload = post_json(base, "/api/train", {
        "base_revision": r0, "base_schema_version": sv0,
        "features": BATCH_A_X, "label_ids": BATCH_A_Y,
        "lr": LR_A, "momentum": MU_A,
    })
    rep.check("A1 训练一步返回 200", status == 200 and payload.get("ok") is True,
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:300]}")
    s1 = payload["state"]
    rep.check("A2 训练结果进入 staged 暂扣区", s1["staged"] is not None and s1["staged"]["batch_size"] == 8)
    rep.check("A3 暂扣期间检查点 W 保持原值", s1["W"] == s0["W"])
    rep.check("A4 暂扣期间检查点 M 保持原值", s1["M"] == s0["M"])
    rep.check("A5 暂扣不推进 revision", s1["revision"] == r0)

    # Independent recomputation of the exact one-step candidate.
    y_idx = np.asarray([old_pos[y] for y in BATCH_A_Y], dtype=int)
    expected = momentum_step(w0, m0, np.asarray(BATCH_A_X, dtype=float), y_idx, LR_A, MU_A)
    w_exp, m_exp = expected["W"], expected["M"]
    rep.check("A6 候选损失确实下降（实训有效）",
              expected["loss_after"] < expected["loss_before"],
              f"{expected['loss_before']:.5f} -> {expected['loss_after']:.5f}")

    target_a = [
        {"id": "L2", "name": "凹陷"},       # 保留 + 前移
        {"id": "L1", "name": "划痕"},       # 保留
        {"id": None, "name": "锈斑"},       # 新增 -> L5，W/M 从零
        {"id": "L3", "name": "污渍"},       # 保留
        # L4 裂纹 被删除，退出训练
    ]
    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": r0, "base_schema_version": sv0, "target_labels": target_a,
    })
    rep.check("A7 迁移申请受理 200", status == 200 and payload.get("ok") is True,
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:300]}")
    action = payload["action"]
    rep.check("A8 存在暂扣步时迁移只排队（queued=true, applied=false）",
              action.get("queued") is True and action.get("applied") is False, str(action))
    sq = payload["state"]
    rep.check("A9 排队期间标签头仍是旧顺序 L1..L4",
              [l["id"] for l in sq["labels"]] == ["L1", "L2", "L3", "L4"])
    rep.check("A10 排队期间迁移申请已登记 4 个目标",
              sq["migration_request"] is not None
              and len(sq["migration_request"]["target_labels"]) == 4)
    rep.check("A11 排队期间检查点 W/M 仍为原值", sq["W"] == s0["W"] and sq["M"] == s0["M"])

    status, payload = post_json(base, "/api/staged/commit", {})
    rep.check("A12 提交暂扣步返回 200", status == 200 and payload.get("ok") is True,
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:300]}")
    act = payload["action"]
    rep.check("A13 提交动作标记 committed 且触发了排队迁移切换",
              act.get("committed") is True and act.get("migrated") is True
              and act.get("migration", {}).get("reason") == "after-commit", str(act))
    s2 = payload["state"]
    new_ids = [l["id"] for l in s2["labels"]]
    new_names = [l["name"] for l in s2["labels"]]
    rep.check("A14 切换后标签顺序 = [L2,L1,L5,L3]", new_ids == ["L2", "L1", "L5", "L3"], str(new_ids))
    rep.check("A15 新标签名称为锈斑且编号单调分配 L5", new_names == ["凹陷", "划痕", "锈斑", "污渍"], str(new_names))
    rep.check("A16 revision 推进 2 次（入账 + 换版），schema 升到 v2",
              s2["revision"] == r0 + 2 and s2["schema_version"] == sv0 + 1,
              f"rev={s2['revision']} schema={s2['schema_version']}")
    rep.check("A17 暂扣区与迁移申请均已清空", s2["staged"] is None and s2["migration_request"] is None)
    rep.check(f"A18 已入账步数 +1（{s0['step']} -> {s2['step']}）", s2["step"] == s0["step"] + 1, f"step={s2['step']}")

    for j, item in enumerate(target_a):
        if item["id"] is not None:
            src = old_pos[item["id"]]
            rep.check(f"A19-W 保留标签 {item['id']} -> 新列 {j} 继承【最新入账】候选 W（与独立复算一致）",
                      rep.allclose_column(s2["W"], j, w_exp[:, src]),
                      f"max diff={np.abs(np.asarray(s2['W'])[:, j] - w_exp[:, src]).max():.2e}")
            rep.check(f"A19-M 保留标签 {item['id']} -> 新列 {j} 继承最新入账动量 M",
                      rep.allclose_column(s2["M"], j, m_exp[:, src]),
                      f"max diff={np.abs(np.asarray(s2['M'])[:, j] - m_exp[:, src]).max():.2e}")
        else:
            rep.check(f"A20 新标签 {item['name']}（L5）W 全零起步", rep.zero_column(s2["W"], j))
            rep.check(f"A21 新标签 {item['name']}（L5）M 全零起步", rep.zero_column(s2["M"], j))
    rep.check("A22 被删标签 L4 已退出训练（W/M 中无其列）",
              all(l["id"] != "L4" for l in s2["labels"]) and len(s2["W"][0]) == 4)
    event_types = [e["type"] for e in s2["events"]]
    rep.check("A23 日志包含 train-committed 与 migration-switched",
              "train-committed" in event_types and "migration-switched" in event_types,
              str(event_types[-6:]))


def scenario_discard_then_migrate(base: str, rep: Report) -> None:
    rep.section("B. 实训暂扣 → 申请迁移排队 → 【丢弃】暂扣步 → 在原检查点上换版继承")
    _, payload = post_json(base, "/api/reset", {})
    s0 = payload["state"]
    r0, sv0 = s0["revision"], s0["schema_version"]
    w0 = np.asarray(s0["W"], dtype=float)
    m0 = np.asarray(s0["M"], dtype=float)
    old_pos = {l["id"]: i for i, l in enumerate(s0["labels"])}

    status, payload = post_json(base, "/api/train", {
        "base_revision": r0, "base_schema_version": sv0,
        "features": BATCH_B_X, "label_ids": BATCH_B_Y,
        "lr": LR_B, "momentum": MU_B,
    })
    rep.check("B1 训练一步 200 且进入暂扣", status == 200 and payload["state"]["staged"] is not None)
    s1 = payload["state"]
    rep.check("B2 暂扣期间检查点等于训练前原值", s1["W"] == s0["W"] and s1["M"] == s0["M"])

    target_b = [
        {"id": "L4", "name": "裂纹"},
        {"id": "L3", "name": "污渍"},
        {"id": "L2", "name": "凹陷"},
        {"id": "L1", "name": "划痕"},
        {"id": None, "name": "毛刺"},
    ]
    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": r0, "base_schema_version": sv0, "target_labels": target_b,
    })
    rep.check("B3 迁移申请排队成功", status == 200 and payload["action"]["queued"] is True)

    status, payload = post_json(base, "/api/staged/discard", {})
    rep.check("B4 丢弃接口 200", status == 200 and payload.get("ok") is True,
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:300]}")
    act = payload["action"]
    rep.check("B5 丢弃标记 discarded 且触发排队迁移切换",
              act.get("discarded") is True and act.get("migrated") is True
              and act.get("migration", {}).get("reason") == "after-discard", str(act))
    s2 = payload["state"]
    rep.check("B6 切换后顺序 = [L4,L3,L2,L1,L5]（全部保留重排 + 新增毛刺）",
              [l["id"] for l in s2["labels"]] == ["L4", "L3", "L2", "L1", "L5"],
              str([l["id"] for l in s2["labels"]]))
    rep.check(f"B7 丢弃不推进入账步数（仍为种子 {EXPECTED_SEED_STEPS} 步）",
              s2["step"] == s0["step"] == EXPECTED_SEED_STEPS, f"step={s2['step']}")
    rep.check("B8 仅换版推进一次 revision（1 -> 2）与 schema v2",
              s2["revision"] == r0 + 1 and s2["schema_version"] == sv0 + 1,
              f"rev={s2['revision']} schema={s2['schema_version']}")

    for j, item in enumerate(target_b[:4]):
        src = old_pos[item["id"]]
        rep.check(f"B9-W 丢弃后保留标签 {item['id']} 继承的是【原入账】W（候选未生效）",
                  rep.allclose_column(s2["W"], j, w0[:, src]),
                  f"max diff={np.abs(np.asarray(s2['W'])[:, j] - w0[:, src]).max():.2e}")
        rep.check(f"B10-M 丢弃后保留标签 {item['id']} 继承原入账 M",
                  rep.allclose_column(s2["M"], j, m0[:, src]),
                  f"max diff={np.abs(np.asarray(s2['M'])[:, j] - m0[:, src]).max():.2e}")
    rep.check("B11 新增标签 毛刺 L5 的 W/M 全零",
              rep.zero_column(s2["W"], 4) and rep.zero_column(s2["M"], 4))
    event_types = [e["type"] for e in s2["events"]]
    rep.check("B12 日志含 train-discarded 与 migration-switched(after-discard)",
              "train-discarded" in event_types and "migration-switched" in event_types)


def scenario_stale_rejection(base: str, rep: Report) -> dict:
    rep.section("C. 换版后拒收旧训练表单，当前检查点保持原值")
    status, payload = get_json(base, "/api/state")
    current = payload["state"]  # 承接场景 B 的 v2 五标签检查点
    rep.check("C0 前置：当前已是换版后状态 revision=2 / schema=2",
              current["revision"] == 2 and current["schema_version"] == 2
              and [l["id"] for l in current["labels"]] == ["L4", "L3", "L2", "L1", "L5"],
              f"rev={current['revision']} schema={current['schema_version']}")
    frozen = json.dumps(current, ensure_ascii=False, sort_keys=True)

    status, payload = post_json(base, "/api/train", {
        "base_revision": 1, "base_schema_version": 1,
        "features": BATCH_C_X, "label_ids": BATCH_C_Y, "lr": 0.1, "momentum": 0.9,
    })
    rep.check("C1 旧版本训练表单被拒收 HTTP 409", status == 409, f"status={status}")
    rep.check("C2 错误码为 stale_form 且消息说明检查点保持原值",
              payload and payload.get("error", {}).get("code") == "stale_form"
              and "保持原值" in payload["error"].get("message", ""),
              json.dumps(payload, ensure_ascii=False)[:300])

    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": 1, "base_schema_version": 1,
        "target_labels": [{"id": "L1", "name": "划痕"}],
    })
    rep.check("C3 旧版本迁移表单同样被拒收 409 stale_form",
              status == 409 and payload.get("error", {}).get("code") == "stale_form",
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:200]}")

    status, after_payload = get_json(base, "/api/state")
    after = after_payload["state"]
    rep.check("C4 两次旧表单被拒后检查点文档与之前完全一致（W/M/标签/事件均未变）",
              json.dumps(after, ensure_ascii=False, sort_keys=True) == frozen)

    # Correct token opens a stage; a second concurrent-style train is rejected
    # because only one staged step may be in flight.
    status, payload = post_json(base, "/api/train", {
        "base_revision": current["revision"], "base_schema_version": current["schema_version"],
        "features": BATCH_C_X, "label_ids": BATCH_C_Y, "lr": 0.1, "momentum": 0.9,
    })
    rep.check("C5 当前令牌训练可正常暂扣", status == 200 and payload["state"]["staged"] is not None,
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:200]}")
    status, payload = post_json(base, "/api/train", {
        "base_revision": current["revision"], "base_schema_version": current["schema_version"],
        "features": BATCH_C_X, "label_ids": BATCH_C_Y, "lr": 0.1, "momentum": 0.9,
    })
    rep.check("C6 已有暂扣步时再次训练被 409 staged_exists 拒绝",
              status == 409 and payload.get("error", {}).get("code") == "staged_exists",
              f"status={status} code={payload.get('error', {}).get('code')}")
    status, payload = post_json(base, "/api/staged/discard", {})
    rep.check("C7 清理：丢弃 C5 暂扣步（无排队迁移）200 且不换版",
              status == 200 and payload["action"]["migrated"] is False
              and payload["state"]["schema_version"] == 2)
    return payload["state"]


def scenario_immediate_cancel_validation(base: str, rep: Report) -> None:
    rep.section("D. 立即迁移 / 排队取消 / 输入校验")
    _, payload = post_json(base, "/api/reset", {})
    s0 = payload["state"]

    target_add = s0["labels"] + [{"id": None, "name": "起皮"}]
    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": s0["revision"], "base_schema_version": s0["schema_version"],
        "target_labels": target_add,
    })
    rep.check("D1 无暂扣时迁移立即应用 applied=true",
              status == 200 and payload["action"]["applied"] is True and payload["action"]["queued"] is False,
              json.dumps(payload.get("action"), ensure_ascii=False)[:200])
    s1 = payload["state"]
    rep.check("D2 立即迁移后 5 标签，新标签分配 L5 且 W/M 零列",
              [l["id"] for l in s1["labels"]] == ["L1", "L2", "L3", "L4", "L5"]
              and rep.zero_column(s1["W"], 4) and rep.zero_column(s1["M"], 4),
              str([l["id"] for l in s1["labels"]]))
    rep.check("D3 立即迁移 revision=2 schema=2", s1["revision"] == 2 and s1["schema_version"] == 2)

    # Train against the new 5-class head, including the zero-init L5.
    x = BATCH_A_X[:6]
    y = ["L1", "L2", "L3", "L4", "L5", "L1"]
    status, payload = post_json(base, "/api/train", {
        "base_revision": s1["revision"], "base_schema_version": s1["schema_version"],
        "features": x, "label_ids": y, "lr": 0.1, "momentum": 0.9,
    })
    rep.check("D4 可对含新标签 L5 的批次实训（L5 列参与更新）",
              status == 200 and payload["state"]["staged"] is not None,
              f"status={status} body={json.dumps(payload, ensure_ascii=False)[:200]}")
    w_before_stage = s1["W"]

    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": s1["revision"], "base_schema_version": s1["schema_version"],
        "target_labels": [
            {"id": "L5", "name": "起皮"}, {"id": "L1", "name": "划痕"},
            {"id": "L2", "name": "凹陷"}, {"id": "L3", "name": "污渍"}, {"id": "L4", "name": "裂纹"},
        ],
    })
    rep.check("D5 暂扣期间提交重排迁移 → 排队", status == 200 and payload["action"]["queued"] is True)

    status, payload = post_json(base, "/api/migration/cancel", {})
    rep.check("D6 取消排队迁移 200，申请清空且标签头不变",
              status == 200 and payload["state"]["migration_request"] is None
              and [l["id"] for l in payload["state"]["labels"]] == ["L1", "L2", "L3", "L4", "L5"])

    status, payload = post_json(base, "/api/staged/discard", {})
    rep.check("D7 丢弃暂扣步后无迁移可触发，migrated=false，W 保持 D2 检查点",
              status == 200 and payload["action"]["migrated"] is False
              and payload["state"]["W"] == w_before_stage)

    # Validation cases.
    status, payload = post_json(base, "/api/train", {
        "base_revision": 2, "base_schema_version": 2,
        "features": [[0.1] * 6], "label_ids": ["L99"],
    })
    rep.check("D8 未知标签编号训练 -> 400 validation_error",
              status == 400 and payload.get("error", {}).get("code") == "validation_error",
              f"status={status}")

    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": 2, "base_schema_version": 2,
        "target_labels": [{"id": "L99", "name": "幽灵标签"}],
    })
    rep.check("D9 迁移目标含未知稳定编号 -> 400",
              status == 400 and payload.get("error", {}).get("code") == "validation_error")

    status, payload = post_json(base, "/api/train", {
        "features": [[0.1] * 6], "label_ids": ["L1"],
    })
    rep.check("D10 缺少版本令牌 -> 400 validation_error",
              status == 400 and payload.get("error", {}).get("code") == "validation_error")

    status, payload = post_json(base, "/api/train", {
        "base_revision": 2, "base_schema_version": 2,
        "features": [[0.1, 0.2]], "label_ids": ["L1"],
    })
    rep.check("D11 特征维度不符 -> 400",
              status == 400 and payload.get("error", {}).get("code") == "validation_error")

    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": 2, "base_schema_version": 2,
        "target_labels": [{"id": "L1", "name": "划痕"}, {"id": "L1", "name": "重复编号"}],
    })
    rep.check("D12 目标标签编号重复 -> 400",
              status == 400 and payload.get("error", {}).get("code") == "validation_error")


def scenario_persistence_restart(server: SpawnedServer, rep: Report) -> None:
    rep.section("E. 持久化：重启服务后检查点从 JSON 恢复")
    checkpoint = server.checkpoint
    rep.check("E1 检查点文件已落盘", checkpoint.exists(), str(checkpoint))
    on_disk = json.loads(checkpoint.read_text(encoding="utf-8"))
    rep.check("E2 磁盘文档为最终状态（5 标签 / revision=2 / schema=2）",
              [l["id"] for l in on_disk["labels"]] == ["L1", "L2", "L3", "L4", "L5"]
              and on_disk["revision"] == 2 and on_disk["schema_version"] == 2
              and on_disk["staged"] is None and on_disk["migration_request"] is None)
    server.restart()
    status, payload = get_json(server.base, "/api/state")
    s = payload["state"]
    rep.check("E3 重启后 GET /api/state 恢复同一检查点",
              status == 200 and [l["id"] for l in s["labels"]] == ["L1", "L2", "L3", "L4", "L5"]
              and s["revision"] == 2 and s["step"] == EXPECTED_SEED_STEPS
              and np.allclose(np.asarray(s["W"])[:, 4], 0.0),
              f"labels={[l['id'] for l in s['labels']]} rev={s['revision']}")

    # In-flight staged + queued migration must survive a process restart too.
    post_json(server.base, "/api/reset", {})
    _, payload = get_json(server.base, "/api/state")
    seed = payload["state"]
    post_json(server.base, "/api/train", {
        "base_revision": seed["revision"], "base_schema_version": seed["schema_version"],
        "features": BATCH_A_X[:4], "label_ids": BATCH_A_Y[:4], "lr": 0.1, "momentum": 0.9,
    })
    pending_target = seed["labels"] + [{"id": None, "name": "重启待迁标签"}]
    post_json(server.base, "/api/migration/request", {
        "base_revision": seed["revision"], "base_schema_version": seed["schema_version"],
        "target_labels": pending_target,
    })
    server.restart()
    status, payload = get_json(server.base, "/api/state")
    s = payload["state"]
    rep.check("E4 重启后暂扣结果与排队迁移申请均恢复",
              s["staged"] is not None and s["migration_request"] is not None
              and s["migration_request"]["target_labels"][-1]["name"] == "重启待迁标签",
              f"staged={s['staged'] is not None} queue={s['migration_request'] is not None}")
    with urllib.request.urlopen(server.base + "/", timeout=10) as resp:
        page_html = resp.read().decode("utf-8")
    rep.check("E5 重启后页面 Boot 数据内嵌在途暂扣/迁移状态",
              "重启待迁标签" in page_html and '"staged"' in page_html)
    status, payload = post_json(server.base, "/api/staged/discard", {})
    rep.check("E6 重启后仍可丢弃暂扣步并触发排队迁移切换",
              status == 200 and payload["action"]["discarded"] is True
              and payload["action"]["migrated"] is True
              and [l["id"] for l in payload["state"]["labels"]][-1] == "L5",
              f"status={status} action={payload.get('action')}")


# --------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the QC head-migration console end to end.")
    parser.add_argument("--base-url", default=None, help="Already running server base URL; spawns one if omitted.")
    parser.add_argument("--port", type=int, default=8011, help="Port for the spawned test server.")
    args = parser.parse_args()

    rep = Report()
    server: SpawnedServer | None = None
    base = args.base_url

    if base is None:
        server = SpawnedServer(args.port)
        server.start()
        base = server.base
        print(f"Spawned test server at {base} (checkpoint {server.checkpoint})")
    else:
        wait_health(base)
        print(f"Using external server at {base}")

    try:
        test_static_and_boot(base, rep)
        scenario_commit_then_migrate(base, rep)
        scenario_discard_then_migrate(base, rep)
        scenario_stale_rejection(base, rep)
        scenario_immediate_cancel_validation(base, rep)
        if server is not None:
            scenario_persistence_restart(server, rep)
    finally:
        if server is not None:
            server.stop()

    print(f"\n{'#' * 72}\n结果：{rep.passed} 通过 / {rep.failed} 失败")
    if rep.failures:
        print("失败项：")
        for name in rep.failures:
            print(f"  - {name}")
        return 1
    print("全部验收检查通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
