#!/usr/bin/env python3
"""端到端验收：分类验收样例试算（acceptance sampling）。

默认自行在独立端口拉起 ``run.py``（使用临时检查点与临时 acceptance.json），
通过真实 HTTP 调用新的 ``/api/acceptance/*`` 接口，并用 NumPy 对已入账 W 独立
复算 argmax，逐条核对命中样例确实判中原标签编号。

覆盖场景
--------
0. 页面 / 静态资源 / 初始空验收文档。
1. 正常生成：四个标签全部命中，独立复算 argmax，首最大值同分取列序靠前。
2. 重验覆盖：新一轮重验旧样例，命中来源标 reverify，复测逐条占用额度。
3. 额度耗尽：空间未枚举完且预算先用完 → 待核 pending。
4. 不可达：允许组合全部试完仍无法命中 → unreachable（单点空间 3 个标签不可达）。
5. 检查点变更后旧轮 stale（结果归原版），新一轮绑定当前版。
6. 暂扣候选步不参与试算（只认已入账头）。
7. 读数超域 / 标签删除的复测处理；懒枚举大空间不展开全表；输入校验。

用法::

    python scripts/verify_acceptance.py                 # 自起临时服务 :8015
    python scripts/verify_acceptance.py --port 8016
    python scripts/verify_acceptance.py --base-url URL  # 测试已运行实例（会 reset/clear）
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


# ---------------------------------------------------------------- HTTP helpers


def http_request(base, method, path, body=None, timeout=30):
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
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = {"_raw": raw[:500]}
        return exc.code, payload


def get(base, path):
    return http_request(base, "GET", path)


def post(base, path, body):
    return http_request(base, "POST", path, body=body)


def wait_health(base, timeout_s=45.0):
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            status, payload = get(base, "/api/health")
            if status == 200 and payload and payload.get("ok"):
                return
            last = payload
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last = str(exc)
        time.sleep(0.4)
    raise RuntimeError(f"server not healthy at {base}: {last}")


class Report:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures = []

    def section(self, title):
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

    def check(self, name, condition, detail=""):
        if condition:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed += 1
            self.failures.append(name)
            print(f"  [FAIL] {name}" + (f"  -> {detail}" if detail else ""))


class SpawnedServer:
    def __init__(self, port):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.tmpdir = tempfile.mkdtemp(prefix="qc-accept-")
        self.checkpoint = Path(self.tmpdir) / "checkpoint.json"
        self.acceptance = Path(self.tmpdir) / "acceptance.json"
        self.log = Path(self.tmpdir) / "server.log"
        self.proc = None
        self.handle = None

    def start(self):
        self.handle = self.log.open("ab")
        env = os.environ.copy()
        env.update(
            {
                "QC_PORT": str(self.port),
                "QC_HOST": "127.0.0.1",
                "QC_CHECKPOINT": str(self.checkpoint),
                "QC_ACCEPTANCE": str(self.acceptance),
                "QC_DATA_DIR": self.tmpdir,
                "PYTHONPATH": str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
            }
        )
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "run.py")],
            cwd=str(ROOT),
            env=env,
            stdout=self.handle,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_health(self.base)
        except Exception:
            self.stop()
            raise RuntimeError(self.log.read_text(errors="replace")[-3000:])

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def restart(self):
        self.stop()
        self.start()


DEMO_DOMAINS = [
    ["0.20", "0.45", "0.70", "0.82"],
    ["0.35", "0.55", "0.80", "0.92"],
    ["0.18", "0.42", "0.55", "0.60"],
    ["0.25", "0.35", "0.90", "0.95"],
    ["0.30", "0.62", "0.78", "0.88"],
    ["0.15", "0.20", "0.45", "0.85"],
]
POINT_DOMAINS = [["0.5"]] * 6
BIG_DOMAINS = [["0.2", "0.4", "0.6", "0.8"]] * 6


def independent_argmax(W, readings):
    x = np.asarray([list(readings) + [1.0]], dtype=float)
    return int(np.argmax(x @ np.asarray(W, dtype=float)))


# --------------------------------------------------------------------- tests


def test_boot(base, rep):
    rep.section("0. 页面 / 静态资源 / 初始空验收文档")
    with urllib.request.urlopen(base + "/", timeout=10) as resp:
        html = resp.read().decode("utf-8")
    rep.check("GET / 200 且含验收卡片", resp.status == 200 and "分类验收样例试算" in html)
    rep.check("页面内嵌 acceptance-boot", 'id="acceptance-boot"' in html)
    for asset in ("/static/app-acceptance.js", "/static/app.js", "/static/styles.css"):
        with urllib.request.urlopen(base + asset, timeout=10) as resp:
            rep.check(f"静态资源 {asset} 200", resp.status == 200)
    status, payload = get(base, "/api/acceptance/state")
    acc = payload["acceptance"]
    rep.check("初始验收文档为空轮次", status == 200 and acc["rounds"] == [] and acc["round_seq"] == 0)
    rep.check("当前标签为 L1..L4", [l["id"] for l in acc["current_labels"]] == ["L1", "L2", "L3", "L4"])


def test_generate_and_independent_argmax(base, rep):
    rep.section("1. 正常生成：全标签命中 + 独立复算 argmax + 同分列序")
    post(base, "/api/reset", {})
    post(base, "/api/acceptance/clear", {})
    status, payload = post(base, "/api/acceptance/run",
                           {"domains": DEMO_DOMAINS, "max_trials": 5000, "reverify": False})
    rep.check("生成接口 200", status == 200 and payload.get("ok") is True, str(payload)[:200])
    r = payload["acceptance"]["rounds"][0]
    rep.check("四个标签全部命中", r["summary"] == {"hit": 4, "unreachable": 0, "pending": 0}, str(r["summary"]))
    rep.check("停止原因 all_labels_hit", r["stop_reason"] == "all_labels_hit")
    rep.check("实算条数不超过额度且为整块枚举", r["trials_used"] <= 5000 and r["trials_used"] == r["enumerated_combinations"])
    rep.check("空间大小 = 4^6 = 4096", r["space_size"] == 4096)
    rep.check("绑定开跑时已入账头 revision=1/v1", r["head_revision"] == 1 and r["head_schema_version"] == 1)

    W = np.asarray(get(base, "/api/state")[1]["state"]["W"], dtype=float)
    for label in r["labels"]:
        sample = label["sample"]
        rep.check(f"{label['label_id']} 有枚举命中样例", sample is not None and sample["source"] == "enumeration")
        pred = independent_argmax(W, sample["readings"])
        rep.check(f"{label['label_id']} 独立复算 argmax 命中列 {label['column_index']}",
                  pred == label["column_index"] == sample["hit_column_index"], f"pred={pred}")

    # First-max tie rule on the engine helper directly.
    from app.acceptance import classify_chunk
    Wt = np.zeros((3, 2))
    Wt[2, :] = 0.5  # identical bias -> permanent tie
    rep.check("同分取列序靠前（argmax 首最大值=0）", int(classify_chunk(Wt, np.asarray([[0.1, 0.2]]))[0]) == 0)


def test_reverify(base, rep):
    rep.section("2. 重验旧样例：覆盖判定 + 复测占额度")
    # Same domains, budget 10: all four prior hits should be covered by 4 charged reverifies.
    status, payload = post(base, "/api/acceptance/run",
                           {"domains": DEMO_DOMAINS, "max_trials": 10, "reverify": True})
    r = payload["acceptance"]["rounds"][0]
    stats = r["recheck"]["stats"]
    rep.check("复测尝试 4 次且全部覆盖", stats["attempted"] == 4 and stats["covered"] == 4, str(stats))
    rep.check("复测逐条占额度（trials_used=4）", r["trials_used"] == 4)
    rep.check("覆盖后不再枚举（enumerated=0）", r["enumerated_combinations"] == 0)
    rep.check("命中来源全部为 reverify 且带 from_round_id",
              all(l["sample"]["source"] == "reverify" and l["sample"]["from_round_id"] for l in r["labels"]))

    # Out-of-domain old sample is NOT charged. Start from a fresh enumeration
    # round (only originally-enumerated hits feed the next re-verify pass).
    post(base, "/api/acceptance/clear", {})
    post(base, "/api/acceptance/run", {"domains": DEMO_DOMAINS, "max_trials": 5000, "reverify": False})
    narrow = [["0.45"], ["0.55"], ["0.42"], ["0.35"], ["0.62"], ["0.45"]]
    status, payload = post(base, "/api/acceptance/run",
                           {"domains": narrow, "max_trials": 50, "reverify": True})
    r2 = payload["acceptance"]["rounds"][0]
    ood = [x for x in r2["recheck"]["records"] if not x["in_domain"]]
    rep.check("超域旧样例标记且不占额度", len(ood) >= 1 and all(x["charged"] is False for x in ood))

    # Deleted label cannot be re-covered after a migration.
    post(base, "/api/reset", {})
    post(base, "/api/acceptance/clear", {})
    post(base, "/api/acceptance/run", {"domains": DEMO_DOMAINS, "max_trials": 5000, "reverify": False})
    st = get(base, "/api/state")[1]["state"]
    post(base, "/api/migration/request", {
        "base_revision": st["revision"], "base_schema_version": st["schema_version"],
        "target_labels": [{"id": "L1", "name": "划痕"}, {"id": "L2", "name": "凹陷"}, {"id": "L3", "name": "污渍"}],
    })
    status, payload = post(base, "/api/acceptance/run",
                           {"domains": DEMO_DOMAINS, "max_trials": 5000, "reverify": True})
    r3 = payload["acceptance"]["rounds"][0]
    deleted = [x for x in r3["recheck"]["records"] if x["label_id"] == "L4"]
    rep.check("删除标签的复测记录原因正确且不收费",
              bool(deleted) and "删除" in deleted[0]["reason"] and deleted[0]["charged"] is False)
    rep.check("新一轮标签头只含 L1..L3", r3["head_label_ids"] == ["L1", "L2", "L3"])


def test_budget_and_unreachable(base, rep):
    rep.section("3/4. 额度耗尽 → 待核；全空间试完 → 不可达")
    post(base, "/api/reset", {})
    post(base, "/api/acceptance/clear", {})

    status, payload = post(base, "/api/acceptance/run",
                           {"domains": BIG_DOMAINS, "max_trials": 1, "reverify": False})
    r = payload["acceptance"]["rounds"][0]
    rep.check("额度=1：仅试算 1 条且空间未试完", r["trials_used"] == 1 and r["enumerated_combinations"] == 1
              and r["space_size"] == 4096)
    rep.check("1 命中 / 3 待核 / 0 不可达", r["summary"] == {"hit": 1, "unreachable": 0, "pending": 3}, str(r["summary"]))
    rep.check("停止原因 budget_exhausted", r["stop_reason"] == "budget_exhausted")

    status, payload = post(base, "/api/acceptance/run",
                           {"domains": POINT_DOMAINS, "max_trials": 100, "reverify": False})
    r2 = payload["acceptance"]["rounds"][0]
    rep.check("单点空间：仅 1 个组合被试完", r2["space_size"] == 1 and r2["enumerated_combinations"] == 1)
    rep.check("1 命中 / 3 不可达 / 0 待核", r2["summary"] == {"hit": 1, "unreachable": 3, "pending": 0}, str(r2["summary"]))
    rep.check("停止原因 space_exhausted", r2["stop_reason"] == "space_exhausted")
    rep.check("不可达标签无样例", all(l["sample"] is None for l in r2["labels"] if l["status"] == "unreachable"))


def test_staleness_and_booked_only(base, rep):
    rep.section("5/6. 检查点变更结果归原版；暂扣候选不参与试算")
    post(base, "/api/reset", {})
    post(base, "/api/acceptance/clear", {})
    post(base, "/api/acceptance/run", {"domains": DEMO_DOMAINS, "max_trials": 5000, "reverify": False})
    rev_before = get(base, "/api/state")[1]["state"]["revision"]

    st = get(base, "/api/state")[1]["state"]
    post(base, "/api/train", {
        "base_revision": st["revision"], "base_schema_version": st["schema_version"],
        "features": [[0.8, 0.34, 0.56, 0.91, 0.77, 0.21], [0.46, 0.79, 0.43, 0.36, 0.31, 0.84]],
        "label_ids": ["L1", "L2"], "lr": 0.1, "momentum": 0.9,
    })
    # While staged, the booked head must be used (revision unchanged).
    staged_state = get(base, "/api/state")[1]["state"]
    status, payload = post(base, "/api/acceptance/run",
                           {"domains": POINT_DOMAINS, "max_trials": 10, "reverify": False})
    r_staged = payload["acceptance"]["rounds"][0]
    rep.check("暂扣期间试算仍绑定已入账 revision", r_staged["head_revision"] == rev_before
              and staged_state["staged"] is not None)
    booked_pred = independent_argmax(np.asarray(staged_state["W"], float), [0.5] * 6)
    hit = [l for l in r_staged["labels"] if l["status"] == "hit"][0]
    rep.check("暂扣候选不参与：命中列等于已入账头 argmax", hit["column_index"] == booked_pred)
    post(base, "/api/staged/commit", {})

    acc = get(base, "/api/acceptance/state")[1]["acceptance"]
    latest = acc["rounds"][0]
    rep.check("提交入账后旧轮标记 stale（结果归原版）",
              latest["stale"] is True and latest["head_revision"] == rev_before
              and acc["current_revision"] == rev_before + 1)
    rep.check("旧轮样例带 stale 标记", all(l["sample"]["stale"] for l in latest["labels"] if l["sample"]))

    status, payload = post(base, "/api/acceptance/run",
                           {"domains": POINT_DOMAINS, "max_trials": 10, "reverify": False})
    r_new = payload["acceptance"]["rounds"][0]
    rep.check("新一轮绑定当前 revision 且不再 stale",
              r_new["head_revision"] == acc["current_revision"]
              and get(base, "/api/acceptance/state")[1]["acceptance"]["rounds"][0]["stale"] is False)


def test_lazy_and_validation(base, rep):
    rep.section("7. 懒枚举大空间 / 输入校验 / 持久化")
    huge = [[round(0.02 + 0.96 * i / 49, 4) for i in range(50)]] * 6
    t0 = time.time()
    status, payload = post(base, "/api/acceptance/run",
                           {"domains": huge, "max_trials": 200000, "reverify": False})
    elapsed = time.time() - t0
    r = payload["acceptance"]["rounds"][0]
    rep.check(f"50^6≈156 亿空间不展开全表（{elapsed:.2f}s 返回）",
              status == 200 and r["space_size"] == 50 ** 6 and elapsed < 15)
    rep.check("试算条数永不超过额度", r["trials_used"] <= 200000)

    bad_cases = [
        ({"domains": [["0.1"]] * 5, "max_trials": 10}, "特征数不足"),
        ({"domains": [["0.1"]] * 6, "max_trials": 0}, "额度为 0"),
        ({"domains": [["0.1"]] * 6, "max_trials": -1}, "额度为负"),
        ({"domains": [["x"]] + [["0.1"]] * 5, "max_trials": 10}, "非数值读数"),
        ({"domains": [[]] + [["0.1"]] * 5, "max_trials": 10}, "空读数域"),
        ({"domains": [[str(i) for i in range(51)]] + [["0.1"]] * 5, "max_trials": 10}, "读数域超限"),
        ({"domains": [["0.1"]] * 6, "max_trials": 10 ** 7}, "额度超上限"),
        ({"domains": [["0.1"]] * 6, "max_trials": 5.5}, "小数额度"),
        ({"domains": [["0.1"]] * 6}, "缺额度"),
    ]
    for body, desc in bad_cases:
        status, payload = post(base, "/api/acceptance/run", body)
        rep.check(f"校验拒绝：{desc} → 400 validation_error",
                  status == 400 and payload.get("error", {}).get("code") == "validation_error")

    status, payload = post(base, "/api/acceptance/run", {
        "domains": [["0.9, 0.1, 0.1, 0.5"], [0.2, 0.9], ["0.3"], ["0.4"], ["0.5"], ["0.6"]],
        "max_trials": 50, "reverify": False,
    })
    r = payload["acceptance"]["rounds"][0]
    rep.check("逗号字符串/数值混用，去重并升序",
              r["domains"][0] == [0.1, 0.5, 0.9] and r["domains"][1] == [0.2, 0.9])


def test_persistence(server, rep):
    rep.section("8. 验收文档跨重启持久化")
    before = get(server.base, "/api/acceptance/state")[1]["acceptance"]
    n_before = len(before["rounds"])
    server.restart()
    after = get(server.base, "/api/acceptance/state")[1]["acceptance"]
    rep.check("重启后轮次数与序号恢复", len(after["rounds"]) == n_before and after["round_seq"] == before["round_seq"])
    rep.check("最新一轮 round_id 一致", after["rounds"][0]["round_id"] == before["rounds"][0]["round_id"])
    rep.check("重启后 stale 标记按当前检查点重算", all(isinstance(r["stale"], bool) for r in after["rounds"]))
    # round cap
    for _ in range(35):
        post(server.base, "/api/acceptance/run", {"domains": POINT_DOMAINS, "max_trials": 5, "reverify": False})
    capped = get(server.base, "/api/acceptance/state")[1]["acceptance"]
    rep.check("最多保留 30 轮（序号继续累加）", len(capped["rounds"]) == 30)


def main():
    parser = argparse.ArgumentParser(description="Verify acceptance-sampling end to end.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--port", type=int, default=8015)
    args = parser.parse_args()

    rep = Report()
    server = None
    base = args.base_url
    if base is None:
        server = SpawnedServer(args.port)
        server.start()
        base = server.base
        print(f"Spawned test server at {base} (tmp {server.tmpdir})")
    else:
        wait_health(base)
        print(f"Using external server at {base}")

    try:
        test_boot(base, rep)
        test_generate_and_independent_argmax(base, rep)
        test_reverify(base, rep)
        test_budget_and_unreachable(base, rep)
        test_staleness_and_booked_only(base, rep)
        test_lazy_and_validation(base, rep)
        if server is not None:
            test_persistence(server, rep)
    finally:
        if server is not None:
            server.stop()

    print(f"\n{'#' * 72}\n验收样例结果：{rep.passed} 通过 / {rep.failed} 失败")
    if rep.failures:
        print("失败项：")
        for name in rep.failures:
            print(f"  - {name}")
        return 1
    print("全部验收样例检查通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
