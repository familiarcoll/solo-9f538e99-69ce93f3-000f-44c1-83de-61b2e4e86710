/* 分类验收样例试算 —— 原生 JS 独立模块，依赖 app.js 提供的全局 toast()。
 * 数据源：页面内嵌 #acceptance-boot，写操作走 /api/acceptance/*。
 * 规则：已入账分类头、argmax 同分取列序靠前、懒枚举不展开全表、
 *       不可达 / 待核 / 命中三态、旧样例重验占额度、检查点变更结果归原版。
 */
"use strict";

(function () {
  const bootEl = document.getElementById("acceptance-boot");
  let A = JSON.parse(bootEl.textContent);

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const esc = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));

  const fmtInt = (n) => Number(n).toLocaleString("zh-CN");
  const fmtNum = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    return Math.abs(n) >= 1000 || (n !== 0 && Math.abs(n) < 1e-4)
      ? n.toExponential(2)
      : n.toFixed(4);
  };
  const fmtTime = (iso) => {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso || "";
    const p = (x) => String(x).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
  };

  // app.js 在浏览器中以普通 <script> 加载时会提供全局 toast()；这里保留一个
  // 兜底，保证本模块独立执行（或作用域不可见时）也不会因缺函数而报错。
  const notify = (message, type) => {
    // 经典脚本里的顶层 const 处于全局词法作用域：可直接以裸名 toast 访问，
    // 但不会挂到 window 上；typeof 对未声明标识符也是安全的。
    if (typeof window.toast === "function") window.toast(message, type);
    else if (typeof toast === "function") toast(message, type); // eslint-disable-line no-undef
  };

  // 与后端特征顺序一致的示例离散读数域（覆盖 0.1..0.9 的归一化读数）。
  const DEMO_DOMAINS = [
    "0.20, 0.45, 0.70, 0.82",
    "0.35, 0.55, 0.80, 0.92",
    "0.18, 0.42, 0.55, 0.60",
    "0.25, 0.35, 0.90, 0.95",
    "0.30, 0.62, 0.78, 0.88",
    "0.15, 0.20, 0.45, 0.85",
  ];

  const STATUS_META = {
    hit: { text: "命中", cls: "ok" },
    unreachable: { text: "不可达", cls: "bad" },
    pending: { text: "待核", cls: "warn" },
  };
  const STOP_REASONS = {
    all_labels_hit: "所有标签均已找到命中样例，提前停止",
    space_exhausted: "允许组合已全部试完",
    budget_exhausted: "试算额度用尽，仍有标签无结论",
  };

  async function postJson(path, payload) {
    let res;
    try {
      res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch (networkErr) {
      throw new Error(`无法连接服务：${networkErr.message}`);
    }
    let data = null;
    try {
      data = await res.json();
    } catch {
      /* non-JSON */
    }
    if (!res.ok || !data || data.ok === false) {
      const err = new Error(data && data.error ? data.error.message : `请求失败（HTTP ${res.status}）`);
      err.code = data && data.error ? data.error.code : "http_error";
      throw err;
    }
    return data;
  }

  function showError(message) {
    const el = $("#accFormError");
    el.hidden = false;
    el.textContent = message;
  }
  function clearError() {
    const el = $("#accFormError");
    el.hidden = true;
    el.textContent = "";
  }

  /* ----------------------------------------------------------- domain editor */

  function featureNames() {
    // 与检查点同源：首屏验收 boot 不含特征名，用主控制台 boot 的 S。
    return (window.S && window.S.feature_names) || [
      "面积", "长宽比", "灰度均值", "边缘强度", "纹理粗糙度", "圆度",
    ];
  }

  function renderDomainInputs() {
    const body = $("#accDomainsBody");
    const names = featureNames();
    body.innerHTML = names
      .map(
        (name, i) => `
      <tr>
        <td class="acc-idx">f${i + 1}</td>
        <td class="acc-fname">${esc(name)}</td>
        <td><input class="acc-domain-input" data-domain="${i}"
             placeholder="例如：0.20, 0.45, 0.70" inputmode="decimal"
             value="${esc(DEMO_DOMAINS[i])}" aria-label="特征 ${esc(name)} 允许读数"></td>
      </tr>`
      )
      .join("");
  }

  function readDomains() {
    return $$(".acc-domain-input").map((input) => input.value);
  }

  /* ------------------------------------------------------------- result render */

  function statusTag(status) {
    const meta = STATUS_META[status] || { text: status, cls: "" };
    return `<span class="acc-status ${meta.cls}">${esc(meta.text)}</span>`;
  }

  function sourceBadge(sample) {
    if (!sample) return "";
    if (sample.source === "reverify") {
      return `<span class="acc-src reverify" title="复测自上一轮 ${esc(sample.from_round_id)}">复测覆盖 · ${esc(sample.from_round_id || "")}</span>`;
    }
    return `<span class="acc-src enum">本轮枚举</span>`;
  }

  function renderLatest() {
    const panel = $("#accLatestPanel");
    const round = A.rounds && A.rounds[0];
    if (!round) {
      panel.innerHTML = `
        <div class="acc-empty">
          <h3>尚无验收轮次</h3>
          <p>填写左侧 6 项特征的允许离散读数与试算额度，点击「生成验收样例」。引擎按列序懒枚举组合，
             页面会列出每个标签的命中读数样例与实算条数；无法命中的标「不可达」，额度不足的标「待核」。</p>
        </div>`;
      renderHistory();
      return;
    }

    const staleNote = round.stale
      ? `<div class="global-alert info" style="margin-bottom:12px">
           <strong>结果归属原版：</strong>本轮基于检查点 revision=${round.head_revision} / 标签头 v${round.head_schema_version}，
           当前已为 revision=${A.current_revision} / v${A.current_schema_version}。检查点已变化，请重跑或在新一轮中重验旧样例。
         </div>`
      : "";

    const rows = round.labels
      .map((label, i) => {
        const sample = label.sample;
        const readings = sample
          ? sample.readings.map((v) => `<code>${esc(fmtNum(v))}</code>`).join("")
          : `<span class="acc-na">—</span>`;
        const checked =
          label.status === "hit"
            ? `第 ${fmtInt(label.checked_combinations)} 条组合命中`
            : "—";
        return `
        <tr>
          <td class="acc-idx">#${i + 1}</td>
          <td class="acc-label"><b>${esc(label.label_name)}</b><br><span class="acc-lid">${esc(label.label_id)} · 列 ${label.column_index}</span></td>
          <td>${statusTag(label.status)}${sample ? sourceBadge(sample) : ""}</td>
          <td class="acc-readings">${readings}</td>
          <td class="acc-checked">${esc(checked)}</td>
        </tr>`;
      })
      .join("");

    const stats = round.recheck.stats;
    const recheckLine = round.reverify_requested
      ? `<span class="metric-chip">复测旧样例 <b>${stats.attempted}</b> 次（覆盖 <b>${stats.covered}</b> · 失配 <b>${stats.mismatch}</b> · 超域未测 <b>${stats.out_of_domain}</b>）</span>`
      : "";

    panel.innerHTML = `
      ${staleNote}
      <div class="acc-round-head">
        <div>
          <h3>最新一轮 · ${esc(round.round_id)}</h3>
          <p class="acc-round-meta">生成于 ${fmtTime(round.created_at)} ｜ 基于已入账头 revision=${round.head_revision} / v${round.head_schema_version}
             ｜ 标签 ${round.head_label_ids.map(esc).join(", ")}</p>
        </div>
        <div class="acc-summary-pills">
          <span class="acc-pill ok">命中 ${round.summary.hit}</span>
          <span class="acc-pill bad">不可达 ${round.summary.unreachable}</span>
          <span class="acc-pill warn">待核 ${round.summary.pending}</span>
        </div>
      </div>
      <div class="metric-chips">
        <span class="metric-chip">实算条数（含复测）<b>${fmtInt(round.trials_used)}</b> / 额度 ${fmtInt(round.max_trials)}</span>
        <span class="metric-chip">组合空间 <b>${fmtInt(round.space_size)}</b>，本轮枚举 <b>${fmtInt(round.enumerated_combinations)}</b></span>
        <span class="metric-chip">停止原因 <b>${esc(STOP_REASONS[round.stop_reason] || round.stop_reason)}</b></span>
        ${recheckLine}
      </div>
      <div class="table-wrap acc-result-wrap">
        <table class="acc-result-table">
          <thead><tr><th>#</th><th>标签</th><th>结论</th><th>命中读数（6 项特征）</th><th>实算位置</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <details class="acc-domain-preview">
        <summary>本轮允许读数域（6 项）</summary>
        <ol class="acc-domain-list">
          ${round.domains
            .map(
              (domain, i) =>
                `<li><b>${esc(featureNames()[i] || `f${i + 1}`)}</b>：${domain
                  .map((v) => esc(fmtNum(v)))
                  .join(", ")}</li>`
            )
            .join("")}
        </ol>
      </details>`;
    renderHistory();
  }

  function renderHistory() {
    const list = $("#accHistoryList");
    $("#accHistoryCount").textContent = A.rounds.length ? `（${A.rounds.length} 轮）` : "";
    if (!A.rounds.length) {
      list.innerHTML = `<p class="acc-na" style="padding:8px 2px">暂无历史轮次。</p>`;
      return;
    }
    list.innerHTML = A.rounds
      .map(
        (round) => `
      <div class="acc-history-item ${round.stale ? "stale" : ""}">
        <div class="acc-history-main">
          <b>${esc(round.round_id)}</b>
          <span class="acc-history-time">${fmtTime(round.created_at)}</span>
          ${round.stale ? '<span class="acc-status warn">旧版待重验</span>' : '<span class="acc-status ok">当前版</span>'}
        </div>
        <div class="acc-history-meta">
          rev=${round.head_revision}/v${round.head_schema_version} ｜
          实算 ${fmtInt(round.trials_used)}/${fmtInt(round.max_trials)} ｜
          空间 ${fmtInt(round.space_size)} ｜
          命中 ${round.summary.hit} · 不可达 ${round.summary.unreachable} · 待核 ${round.summary.pending} ｜
          ${esc(STOP_REASONS[round.stop_reason] || round.stop_reason)}
        </div>
      </div>`
      )
      .join("");
  }

  function renderStalePill() {
    const latest = A.rounds && A.rounds[0];
    $("#acceptanceStalePill").hidden = !(latest && latest.stale);
    $("#accRuleNote").textContent =
      `当前已入账检查点 revision=${A.current_revision} / 标签头 v${A.current_schema_version}；` +
      "试算只读取已入账 W/M（不含暂扣候选步）。检查点在开跑后变化时，旧轮结果保留并标记「旧版待重验」，需新一轮重验。";
  }

  function applyAcceptance(next) {
    A = next;
    renderStalePill();
    renderLatest();
  }

  /* --------------------------------------------------------------- actions */

  async function onRun() {
    clearError();
    const domains = readDomains();
    const budgetRaw = $("#accBudgetInput").value;
    const budget = Number(budgetRaw);
    if (!Number.isInteger(budget) || budget <= 0) {
      showError("试算额度必须是 ≥1 的整数。");
      return;
    }
    if (domains.some((d) => !d.trim())) {
      showError("6 项特征的允许读数都不能为空。");
      return;
    }
    const btn = $("#accRunBtn");
    btn.disabled = true;
    btn.textContent = "试算中…";
    try {
      const data = await postJson("/api/acceptance/run", {
        domains,
        max_trials: budget,
        reverify: $("#accReverifyInput").checked,
      });
      applyAcceptance(data.acceptance);
      const r = data.acceptance.rounds[0];
      notify(
        `验收轮 ${r.round_id} 完成：实算 ${r.trials_used} 条，命中 ${r.summary.hit} / 不可达 ${r.summary.unreachable} / 待核 ${r.summary.pending}。`,
        r.summary.pending > 0 ? "warn" : "success"
      );
    } catch (err) {
      showError(err.message || String(err));
      notify(err.message || String(err), "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "▶ 生成验收样例";
    }
  }

  async function onClearRounds() {
    if (!window.confirm("确定清空全部验收轮次记录？已入账检查点不受影响。")) return;
    try {
      const data = await postJson("/api/acceptance/clear", {});
      applyAcceptance(data.acceptance);
      notify("验收记录已清空。", "info");
    } catch (err) {
      notify(err.message || String(err), "error");
    }
  }

  let bound = false;
  function bind() {
    if (bound) return;
    bound = true;
    renderDomainInputs();
    renderStalePill();
    renderLatest();

    $("#accRunBtn").addEventListener("click", onRun);
    $("#accFillDemoBtn").addEventListener("click", () => {
      $$(".acc-domain-input").forEach((input, i) => {
        input.value = DEMO_DOMAINS[i];
      });
      notify("已填入示例离散读数域，可直接生成。", "info");
    });
    $("#accClearDomainsBtn").addEventListener("click", () => {
      $$(".acc-domain-input").forEach((input) => {
        input.value = "";
      });
    });
    $("#accClearRoundsBtn").addEventListener("click", onClearRounds);
  }

  // 暴露给控制台刷新逻辑（app.js 的 fetchState 之后可同步验收状态）。
  window.ACCEPTANCE = {
    refresh: async () => {
      const res = await fetch("/api/acceptance/state", { cache: "no-store" });
      const data = await res.json();
      if (data.ok) applyAcceptance(data.acceptance);
    },
  };

  document.addEventListener("DOMContentLoaded", bind);
  // app.js 在本脚本之前同步执行，DOM 已就绪时直接初始化。
  if (document.readyState !== "loading") bind();
})();
