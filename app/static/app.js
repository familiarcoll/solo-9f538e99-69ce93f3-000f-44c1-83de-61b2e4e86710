/* 缺陷分类头迁移控制台 —— 原生 JS，无外部依赖。
 * 所有写操作都携带页面所持有的 revision / schema_version 令牌；
 * 服务端在换版或检查点推进后会以 409 stale_form 拒收旧表单。
 */
"use strict";

const bootEl = document.getElementById("boot-state");
let S = JSON.parse(bootEl.textContent);
window.S = S; // 供验收样例模块（app-acceptance.js）读取特征名等共享上下文

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));

const fmtNum = (v) => {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  if (Math.abs(n) >= 1000 || (Math.abs(n) !== 0 && Math.abs(n) < 1e-4)) return n.toExponential(2);
  return n.toFixed(4);
};

const fmtTime = (iso) => {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const p = (n) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
};

/* ----------------------------- API helper ----------------------------- */

class ApiError extends Error {
  constructor(message, code, status) {
    super(message);
    this.code = code || "http_error";
    this.status = status || 0;
  }
}

async function api(path, payload = {}) {
  let res;
  try {
    res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (networkErr) {
    throw new ApiError(`无法连接服务：${networkErr.message}`, "network_error", 0);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON error page */
  }
  if (!res.ok || !data || data.ok === false) {
    const err = new ApiError(
      data && data.error ? data.error.message : `请求失败（HTTP ${res.status}）`,
      data && data.error ? data.error.code : "http_error",
      res.status
    );
    throw err;
  }
  if (data.state) applyState(data.state);
  return data;
}

async function fetchState() {
  const res = await fetch("/api/state", { cache: "no-store" });
  const data = await res.json();
  if (data.ok) applyState(data.state);
  return data.state;
}

/* ----------------------------- Toasts / banners ----------------------------- */

function toast(message, type = "info") {
  const stack = $("#toastStack");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.transition = "opacity .3s ease";
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 320);
  }, 4200);
}

function showGlobalStaleBanner(message) {
  $("#globalBanner").innerHTML =
    `<div class="global-alert error" role="alert">
       <strong>旧表单已被拒收：</strong><span>${esc(message)}</span>
       <button type="button" class="btn btn-sm btn-primary" id="reloadBtn">刷新页面</button>
     </div>`;
  $("#reloadBtn").addEventListener("click", () => window.location.reload());
}

function showInlineError(elId, err) {
  const el = document.getElementById(elId);
  el.hidden = false;
  el.textContent = err.message || String(err);
}
function clearInlineError(elId) {
  const el = document.getElementById(elId);
  el.hidden = true;
  el.textContent = "";
}

/* ----------------------------- Label draft ----------------------------- */

// 草稿行：{ id: 稳定编号|null(新增), name, isNew }
let draft = [];
let draftCleanSig = "";
let lastSyncedSchema = S.schema_version;

function draftSignature(rows = draft) {
  return JSON.stringify(rows.map((r) => [r.isNew ? null : r.id, r.name.trim()]));
}

function draftFromState(state) {
  if (state.migration_request && Array.isArray(state.migration_request.target_labels)) {
    return state.migration_request.target_labels.map((t) => ({
      id: t.id || null,
      name: t.name,
      isNew: !t.id,
    }));
  }
  return state.labels.map((l) => ({ id: l.id, name: l.name, isNew: false }));
}

function syncDraftFromState() {
  draft = draftFromState(S);
  draftCleanSig = draftSignature();
  lastSyncedSchema = S.schema_version;
  renderDraft();
}

function renderDraft() {
  const host = $("#labelDraft");
  host.innerHTML = draft
    .map((row, i) => {
      const badge = row.isNew
        ? `<span class="label-id-badge new">新标签 · 提交后分配编号</span>`
        : `<span class="label-id-badge">${esc(row.id)}</span>`;
      return `
      <div class="label-row ${row.isNew ? "new-row" : ""}" data-index="${i}">
        <span class="label-ordinal">${i + 1}</span>
        <input class="label-name-input" data-draft-name="${i}" maxlength="24"
               value="${esc(row.name)}" placeholder="输入缺陷标签名称，例如：锈斑"
               aria-label="第 ${i + 1} 个标签名称">
        ${badge}
        <div class="row-ops">
          <button type="button" class="icon-btn" data-draft-up="${i}" title="上移" ${i === 0 ? "disabled" : ""}>↑</button>
          <button type="button" class="icon-btn" data-draft-down="${i}" title="下移" ${i === draft.length - 1 ? "disabled" : ""}>↓</button>
          <button type="button" class="icon-btn danger" data-draft-del="${i}" title="删除该标签">✕</button>
        </div>
      </div>`;
    })
    .join("");

  $$("[data-draft-name]", host).forEach((input) => {
    input.addEventListener("input", () => {
      draft[Number(input.dataset.draftName)].name = input.value;
      updateDraftDirty();
    });
  });
  $$("[data-draft-up]", host).forEach((btn) =>
    btn.addEventListener("click", () => moveDraft(Number(btn.dataset.draftUp), -1)));
  $$("[data-draft-down]", host).forEach((btn) =>
    btn.addEventListener("click", () => moveDraft(Number(btn.dataset.draftDown), 1)));
  $$("[data-draft-del]", host).forEach((btn) =>
    btn.addEventListener("click", () => {
      const i = Number(btn.dataset.draftDel);
      draft.splice(i, 1);
      renderDraft();
    }));
  updateDraftDirty();
}

function moveDraft(index, delta) {
  const target = index + delta;
  if (target < 0 || target >= draft.length) return;
  const [row] = draft.splice(index, 1);
  draft.splice(target, 0, row);
  renderDraft();
}

function updateDraftDirty() {
  const dirty = draftSignature() !== draftCleanSig;
  $("#draftDirtyPill").hidden = !dirty;
}

/* ----------------------------- Batch editor ----------------------------- */

// 原型向量与后端 seed.py 保持一致（仅用于“填入示例批次”）。
const SEED_PROTOTYPES = {
  L1: [0.82, 0.35, 0.55, 0.90, 0.78, 0.20],
  L2: [0.45, 0.80, 0.42, 0.35, 0.30, 0.85],
  L3: [0.70, 0.55, 0.18, 0.25, 0.62, 0.45],
  L4: [0.60, 0.92, 0.60, 0.95, 0.88, 0.15],
};

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h = Math.imul(h ^ str.charCodeAt(i), 16777619);
  }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function prototypeFor(label) {
  if (SEED_PROTOTYPES[label.id]) return SEED_PROTOTYPES[label.id].slice();
  const rnd = mulberry32(hashString(label.id));
  return Array.from({ length: 6 }, () => 0.2 + rnd() * 0.6);
}
function exampleBatchRows() {
  const rows = [];
  S.labels.forEach((label) => {
    const proto = prototypeFor(label);
    const rnd = mulberry32(hashString(label.id) + 101);
    for (let repeat = 0; repeat < 2; repeat += 1) {
      const x = proto.map((v) => {
        const jitter = (rnd() - 0.5) * 0.12;
        return Math.min(0.98, Math.max(0.02, v + jitter)).toFixed(3);
      });
      rows.push({ labelId: label.id, x });
    }
  });
  return rows;
}

let batchRows = exampleBatchRows();

function renderBatchTable() {
  const head = $("#batchTable thead");
  const body = $("#batchBody");
  const featHeaders = S.feature_names
    .map((name, i) => `<th title="特征 ${i + 1}：${esc(name)}">${esc(name)}<br><span style="font-weight:400;color:#94a3b8">f${i + 1}</span></th>`)
    .join("");
  head.innerHTML =
    `<tr><th class="row-head">#</th><th style="min-width:190px">标签编号</th>${featHeaders}<th style="width:42px"></th></tr>`;

  if (!batchRows.length) {
    body.innerHTML = `<tr><td class="batch-empty" colspan="${S.feature_names.length + 3}">
      暂无样本：点击「填入示例批次」，或「添加样本行」手工录入（每行选择标签编号并填写 6 个特征）。</td></tr>`;
    return;
  }

  const optionsFor = (selectedId) =>
    S.labels
      .map(
        (l, i) =>
          `<option value="${esc(l.id)}" ${l.id === selectedId ? "selected" : ""}>#${i + 1} ${esc(l.name)}（${esc(l.id)}）</option>`
      )
      .join("");

  body.innerHTML = batchRows
    .map((row, i) => {
      const inputs = row.x
        .map(
          (value, fi) =>
            `<td><input class="feat-input" data-row="${i}" data-feat="${fi}" inputmode="decimal"
                value="${esc(value)}" aria-label="第 ${i + 1} 行特征 ${fi + 1} ${esc(S.feature_names[fi])}"></td>`
        )
        .join("");
      return `<tr>
        <td class="row-num">${i + 1}</td>
        <td><select class="label-select" data-row="${i}" aria-label="第 ${i + 1} 行标签编号">${optionsFor(row.labelId)}</select></td>
        ${inputs}
        <td style="text-align:center"><button type="button" class="icon-btn danger" data-remove-row="${i}" title="删除样本行">✕</button></td>
      </tr>`;
    })
    .join("");

  body.querySelectorAll(".feat-input").forEach((input) => {
    input.addEventListener("input", () => {
      batchRows[Number(input.dataset.row)].x[Number(input.dataset.feat)] = input.value;
    });
  });
  body.querySelectorAll(".label-select").forEach((select) => {
    select.addEventListener("change", () => {
      batchRows[Number(select.dataset.row)].labelId = select.value;
    });
  });
  body.querySelectorAll("[data-remove-row]").forEach((btn) => {
    btn.addEventListener("click", () => {
      batchRows.splice(Number(btn.dataset.removeRow), 1);
      renderBatchTable();
    });
  });
}

function parseCsvIntoBatch(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const added = [];
  lines.forEach((line, lineIndex) => {
    const parts = line.split(/[,，\t]/).map((p) => p.trim());
    if (parts.length !== S.feature_names.length + 1) {
      throw new Error(`CSV 第 ${lineIndex + 1} 行应有 ${S.feature_names.length + 1} 列（标签编号 + ${S.feature_names.length} 特征），实际 ${parts.length} 列。`);
    }
    const ref = parts[0];
    let label = S.labels.find((l) => l.id === ref);
    if (!label && /^\d+$/.test(ref)) {
      const ordinal = Number(ref);
      if (ordinal >= 1 && ordinal <= S.labels.length) label = S.labels[ordinal - 1];
    }
    if (!label) throw new Error(`CSV 第 ${lineIndex + 1} 行标签编号 ${JSON.stringify(ref)} 无法识别（可用当前序号 1..${S.labels.length} 或稳定编号 L1…）。`);
    const x = parts.slice(1).map((p, fi) => {
      const n = Number(p);
      if (p === "" || !Number.isFinite(n)) {
        throw new Error(`CSV 第 ${lineIndex + 1} 行特征 ${fi + 1}（${S.feature_names[fi]}）不是有效数字：${p}`);
      }
      return String(n);
    });
    added.push({ labelId: label.id, x });
  });
  batchRows = batchRows.concat(added);
  renderBatchTable();
  return added.length;
}

/* ----------------------------- Status panel ----------------------------- */

function diffTargets(target) {
  const currentIds = new Set(S.labels.map((l) => l.id));
  const targetExisting = target.filter((t) => t.id).map((t) => t.id);
  const removed = S.labels.filter((l) => !targetExisting.includes(l.id));
  return { removed };
}

function stagedCard(st) {
  const mb = st.metrics_before;
  const ma = st.metrics_after;
  const queued = Boolean(S.migration_request);
  return `
  <div class="status-card amber">
    <div class="sc-icon">暂</div>
    <div class="sc-body">
      <h3>实训一步结果已暂扣 · ${esc(st.id)}</h3>
      <p>基于检查点 revision=${st.base_revision}、标签头 v${st.base_schema_version} 计算；批次 ${st.batch_size} 条，lr=${st.lr}，μ=${st.momentum}。
         暂扣期间 <b>当前检查点的 W/M 保持原值</b>。${queued ? "排队的迁移申请将在本步结算后自动切换。" : "可现在提交入账或丢弃。"}</p>
      <div class="metric-chips">
        <span class="metric-chip">损失 <b>${mb.loss.toFixed(4)} → ${ma.loss.toFixed(4)}</b></span>
        <span class="metric-chip">准确率 <b>${(mb.accuracy * 100).toFixed(0)}% → ${(ma.accuracy * 100).toFixed(0)}%</b></span>
        <span class="metric-chip">梯度范数 <b>${st.grad_norm.toFixed(4)}</b></span>
        <span class="metric-chip">动量范数 <b>${st.momentum_norm.toFixed(4)}</b></span>
        <span class="metric-chip">生成于 <b>${fmtTime(st.created_at)}</b></span>
      </div>
    </div>
    <div class="sc-actions">
      <button type="button" class="btn btn-warning" data-action="discard-staged">丢弃暂扣结果</button>
      <button type="button" class="btn btn-success" data-action="commit-staged">✓ 提交入账${queued ? "并切换迁移" : ""}</button>
    </div>
  </div>`;
}

function migrationQueueCard(mq) {
  const { removed } = diffTargets(mq.target_labels);
  const tags = mq.target_labels
    .map((t, i) => {
      if (!t.id) {
        return `<span class="q-tag new">${i + 1}. ${esc(t.name)} · 新标签(从零)</span>`;
      }
      const current = S.labels.find((l) => l.id === t.id);
      const renamed = current && current.name !== t.name ? `（原名 ${esc(current.name)}）` : "";
      return `<span class="q-tag kept">${i + 1}. ${esc(t.name)} · ${esc(t.id)}${renamed}</span>`;
    })
    .join("");
  const removedTags = removed
    .map((l) => `<span class="q-tag removed">删除 ${esc(l.name)} · ${esc(l.id)} 退出训练</span>`)
    .join("");
  return `
  <div class="status-card blue">
    <div class="sc-icon">迁</div>
    <div class="sc-body">
      <h3>迁移申请已排队 · ${esc(mq.id)}</h3>
      <p>标签头目标已登记，但<b>暂不切换</b>：必须等上方暂扣的实训步骤【提交入账】或【丢弃】后才按稳定编号换版。
         保留标签继承最新入账的 W/M，新标签 W/M 全零，删除标签退出训练。</p>
      <div class="queue-target">${tags}${removedTags}</div>
      <div class="metric-chips">
        <span class="metric-chip">申请于 <b>${fmtTime(mq.requested_at)}</b></span>
        <span class="metric-chip">基于 revision <b>${mq.base_revision}</b> / v<b>${mq.base_schema_version}</b></span>
      </div>
    </div>
    <div class="sc-actions">
      <button type="button" class="btn btn-ghost" data-action="cancel-migration">取消迁移申请</button>
    </div>
  </div>`;
}

function renderStatus() {
  const panel = $("#statusPanel");
  const st = S.staged;
  const mq = S.migration_request;
  if (!st && !mq) {
    panel.innerHTML = `
    <div class="status-card gray">
      <div class="sc-icon">✓</div>
      <div class="sc-body">
        <h3>检查点稳定，无在途步骤</h3>
        <p>实训一步的结果会先进入暂扣区；标签调整在没有暂扣步骤时会立即换版。所有写表单都携带版本令牌，换版后旧表单将被拒收。</p>
      </div>
    </div>`;
    return;
  }
  let html = "";
  if (st) html += stagedCard(st);
  if (st && mq) html += `<div class="flow-connector" aria-hidden="true">▼ 迁移申请排队中 —— 结算暂扣步骤后切换 ▼</div>`;
  if (mq) html += migrationQueueCard(mq);
  panel.innerHTML = html;
}

/* ----------------------------- Header / hints ----------------------------- */

function renderHeader() {
  const stagedBadge = S.staged
    ? `<span class="badge" style="background:rgba(245,158,11,.25);border-color:#fcd34d">暂扣中</span>`
    : "";
  const queueBadge = S.migration_request
    ? `<span class="badge" style="background:rgba(96,165,250,.25);border-color:#93c5fd">迁移排队</span>`
    : "";
  $("#versionBadges").innerHTML =
    `<span class="badge">检查点 revision<b>${S.revision}</b></span>
     <span class="badge">标签头版本<b>v${S.schema_version}</b></span>
     <span class="badge">已入账步数<b>${S.step}</b></span>
     <span class="badge">标签数<b>${S.labels.length}</b></span>${stagedBadge}${queueBadge}`;

  $("#trainTokenHint").textContent =
    `表单令牌 base_revision=${S.revision} / base_schema_version=${S.schema_version}`;

  const trainBtn = $("#trainBtn");
  if (S.staged) {
    trainBtn.disabled = true;
    trainBtn.textContent = "已有暂扣结果：请先提交或丢弃后再训练";
  } else {
    trainBtn.disabled = false;
    trainBtn.textContent = "▶ 用该小批实训一步（结果暂扣）";
  }

  const migBtn = $("#submitMigrationBtn");
  migBtn.textContent = S.staged
    ? "申请迁移并排队（结算暂扣步后切换）"
    : "申请迁移 / 应用标签调整（立即换版）";

  $("#migrationRuleNote").textContent = S.staged
    ? "当前有暂扣步骤：提交时先把该步候选 W/M 入账，再把排队的迁移应用到“最新入账”的权重与动量；丢弃时候选作废，迁移直接作用于当前检查点。"
    : "当前无暂扣步骤：提交后立即换版——保留标签按稳定编号复制当前 W/M 列，新增标签 W/M 从零，删除标签的列被移除。";
}

/* ----------------------------- Matrix viewer ----------------------------- */

let matrixTab = "W";

function renderMatrix() {
  const table = $("#matrixTable");
  const matrix = S[matrixTab] || [];
  const rowNames = S.feature_names.concat(["偏置 b（常数 1）"]);
  const k = S.labels.length;

  let maxAbs = 1e-9;
  matrix.forEach((row) => row.forEach((v) => {
    if (Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v));
  }));

  const head =
    `<thead><tr><th class="row-label">特征 ＼ 标签</th>` +
    S.labels
      .map(
        (l, i) =>
          `<th><span class="col-name">${esc(l.name)}</span><span>#${i + 1} · <span class="col-id">${esc(l.id)}</span></span></th>`
      )
      .join("") + `</tr></thead>`;

  const body =
    `<tbody>` +
    matrix
      .map((row, r) => {
        const cells = row
          .map((v, c) => {
            const n = Number(v);
            const ratio = Number.isFinite(n) ? Math.abs(n) / maxAbs : 0;
            const alpha = 0.05 + 0.24 * ratio;
            const bg = Number.isFinite(n) && n < 0
              ? `background:rgba(185,28,28,${alpha.toFixed(3)})`
              : `background:rgba(29,78,216,${alpha.toFixed(3)})`;
            return `<td class="cell" style="${bg}" title="${matrixTab}[${r},${c}] = ${v}">${fmtNum(v)}</td>`;
          })
          .join("");
        return `<tr><th class="row-label">${esc(rowNames[r] || `行 ${r + 1}`)}</th>${cells}</tr>`;
      })
      .join("") + `</tbody>`;

  const norms = Array.from({ length: k }, (_, c) => {
    let sum = 0;
    matrix.forEach((row) => {
      const v = Number(row[c]) || 0;
      sum += v * v;
    });
    return fmtNum(Math.sqrt(sum));
  });
  const foot =
    `<tfoot><tr><td class="row-label">列范数 ‖·‖₂</td>${norms
      .map((n) => `<td>${n}</td>`)
      .join("")}</tr></tfoot>`;

  table.innerHTML = head + body + foot;
  $("#matrixMeta").textContent =
    `${matrixTab} 形状 (${matrix.length}×${k}) · revision ${S.revision} · 入账步数 ${S.step} · 默认 lr ${S.optimizer.lr} / μ ${S.optimizer.momentum}`;
}

/* ----------------------------- Activity log ----------------------------- */

const EVENT_LABELS = {
  "checkpoint-seeded": "种子初始化",
  "seed-train": "种子训练",
  "train-staged": "训练暂扣",
  "train-committed": "训练入账",
  "train-discarded": "暂扣丢弃",
  "migration-queued": "迁移排队",
  "migration-request-updated": "迁移申请更新",
  "migration-switched": "换版切换",
  "migration-applied-immediate": "立即换版",
  "migration-cancelled": "迁移取消",
};

function describeEvent(ev) {
  const d = ev.detail || {};
  switch (ev.type) {
    case "train-staged":
      return `暂扣步 <code>${esc(d.staged_id)}</code>：批次 ${d.batch_size} 条，lr ${d.lr}/μ ${d.momentum}；损失 ${d.loss_before} → ${d.loss_after}，准确率 ${Math.round(d.accuracy_before * 100)}% → ${Math.round(d.accuracy_after * 100)}%，‖g‖=${d.grad_norm}`;
    case "train-committed":
      return `第 <b>#${d.step}</b> 个优化步已入账（revision=${d.revision}）：批次 ${d.batch_size}，提交后损失 ${d.loss_after}，准确率 ${Math.round(d.accuracy_after * 100)}%`;
    case "train-discarded":
      return `丢弃暂扣步 <code>${esc(d.staged_id)}</code>（批次 ${d.batch_size}，候选损失 ${d.loss_after_candidate}）；候选 W/M 未入账，检查点保持原值`;
    case "migration-queued":
    case "migration-request-updated":
      return `迁移申请 <code>${esc(d.request_id)}</code> 已排队：目标 ${d.target_count} 个标签；${esc(d.note || "")}`;
    case "migration-switched": {
      const m = d.migration || {};
      return `标签头换版 v${m.schema_version}（revision=${m.revision}，触发：${d.trigger}）：保留 ${(m.kept || []).join(", ")}；新增 ${(m.added || []).map((x) => `${x.id} ${x.name}`).join("、") || "无"}；删除 ${(m.removed || []).map((x) => `${x.id} ${x.name}`).join("、") || "无"}${m.order_changed ? "；顺序已调整" : ""}`;
    }
    case "migration-applied-immediate": {
      const m = d.migration || {};
      return `标签头立即换版 v${m.schema_version}（revision=${m.revision}）：保留 ${(m.kept || []).join(", ")}；新增 ${(m.added || []).map((x) => `${x.id} ${x.name}`).join("、") || "无"}；删除 ${(m.removed || []).map((x) => `${x.id} ${x.name}`).join("、") || "无"}${m.order_changed ? "；顺序已调整" : ""}`;
    }
    case "migration-cancelled":
      return `排队迁移申请 <code>${esc(d.request_id)}</code> 已取消（目标 ${d.target_count} 个标签）`;
    case "checkpoint-seeded":
      return `${esc(d.message || "种子检查点")}：${(d.labels || []).map((l) => `${l.id} ${l.name}`).join("、")}；预置 ${d.seed_steps} 步种子训练，批次 ${d.batch_size}`;
    case "seed-train":
      return `种子优化步 #${d.step}：损失 ${d.loss_before} → ${d.loss_after}，准确率 ${Math.round(d.accuracy_after * 100)}%`;
    default:
      return esc(JSON.stringify(d));
  }
}

function renderActivity() {
  const list = $("#activityList");
  const events = (S.events || []).slice().reverse();
  list.innerHTML = events
    .map(
      (ev) => `
      <li class="activity-item">
        <span class="activity-time">${fmtTime(ev.at)}</span>
        <span class="activity-type t-${esc(ev.type)}">${esc(EVENT_LABELS[ev.type] || ev.type)}</span>
        <span class="activity-detail">${describeEvent(ev)}</span>
      </li>`
    )
    .join("");
}

/* ----------------------------- State apply ----------------------------- */

function applyState(next) {
  S = next;
  window.S = S;
  renderHeader();
  renderStatus();
  renderMatrix();
  renderActivity();

  // 验收模块的 staleness 依赖当前 revision/schema，同步刷新。
  if (window.ACCEPTANCE && window.ACCEPTANCE.refresh) {
    window.ACCEPTANCE.refresh().catch(() => {});
  }

  // Schema change means the head actually switched: resync the label draft
  // and repair any batch rows whose label id was removed.
  if (S.schema_version !== lastSyncedSchema) {
    syncDraftFromState();
    let repaired = false;
    batchRows.forEach((row) => {
      if (!S.labels.some((l) => l.id === row.labelId)) {
        row.labelId = S.labels[0] ? S.labels[0].id : "";
        repaired = true;
      }
    });
    renderBatchTable();
    if (repaired) toast("换版后部分样本行的旧标签编号已回退到当前首个标签，请核对。", "warn");
  }
}

/* ----------------------------- Actions wiring ----------------------------- */

async function onTrain() {
  clearInlineError("trainFormError");
  const lr = Number($("#lrInput").value);
  const mu = Number($("#momentumInput").value);
  if (!Number.isFinite(lr) || lr <= 0 || lr > 10) {
    showInlineError("trainFormError", "学习率需为 (0, 10] 内的数字。");
    return;
  }
  if (!Number.isFinite(mu) || mu < 0 || mu >= 1) {
    showInlineError("trainFormError", "动量系数需为 [0, 1) 内的数字。");
    return;
  }
  const features = [];
  const labelIds = [];
  for (let i = 0; i < batchRows.length; i += 1) {
    const row = batchRows[i];
    const x = [];
    for (let fi = 0; fi < S.feature_names.length; fi += 1) {
      const raw = String(row.x[fi] ?? "").trim();
      const n = Number(raw);
      if (raw === "" || !Number.isFinite(n)) {
        showInlineError("trainFormError", `第 ${i + 1} 条样本的特征「${S.feature_names[fi]}」不是有效数字。`);
        return;
      }
      x.push(n);
    }
    if (!row.labelId) {
      showInlineError("trainFormError", `第 ${i + 1} 条样本未选择标签编号。`);
      return;
    }
    features.push(x);
    labelIds.push(row.labelId);
  }
  if (!features.length) {
    showInlineError("trainFormError", "样本批为空：请先添加或填入示例批次。");
    return;
  }

  const btn = $("#trainBtn");
  btn.disabled = true;
  btn.textContent = "训练计算中…";
  try {
    const data = await api("/api/train", {
      base_revision: S.revision,
      base_schema_version: S.schema_version,
      features,
      label_ids: labelIds,
      lr,
      momentum: mu,
    });
    const st = data.state.staged;
    toast(`第 1 步实训已完成并暂扣（损失 ${st.metrics_before.loss.toFixed(3)} → ${st.metrics_after.loss.toFixed(3)}）；检查点未改动。`, "success");
  } catch (err) {
    showInlineError("trainFormError", err.message);
    if (err.code === "stale_form") showGlobalStaleBanner(err.message);
    else if (err.code === "staged_exists") toast(err.message, "warn");
  } finally {
    renderHeader();
  }
}

async function onSubmitMigration() {
  clearInlineError("labelFormError");
  const target = draft.map((r) => ({ id: r.isNew ? null : r.id, name: r.name.trim() }));
  if (!target.length) {
    showInlineError("labelFormError", "至少保留一个标签。");
    return;
  }
  const names = new Set();
  for (const t of target) {
    if (!t.name) {
      showInlineError("labelFormError", "存在未命名的标签，请填写名称或删除该行。");
      return;
    }
    if (names.has(t.name)) {
      showInlineError("labelFormError", `标签名称重复：${t.name}`);
      return;
    }
    names.add(t.name);
  }

  const btn = $("#submitMigrationBtn");
  btn.disabled = true;
  try {
    const data = await api("/api/migration/request", {
      base_revision: S.revision,
      base_schema_version: S.schema_version,
      target_labels: target,
    });
    draftCleanSig = draftSignature();
    if (data.action.queued) {
      toast("迁移申请已排队：请先提交或丢弃暂扣的实训步骤，之后才会切换标签头。", "warn");
    } else {
      const m = data.action.migration;
      toast(`标签头已立即切换到 v${m.schema_version}（新增 ${m.added.length} 个，删除 ${m.removed.length} 个）。`, "success");
    }
  } catch (err) {
    showInlineError("labelFormError", err.message);
    if (err.code === "stale_form") showGlobalStaleBanner(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function onStatusAction(action) {
  try {
    if (action === "commit-staged") {
      const data = await api("/api/staged/commit", {});
      if (data.action.migrated) {
        const m = data.action.migration;
        toast(`暂扣步已入账，排队迁移已切换到 v${m.schema_version}：保留 ${m.kept.length} 个编号，新增 ${m.added.length}，删除 ${m.removed.length}。`, "success");
      } else {
        toast("暂扣的实训结果已提交入账（权重与动量已更新）。", "success");
      }
    } else if (action === "discard-staged") {
      const data = await api("/api/staged/discard", {});
      if (data.action.migrated) {
        const m = data.action.migration;
        toast(`暂扣结果已丢弃；排队迁移已在原检查点上切换到 v${m.schema_version}。`, "warn");
      } else {
        toast("暂扣的实训结果已丢弃，当前检查点保持原值。", "warn");
      }
    } else if (action === "cancel-migration") {
      await api("/api/migration/cancel", {});
      syncDraftFromState();
      toast("排队中的迁移申请已取消。", "info");
    }
  } catch (err) {
    toast(err.message, "error");
    if (err.code === "stale_form") showGlobalStaleBanner(err.message);
  }
}

async function onReset() {
  if (!window.confirm("将重建确定性种子检查点：当前权重/动量、暂扣结果、排队迁移和日志都会被清除。确定继续？")) {
    return;
  }
  try {
    await api("/api/reset", {});
    batchRows = exampleBatchRows();
    renderBatchTable();
    syncDraftFromState();
    $("#globalBanner").innerHTML = "";
    toast("已重置为确定性种子检查点（L1–L4，3 步种子训练）。", "success");
  } catch (err) {
    toast(err.message, "error");
  }
}

function bindEvents() {
  $("#addLabelBtn").addEventListener("click", () => {
    draft.push({ id: null, name: "", isNew: true });
    renderDraft();
    const inputs = $$("[data-draft-name]");
    const last = inputs[inputs.length - 1];
    if (last) last.focus();
  });
  $("#discardDraftBtn").addEventListener("click", () => {
    syncDraftFromState();
    toast("标签草稿已放弃，恢复为当前标签头（或排队中的申请目标）。", "info");
  });
  $("#submitMigrationBtn").addEventListener("click", onSubmitMigration);

  $("#addSampleBtn").addEventListener("click", () => {
    batchRows.push({ labelId: S.labels[0] ? S.labels[0].id : "", x: S.feature_names.map(() => "") });
    renderBatchTable();
  });
  $("#exampleBatchBtn").addEventListener("click", () => {
    batchRows = exampleBatchRows();
    renderBatchTable();
    toast(`已填入示例批次：每个当前标签 2 条，共 ${batchRows.length} 条。`, "info");
  });
  $("#clearBatchBtn").addEventListener("click", () => {
    batchRows = [];
    renderBatchTable();
  });
  $("#csvParseBtn").addEventListener("click", () => {
    clearInlineError("trainFormError");
    try {
      const count = parseCsvIntoBatch($("#csvText").value);
      toast(`CSV 解析完成，追加 ${count} 行样本。`, "success");
    } catch (err) {
      showInlineError("trainFormError", err.message);
    }
  });
  $("#trainBtn").addEventListener("click", onTrain);

  $("#statusPanel").addEventListener("click", (event) => {
    const btn = event.target.closest("[data-action]");
    if (btn) onStatusAction(btn.dataset.action);
  });

  $$(".matrix-tabs .tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      matrixTab = tab.dataset.matrix;
      $$(".matrix-tabs .tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderMatrix();
    });
  });

  $("#refreshBtn").addEventListener("click", async () => {
    try {
      await fetchState();
      toast("已从服务端刷新状态。", "info");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("#resetBtn").addEventListener("click", onReset);
}

/* ----------------------------- Boot ----------------------------- */

function init() {
  draft = draftFromState(S);
  draftCleanSig = draftSignature();
  renderHeader();
  renderStatus();
  renderDraft();
  renderBatchTable();
  renderMatrix();
  renderActivity();
  bindEvents();
}

init();
