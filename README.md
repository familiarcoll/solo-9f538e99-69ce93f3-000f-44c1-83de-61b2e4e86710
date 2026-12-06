# 缺陷分类头迁移控制台（Flask + NumPy）

质检训练员调整缺陷标签时，在不丢失原有类别训练成果的前提下迁移多类线性分类头。
内置带 SGD 动量的 softmax 多类线性分类器；网页支持标签增删/重排、带标签编号的
小批样本实训一步、训练结果暂扣、暂扣期间申请迁移、结算后按稳定编号继承权重与动量。

**分类验收样例试算（边缘质检机）**：质检员为 6 项特征分别填写允许的离散读数与本轮
试算额度，控制台用「开跑时已入账的分类头」为每个标签找一组实际判中它的读数组合，
按需懒枚举（不展开全表），自动区分命中 / 不可达 / 待核，并支持新一轮重验旧样例。

## 核心规则

- 每个标签有**稳定编号**（`L1`、`L2`…，单调递增、重排不变号、删除不复用）。
- 标签头 = 有序标签列表 + 权重矩阵 `W`（形状 `(D+1, K)`，末行为偏置）+ 动量缓冲 `M`（同形）。
- 一次实训 = 一个小批（≤64 条，每条 6 个特征）执行一步：
  `g = X_aᵀ(P − Y)/B`，`M ← μ·M + g`，`W ← W − lr·M`。
- 实训结果先进入 **暂扣区（staged）**，检查点 `W/M` 不变。
- 暂扣期间的标签调整只登记为**迁移申请（queued）**，不立即切换。
- 对暂扣步骤执行**提交**：候选 `W/M` 先入账成为“最新入账”状态，随后排队迁移作用其上；
  执行**丢弃**：候选作废，排队迁移直接作用于最后入账的检查点。
- 迁移换版时：保留标签按稳定编号复制 `W/M` 整列（无论怎么重排）；新标签 `W/M`
  全零起步；被删标签的列移除、退出训练。
- 所有写表单携带 `base_revision` / `base_schema_version`；换版或检查点推进后，
  旧表单返回 `409 stale_form` 且不修改检查点。

## 分类验收样例试算规则（边缘质检机）

- 质检员在「⑤ 分类验收样例试算」卡片为 **6 项特征各填一组允许的离散读数**
  （逗号分隔，自动去重并升序）并设置**本轮最多试算的组合数 `max_trials`（额度）**。
- 引擎以**开跑那一刻已入账的分类头**（当前检查点 `W` 与标签列序，**不含暂扣候选步**）
  为每个标签找一组实际 `argmax` 判中它的读数；多个标签 logit 同分时
  **取列序最靠前**的标签（`np.argmax` 的首最大值语义）。
- 组合用 `itertools.product` **懒枚举 + 分块（每块 2048）NumPy 评估**，从不一次性
  展开全表；空间再大（如 50⁶≈156 亿）也只取需要的前若干块。
- 每个标签三种结论：
  - **命中 hit**：找到读数组合，实算到该标签编号；记录读数、命中列与“第几条组合命中”。
  - **不可达 unreachable**：允许组合已**全部试完**，没有任何组合判中它。
  - **待核 pending**：**试算额度先用尽**、空间尚未枚举完且仍未找到。
- 页面列出每个标签的命中样例、结论与**实算条数（含复测）**、组合空间、枚举数与停止原因。
- **新一轮可先重验上一轮命中样例**（默认勾选）：读数仍在本轮允许范围内、且在当前已入账
  头上实算仍命中**原标签编号**才算覆盖（来源标 `reverify`）。**每次复测本身也是一次分类
  实算，同样占用额度**（失配也收费）；读数超域、标签已删除的不收费并注明原因。
- 试算结果绑定开跑时快照的 `revision/schema_version`（**结果归原版**）。之后检查点推进
  （训练入账）或换版（迁移）时，旧轮与旧样例标记 **stale（旧版待重验）**，当前版需重验。
- 验收轮次持久化在独立文件 `data/acceptance.json`（与检查点分离，原子写入），最多保留 30 轮。

## 用 Docker Compose 启动（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

- 容器内 Gunicorn（单 worker + 8 线程），检查点与验收文档持久化在命名卷
  `qc-head-migration-data` 的 `/app/data/checkpoint.json` 与
  `/app/data/acceptance.json`，`docker compose down` 不丢数据；
  加 `-v` 或 `docker compose down -v` 可清除。
- 健康检查：`GET /api/health`。
- 首次启动若无检查点，会写入确定性种子（L1 划痕 / L2 凹陷 / L3 污渍 / L4 裂纹，
  并预置 12 步种子训练，示例批次准确率约 100%），便于立即体验。

在容器内运行端到端验收（会调用 reset，建议对测试实例执行）：

```bash
docker compose exec qc-head-migration \
  python scripts/verify_flow.py --base-url http://127.0.0.1:8000
docker compose exec qc-head-migration \
  python scripts/verify_acceptance.py --base-url http://127.0.0.1:8000
```

## 本地开发运行

需要 Python 3.11+ 与 Flask、NumPy（见 `requirements.txt`）：

```bash
python -m pip install -r requirements.txt
python run.py            # 默认 0.0.0.0:8000，可用 QC_PORT / QC_DATA_DIR / QC_CHECKPOINT 覆盖
```

独立端到端验收（脚本会自行在 8011 端口拉起临时服务、使用临时检查点）：

```bash
python scripts/verify_flow.py          # 迁移控制台 81 项
python scripts/verify_acceptance.py    # 验收样例试算 57 项（自起临时服务 :8015）
```

## 网页操作流程

1. 右/左卡片「标签编排」：添加标签、修改名称、↑/↓ 重排、✕ 删除；点击
   「申请迁移 / 应用标签调整」。
   - 若无暂扣步骤 → 立即换版；
   - 若有暂扣步骤 → 申请排队，状态条提示等待结算。
2. 「小批样本实训一步」：点击「填入示例批次」得到每类 2 条共 8 条样本，
   或手工添加行 / 粘贴 CSV（每行 `标签编号或L编号, 特征1..特征6`）；
   选择学习率与动量后点击训练。结果出现在琥珀色暂扣卡片（含损失/准确率/范数）。
3. 在暂扣卡片上选择「提交入账」或「丢弃暂扣结果」；若有排队迁移，同一请求内
   完成结算 + 换版。
4. 右侧「当前检查点」用 W / M 两个页签查看全部权重与动量（热力底色、列范数、
   悬停看全精度）；「活动与入账日志」记录全部关键动作。
5. 「重置演示检查点」可恢复确定性种子（有确认）。
6. 底部全宽「⑤ 分类验收样例试算」：填 6 项特征的离散读数与试算额度，点
   「生成验收样例」。结果表给出每个标签的命中读数 / 不可达 / 待核、实算条数与
   停止原因；勾选「先重验上一轮命中样例」后，新一轮先复测旧样例（占额度）；
   检查点变更后旧轮显示「旧版待重验」徽标。历轮记录可折叠查看、可一键清空。

## HTTP API（JSON）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 控制台页面（Boot 状态内嵌于页面 JSON） |
| GET | `/api/health` | 健康检查 |
| GET | `/api/state` | 完整检查点状态（标签、W、M、staged、migration_request、events、版本号） |
| POST | `/api/train` | 一步实训并暂扣。体：`base_revision, base_schema_version, features[[6]...], label_ids[...], lr?, momentum?` |
| POST | `/api/staged/commit` | 提交暂扣步；若有排队迁移则随后自动换版 |
| POST | `/api/staged/discard` | 丢弃暂扣步；若有排队迁移则在原检查点上换版 |
| POST | `/api/migration/request` | 提交目标标签列表 `target_labels: [{id?: "L1"|null, name}]`；有暂扣则排队，否则立即切换 |
| POST | `/api/migration/cancel` | 取消排队中的迁移申请 |
| POST | `/api/reset` | 重建确定性种子检查点 |
| GET | `/api/acceptance/state` | 验收样例文档（历轮、当前 head revision/schema、各轮 stale 标记） |
| POST | `/api/acceptance/run` | 跑一轮验收：`domains`（6 个离散读数数组/逗号串）、`max_trials`、`reverify?` |
| POST | `/api/acceptance/clear` | 清空全部验收轮次（不影响检查点） |

错误响应统一为 `{"ok": false, "error": {"code": ..., "message": ...}}`；
版本令牌过期为 `409 stale_form`，状态冲突（如已有暂扣）为 `409 staged_exists`，
参数问题为 `400 validation_error`（验收读数域 / 额度校验同走此码）。

## 目录

```
app/
  classifier.py     # NumPy softmax + SGD 动量（唯一数学实现）
  acceptance.py     # 验收样例试算：懒枚举/分块 argmax、重验、不可达/待核、版本归原
  seed.py           # 确定性种子检查点
  store.py          # 原子 JSON 存储（检查点 + 验收文档共用）
  studio.py         # 状态机：暂扣/排队/结算/迁移继承/版本拒收 + 已入账头快照
  routes.py         # Flask 路由与 JSON API（含 /api/acceptance/*）
  templates/index.html
  static/app.js            # 原生 JS 控制台（无 CDN 依赖）
  static/app-acceptance.js # 验收样例试算卡片（原生 JS 独立模块）
  static/styles.css
scripts/verify_flow.py        # 81 项迁移控制台端到端/数值一致性验收
scripts/verify_acceptance.py  # 57 项验收样例试算端到端验收
Dockerfile / docker-compose.yml / requirements.txt
docs/               # 实测输出存档
DELIVERY.md         # 交付报告（功能、实测结果、待补项）
```
