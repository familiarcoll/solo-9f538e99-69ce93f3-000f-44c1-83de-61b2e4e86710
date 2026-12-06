# 交付报告：缺陷分类头迁移页（Flask + NumPy）

- 交付时间：2026-12-06（同日追加「分类验收样例试算」能力，见 §6）
- 工作目录：`/workspace`（git 仓库，基线提交 `654aaf4`，分支 `main`）
- 交付形态：可运行的 Flask 单页控制台 + NumPy 分类器 + Docker Compose 启动件 + 端到端验收脚本与实测存档
- 改动状态：本轮在既有交付树上**新增/修改**验收样例相关文件（详见 §6.4），**未执行 git commit**（任务未要求提交；需要的话可按仓库约定提交）

---

## 1. 需求逐条对照（完成的功能）

| # | 需求 | 实现位置 | 状态 |
| --- | --- | --- | --- |
| 1 | Flask + NumPy 分类头迁移页 | `app/`（Flask 3.1.1）、`app/classifier.py`（NumPy 2.2.6）、`app/templates/index.html` + `app/static/app.js` | ✅ |
| 2 | 内置带 SGD 动量的多类线性分类器 | softmax 交叉熵 + 动量 `M←μM+g`、`W←W−lrM`；含偏置行；`classifier.py:momentum_step` | ✅ |
| 3 | 网页可增删、重排标签 | 标签草稿编辑器：添加、改名、✕ 删除、↑/↓ 重排、脏标记、放弃草稿；`app.js` 标签卡片 | ✅ |
| 4 | 带标签编号的小批样本实训一步 | 样本表每行 6 特征 + 标签编号下拉（显示 `#序号 名称（稳定编号 Lx）`，提交稳定 id）；支持手工行、每类 2 条示例批次、CSV 粘贴；单批 ≤64；每次请求只走一个优化步 | ✅ |
| 5 | 训练结果可暂扣，检查点不变 | `POST /api/train` 只把候选 `W_after/M_after` 与诊断写入 `state.staged`；`revision` 不推进、`W/M` 不动；页面琥珀色暂扣卡展示损失/准确率/梯度范数 | ✅ |
| 6 | 暂扣期间可申请迁移，提交或丢弃后才切换 | `POST /api/migration/request` 在有 staged 时只写 `migration_request` 排队；`/api/staged/commit`、`/api/staged/discard` 结算后在**同一加锁临界区**内应用排队迁移 | ✅ |
| 7 | 保留标签按编号继承**最新入账**的权重和动量 | 迁移按稳定 id 复制 `W/M` 整列；提交路径先把候选步入账再迁移，故继承的是含本步的最新值；验收用独立复算逐列比对到 `1e-10` | ✅ |
| 8 | 新标签权重和动量都从零起步 | 新 id 单调分配（`L5` 起，不复用），新列在 `W` 与 `M` 中均为全零；页面矩阵与列范数可见 `0.0000` | ✅ |
| 9 | 删掉的标签退出训练 | 目标列表不含的旧 id 列被移除；训练/迁移接口对未知 id 返回 400；换版后前端自动修复引用已删编号的样本行 | ✅ |
| 10 | 页面可查当前权重和动量 | W/M 页签矩阵（7 行 × K 列，热力底色、悬停全精度、列 L2 范数、形状/版本元信息）；`GET /api/state` 返回完整数组 | ✅ |
| 11 | 换版后拒收旧训练表单，当前检查点保持原值 | 每个表单带 `base_revision/base_schema_version`；不匹配返回 `409 stale_form` 且不写状态；验收断言被拒后状态文档逐字节（排序 JSON）一致 | ✅ |
| 12 | Docker Compose 启动 | `Dockerfile`（python:3.12-slim + gunicorn + healthcheck）、`docker-compose.yml`（8000 端口、命名卷持久化、健康检查）、`.dockerignore`、`requirements.txt` | ✅（文件齐备；本机沙箱无 Docker 引擎，未实际 build/up，见 §4 待补项） |
| 13 | 交付前核对改动、试跑两种迁移、写明功能/实测/待补 | 见 §3 实测与 §5 核对；本报告 + `docs/verify-output.txt` + `docs/ui-dom-output.txt` | ✅ |

### 关键状态机

```
GET /                         渲染控制台（Boot JSON 内嵌完整状态 + 版本令牌）
POST /api/train ──► staged（暂扣；checkpoint W/M/revision 不变）
                      │
                      ├─ POST /api/migration/request ──► migration_request 排队（head 不变）
                      │
                      ├─ POST /api/staged/commit
                      │     候选 W/M 入账（step+1, revision+1）
                      │     └─ 若有排队申请：apply_migration（按 id 继承/零初始化/删除）
                      │              schema_version+1, revision+1，清空 staged/request
                      │
                      └─ POST /api/staged/discard
                            候选作废（日志留痕，W/M/step 不变）
                            └─ 若有排队申请：对“最后入账检查点”apply_migration
无 staged 时 POST /api/migration/request ──► 立即 apply_migration（换版）
POST /api/migration/cancel ──► 仅取消排队申请
POST /api/reset ──► 重建确定性种子检查点
```

并发与持久化：`Studio` 内 `threading.RLock` 串行化全部读-改-写；`JsonCheckpointStore`
先写 `checkpoint.json.tmp` + `fsync` 再 `os.replace` 原子落盘。Compose 固定
**1 个 Gunicorn worker + 8 线程**，单文件检查点 + 进程内锁即为并发边界；
命名卷 `/app/data` 持久化。

---

## 2. 启动方式

### Docker Compose（交付要求的主路径）

```bash
docker compose up --build        # 首次构建并启动
# 浏览器打开 http://localhost:8000
docker compose logs -f
docker compose down              # 停止；命名卷保留检查点
docker compose down -v           # 同时删除检查点卷（恢复种子）
```

### 本地（本次实测使用的路径）

沙箱系统 Python 3.11.2 无 pip/venv，实测时用 get-pip 引导后把
`Flask==3.1.1 numpy==2.2.6` 安装到隔离目录 `/tmp/qc-pylibs`，以
`PYTHONPATH=/tmp/qc-pylibs:/workspace python3 run.py` 启动；正式环境按
`requirements.txt` 安装即可（另含 `gunicorn==23.0.0` 供容器使用）。

```bash
python -m pip install -r requirements.txt
python run.py                    # 0.0.0.0:8000；QC_PORT / QC_DATA_DIR / QC_CHECKPOINT 可覆盖
python scripts/verify_flow.py    # 自起临时服务（:8011 + 临时检查点）跑 81 项验收
```

---

## 3. 实测结果（均为本轮真实运行输出）

### 3.1 端到端 + 数值一致性验收：**81 通过 / 0 失败**

命令：`PYTHONPATH=/tmp/qc-pylibs:/workspace python3 scripts/verify_flow.py --port 8011`
完整存档：`docs/verify-output.txt`（脚本自动拉起 `run.py` 子进程、等待健康检查、
用 urllib 打真实 HTTP，并 `import app.classifier` 独立复算优化步）。

覆盖与关键实测结论：

- **场景 0（9 项）**：`/` 200 且含核心文案与 Boot 数据；`app.js`/`styles.css` 200；
  `/api/health` 正常；种子标签 `[L1 划痕, L2 凹陷, L3 污渍, L4 裂纹]`；
  `W/M` 形状 `(7,4)`（6 特征+偏置）；`revision=1/schema=1/step=12`（确定性种子
  预置 12 步动量训练，种子 24 批准确率约 88%，`max|M|≈0.70`，确有训练成果可继承）；
  种子动量非零。
- **场景 A 提交后迁移（23 项）**：8 条带编号批次训练一步，按同一 NumPy 实现复算的
  候选指标为损失 `1.1081 → 1.0770`、批次准确率 `88% → 100%`（A6 断言损失下降）；
  暂扣期间 `W/M` 与 `revision` 完全不变；提交迁移目标
  `[L2 凹陷, L1 划痕, 新标签 锈斑, L3 污渍]`（删 L4、重排、新增），
  排队期间头仍是 L1..L4；`commit` 同一请求完成入账+换版，结果顺序
  `[L2,L1,L5,L3]`、`revision 1→3`、`schema 1→2`、`step 3→4`。
  继承比对（容差 1e-10）：新列 0 的 W/M 与**脚本独立复算的候选步**
  `momentum_step(S0.W, S0.M, batch, …)` 按旧编号列精确相等；
  L5 的 W/M 全零；L4 列消失；日志含 `train-committed`、`migration-switched`。
- **场景 B 丢弃后迁移（12 项）**：另一批次训练暂扣后排队目标
  `[L4,L3,L2,L1 + 新标签 毛刺]`；`discard` 后顺序 `[L4,L3,L2,L1,L5]`，
  `step` 仍为 3（候选未入账），`revision 1→2`（仅换版一次）；
  保留标签各列与**训练前原检查点** `S0.W/S0.M` 精确相等（证明候选被丢弃）；
  L5 全零。
- **场景 C 旧表单拒收（7 项）**：在 v2 检查点上重放 `base_revision=1/schema=1`
  的训练与迁移表单，均返回 `409 {"code":"stale_form",...}`；
  拒收前后 `GET /api/state` 的排序 JSON **完全一致**（C4）；
  当前令牌训练可暂扣，重复训练被 `409 staged_exists` 拒绝；清理丢弃正常。
- **场景 D 立即迁移/取消/校验（12 项）**：无暂扣时迁移立即生效；新 L5 零列；
  可对含 L5 的批次实训；暂扣中重排申请可取消且头不变；丢弃后 W 保持迁移检查点；
  未知标签 id、未知迁移 id、缺令牌、特征维度错、目标编号重复均返回 `400 validation_error`。
- **场景 E 持久化重启（6 项）**：检查点 JSON 原子落盘且文档状态正确；
  重启子进程后状态恢复；**在途的 staged + 排队迁移也能跨重启恢复**，
  页面 Boot JSON 内嵌在途状态；重启后丢弃仍能触发切换并分配 L5。

最终输出：

```
########################################################################
结果：81 通过 / 0 失败
全部验收检查通过 ✅
```

### 3.2 真实浏览器 DOM 点击流程（jsdom 26 + Node 22，对运行中的 Flask 服务）：**32 通过 / 0 失败**

脚本（在 `/tmp/qc-jsdom/dom_flow.mjs`，未放入交付树；输出存档
`docs/ui-dom-output.txt`）用 jsdom 加载真实 `http://127.0.0.1:8000/` 并执行
`app.js`，注入 fetch 垫片后模拟用户点击：

1. 首屏 4 个标签草稿行、示例批次 8 行、W 矩阵 7×4、日志 ≥4 条、稳定态卡片；
2. 点「实训」→ 琥珀暂扣卡出现、指标可见、训练按钮禁用、无前端错误；
3. 草稿中删除「裂纹」、把「凹陷」上移、添加并命名「锈斑」→ 脏标记与排队文案正确；
4. 点「申请迁移」→ 蓝色排队卡列出锈斑（新）与裂纹（删除样式）；
5. 点「提交入账并切换迁移」→ 矩阵列头变为
   `[凹陷(L2), 划痕(L1), 污渍(L3), 锈斑(L5)]`，无「裂纹」；
   L5 整列 W 显示 `0.0000`、列范数 `0.0000`；徽标 `revision=3 / v2`；
   日志出现「换版切换」；
6. 再训练→点「丢弃暂扣结果」→ 回到稳定态且日志出现「暂扣丢弃」；
7. 切到 M 页签正常；全程无未捕获脚本错误。

```
UI 测试结果：32 通过 / 0 失败
```

### 3.3 交付前静态核对

- `python3 -m py_compile` 对 `run.py`、`app/*.py`、`scripts/verify_flow.py` 全部通过；
- `node --check app/static/app.js` 通过（Node v22.23.4）；
- `docker-compose.yml` 经 PyYAML 解析通过：服务 `qc-head-migration`，
  端口 `8000:8000`，卷 `qc-checkpoint-data:/app/data`；
- Flask test client 冒烟：`/api/health` 200、`/` 200（9.5KB，含中文）、
  静态资源 200、初始状态形状正确；
- 手工启动 `run.py` 期间服务日志无 500/Traceback（jsdom 全流程请求均 200）；
- 按容器 CMD 形态用 `gunicorn==23.0.0 --workers 1 --threads 8 app.wsgi:app`
  实际启动验证：worker 正常 Boot，`/api/health`、`/`、`/api/state` 均 200；
- 错误路径核对：未知页面返回 HTML 404、未知 `/api/*` 返回 JSON 404、
  `GET /api/train` 返回 JSON 405、非法 JSON 体返回 400；
- 注入核对：把含 `</script><x>` 的标签名经迁移接口写入后，页面 Boot JSON 经
  `tojson` 以 `</>` 转义、可 `JSON.parse` 原样往返，HTML 中不存在
  可 breakout 的原始串；前端渲染另有 `esc()` 转义；
- 交付树内 `data/` 仅含 `.gitkeep`，实测检查点全部写在 `/tmp` 临时目录，
  不会把运行期数据带入交付；`__pycache__`、`.venv`、`checkpoint.json` 均已在 `.gitignore`。

---

## 4. 待补项 / 已知限制（如实说明）

1. **Docker Compose 未在本沙箱实际执行**：环境内没有 `docker`/`docker compose`
   二进制、没有 `/var/run/docker.sock`、无 podman/nerdctl/buildah 等运行时，
   且当前用户无 sudo/root，无法安装或启动引擎。`Dockerfile` 与
   `docker-compose.yml` 按标准写法交付并通过 YAML/配置层面核对，应用本身已用
   同版本 Flask/NumPy 在真实 HTTP 下完整实测。**需在有 Docker 的环境执行
   `docker compose up --build` 做首次镜像构建与启动确认**（预期 `python:3.12-slim`
   拉取 + pip 安装约 1–3 分钟；健康检查 `/api/health`）。
2. **单实例单用户工具**：状态集中在一个 JSON 检查点文件，Compose 刻意用
   1 worker + 线程锁；未做登录鉴权、CSRF、多副本/多进程共享存储。若未来要
   多副本，需要把检查点迁到 SQLite/Postgres 或加文件锁跨进程方案。
3. **特征与数据为演示规模**：固定 6 维质检特征（面积/长宽比/灰度均值/边缘强度/
   纹理粗糙度/圆度），示例批次与种子为确定性合成数据；尚未接入真实缺陷图像或
   特征管线，也没有样本持久化/数据集管理（批次只存在于暂扣记录与浏览器表格）。
4. **前端排序用 ↑/↓ 按钮**（稳定、可测试），未做 HTML5 拖拽排序；未提供
   浏览器截图/视觉回归（用 jsdom 点击与 DOM 断言替代了真实浏览器渲染）。
5. **验收脚本会调用 `/api/reset`**：对它自起的临时实例或 `--base-url` 指定的
   测试实例运行是安全的；不要对正在使用的生产检查点直接跑（会重建种子）。
   项目尚未引入 pytest/CI，`scripts/verify_flow.py` 即是端到端回归脚本，
   后续可加 GitHub Actions 与 `docker compose` 下的自动化。
6. 未做深度安全审计（输入校验已覆盖类型/维度/范围/枚举，但未做速率限制、
   审计签名等）；页面为中文单语言，未做 i18n。
7. 按要求本轮未创建 git 提交；所有改动目前在工作区未跟踪状态，等待确认后可提交
   （提交信息会按规范附带 Co-Authored-By 行）。

---

## 6. 分类验收样例试算（本轮新增，边缘质检机可直接试跑）

### 6.1 需求逐条对照

| # | 需求 | 实现位置 | 状态 |
| --- | --- | --- | --- |
| 1 | 控制台填 6 项特征各自允许的**离散读数** + 本轮最多试算组合数 | `app/acceptance.py:parse_domains/parse_budget`；页面 `app-acceptance.js` 读数表 + 额度输入 | ✅ |
| 2 | 用**开跑时已入账的分类头**为每个标签找一组实际判中它的读数 | `Studio.booked_head_snapshot()`（只取已入账 W/列序，显式排除 staged 候选）；`AcceptanceService.run_round` 开跑即快照 | ✅ |
| 3 | **同分取列序靠前**的标签 | `np.argmax`（首最大值）；`verify_acceptance.py` 用等偏置构造永久并列断言取列 0 | ✅ |
| 4 | 页面列出**命中样例和实算条数** | 结果表逐标签给读数/命中列/“第几条组合命中”，徽标给 `trials_used`（含复测）/空间/枚举数/停止原因 | ✅ |
| 5 | 所有允许组合都无法命中 → **不可达**；额度用尽无结论 → **待核** | 空间枚举完仍无命中标 `unreachable`；预算先用完且空间未尽标 `pending`（`stop_reason` 三态） | ✅ |
| 6 | 新一轮可**先重验旧样例**：读数仍在允许范围且实算命中**原标签编号**才算覆盖 | 开跑先跑 recheck：域内 + 当前头 argmax==原标签列才 `reverify` 覆盖；超域/删标签注明且不收费 | ✅ |
| 7 | **复测也占额度** | 每次复测（含失配）`trials_used += 1`；断言 `trials_used == 复测次数 + 枚举数` | ✅ |
| 8 | 试算中检查点变了，**结果归原版，当前版需重验** | 轮次绑定开跑快照 `head_revision/head_schema_version`；快照装饰器按当前检查点计算 `stale`，页面显示「旧版待重验」 | ✅ |
| 9 | 组合量大时**按需取值，避免一次展开全表** | `itertools.product` 生成器 + 每块 2048 条 NumPy 向量化；实测 50⁶≈156 亿空间 0.04s 返回，仅算所需块 | ✅ |
| 10 | Docker Compose 启动，网页可生成和重验 | 复用既有 Compose（新文件随 `COPY app/scripts` 进镜像）；网页卡片可生成、可勾选重验 | ✅（配置层核对通过；沙箱无 Docker 引擎，见 §4 与 6.5） |
| 11 | 完工前核对改动，试跑不可达、额度耗尽、重验，写清功能/实测/待补 | 见 §6.3、§6.4、§4；新增 `docs/acceptance-*.txt` 实测存档 | ✅ |

### 6.2 关键设计

- **独立文档、不动检查点状态机**：验收轮次写在 `data/acceptance.json`（`JsonCheckpointStore`
  原子落盘），与 `checkpoint.json` 分离；原 81 项迁移/暂扣/换版逻辑零改动、回归全绿。
  验收动作只向活动日志追加 `acceptance-round / acceptance-cleared` 事件，**永不修改 W/M**。
- **试算口径**：`logits = [x,1]·W`，`argmax` 决定标签；分块 `classify_chunk` 一次算 2048 行。
- **额度语义**：`max_trials` 同时约束「复测次数 + 枚举条数」；命中全部标签即提前停
  （`all_labels_hit`），避免无谓试算。
- **轮次保留**：最多 30 轮，新轮在前；`round_seq` 持续累加不复用。
- **并发**：`AcceptanceService` 自带 `RLock`，与 Studio 的锁各自独立；Gunicorn 单 worker
  多线程下线程安全。

### 6.3 实测结果（均为本轮真实运行）

1. **专用端到端验收 `scripts/verify_acceptance.py`：57 通过 / 0 失败**
   （脚本自起临时服务、临时 `checkpoint.json`/`acceptance.json`，并用 NumPy 对已入账 W
   独立复算每个命中样例的 argmax）。覆盖：页面/静态资源/空文档、全标签命中 + 独立复算 +
   同分列序、重验覆盖/复测占额/超域不收费/删标签、额度=1→待核、单点空间→3 个不可达、
   暂扣候选不参与、提交后旧轮 stale、新轮绑当前版、50⁶ 大空间懒枚举 0.04s、9 类输入校验
   400、混用类型去重升序、重启持久化、30 轮上限。存档 `docs/acceptance-verify-output.txt`。
2. **真实浏览器 DOM 点击（jsdom 26 + Node 22 对运行中的 Flask）：29 通过 / 0 失败**，
   存档 `docs/acceptance-ui-dom-output.txt`。模拟：读数表 6 框预填、清空/示例、生成一轮、
   额度=1 出「待核」、单点空间出「不可达」、空读数内联报错、第二轮「复测覆盖」徽标与统计、
   全程无未捕获脚本错误。
3. **原迁移控制台回归 `scripts/verify_flow.py`：81 通过 / 0 失败**（无回归）。
4. **容器形态核对**：按 Dockerfile CMD 用
   `gunicorn --workers 1 --threads 8 app.wsgi:app` 实启，`/api/health`、`/`、
   `/api/acceptance/state` 均 200，跑一轮 4 标签全命中；`docker-compose.yml` 经 PyYAML
   解析通过（服务 `qc-head-migration`、命名卷 `qc-head-migration-data`，新文件随镜像内置）。
5. **手工接口实测要点**（真实 HTTP）：
   - 示例读数域（4⁶=4096）首块即 4 标签全命中，`trials_used=2048`，独立复算 argmax 全对；
   - 重验同域额度 10：复测 4 次全盖、`trials_used=4`、枚举 0、来源全为 `reverify`；
   - 大头训练 6 步后重验：`attempted=4 / covered=2 / mismatch=2`，失配照样各扣 1 次后恢复枚举；
   - 额度=1（4096 空间）：`hit=1 / pending=3 / unreachable=0`，`budget_exhausted`；
   - 单点空间：`hit=1 / unreachable=3 / pending=0`，`space_exhausted`；
   - 训练入账后旧轮 `stale=true`（结果归原版 revision=1），换版后按 schema 同样判 stale。

### 6.4 本轮改动文件清单

新增：

- `app/acceptance.py`：验收试算引擎（域解析、懒枚举分块、重验、三态结论、stale 装饰、独立存储）
- `app/static/app-acceptance.js`：验收卡片前端（原生 JS 独立模块，带 toast 兜底）
- `scripts/verify_acceptance.py`：57 项端到端验收
- `docs/acceptance-verify-output.txt`、`docs/acceptance-ui-dom-output.txt`：实测存档

修改：

- `app/studio.py`：新增 `booked_head_snapshot()` 与 `record_event()`（公开方法，不破坏既有接口）
- `app/__init__.py`：装配 `AcceptanceService` 与 `QC_ACCEPTANCE` 路径
- `app/routes.py`：新增 `GET /api/acceptance/state`、`POST /api/acceptance/run|clear` 与 `AcceptanceError` 处理
- `app/templates/index.html`：新增「⑤ 分类验收样例试算」全宽卡片与 acceptance boot 脚本
- `app/static/app.js`：暴露共享 `window.S`，状态刷新时联动验收模块；其余逻辑不变
- `app/static/styles.css`：验收卡片样式
- `.gitignore` / `.dockerignore`：忽略运行期 `data/acceptance.json(.tmp)`
- `README.md`：规则、网页流程、API 表、目录、验收命令

### 6.5 待补项（验收能力相关）

1. 沙箱无 Docker 引擎，`docker compose up --build` 未在本机实跑；已用同版本
   Flask/NumPy/Gunicorn 真实 HTTP 实测，需在有 Docker 的环境做首次镜像构建确认。
2. 验收试算为单实例工具，未做多副本分布式额度协调；当前 1 worker + 线程锁已足够。
3. 读数域目前按标量离散值精确匹配去重；未支持区间/步长自动生成（可作为后续增强）。
4. 历轮最多保留 30 轮（环形截断），未提供单轮导出/下载 JSON（接口已返回完整结构，可后加）。

---

## 5. 复现实验的最短路径

```bash
# 方式一：Docker（在具备 Docker 的机器上）
docker compose up --build
curl -s http://127.0.0.1:8000/api/health
docker compose exec qc-head-migration \
  python scripts/verify_flow.py --base-url http://127.0.0.1:8000        # 注意会 reset 检查点
docker compose exec qc-head-migration \
  python scripts/verify_acceptance.py --base-url http://127.0.0.1:8000  # 验收样例 57 项

# 方式二：本地（本次实测方式）
python -m pip install -r requirements.txt
python scripts/verify_flow.py          # 81 项，自起临时服务
python scripts/verify_acceptance.py    # 57 项，自起临时服务 :8015
# 另开终端：python run.py 后浏览器访问 http://localhost:8000 手工体验
```

实测存档：`docs/verify-output.txt`（81/0）、`docs/ui-dom-output.txt`（32/0）、
`docs/acceptance-verify-output.txt`（57/0）、`docs/acceptance-ui-dom-output.txt`（29/0）。
