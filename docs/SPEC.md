# 数据契约与接口规范 (`SPEC.md`)

## 1. 核心领域数据模型

### 1.1 展柜观测记录 (`VitrineObservation`)

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `vitrine_id` | `str` | 展柜唯一编号（`PAD_`/`EMPTY_`/`DUMMY_` 前缀或空白视为占位槽位） |
| `hall_id` | `str` | 所属展厅标识（用于多展厅分片归约与撤回） |
| `inspection_epoch_ms` | `int` | 巡检采样 UTC 毫秒时间戳 |
| `artifact_tier` | `str` | 文物等级（如 `song_yuan_silk`、`tang_hemp_scroll`、`rare_rubbing`、`ming_qing_paper`） |
| `target_rh_pct` | `float` | 目标相对湿度百分比（%） |
| `rh_band_half_width` | `float` | 允许湿度半宽（%，`<= 2.5` 视为超窄湿幅保护对象） |
| `measured_rh_pct` | `float \| None` | 实测相对湿度（支持 `None`/`NaN`/`-999.0` 缺失哨兵） |
| `air_exchange_rate` | `float \| None` | 柜体换气率（次/天） |
| `volume_to_gel_ratio` | `float \| None` | 展柜容积与硅胶装量比（L/kg） |
| `seasonal_temp_span_c` | `float \| None` | 季节温幅（°C） |
| `slot_active` | `bool` | 展位是否激活（默认 `true`） |
| `is_padding` | `bool` | 是否为填充占位槽位（默认 `false`） |

### 1.2 标准化五维特征向量 (`ScaledCandidateVector`)

特征顺序固定为：

1. `air_exchange_rate`（柜体换气率）
2. `rh_deviation_pct`（实测湿度与硅胶标称湿度差值）
3. `volume_to_gel_ratio`（展柜容积比）
4. `seasonal_temp_span_c`（季节温幅）
5. `buffered_capacity_index`（标称调湿缓冲能力指数）

约束规则：

- 缺失哨兵（`None`、`NaN`、`±Inf`、`-999.0`、`-9999.0`、`-99999.0`）不参与均值/标准差拟合，变换结果置为 `0.0` 并置位 `missing_flags`。
- 绝对值超过 `1e12` 或小于 `1e-12`（非零）的极端数值经保号对数尺度压缩后再标准化，避免平方溢出或下溢归零。
- 零方差轴（`std <= 1e-15`）直接输出 `0.0`，不产生除零异常。

## 2. 配置文件契约

- `config/silica_grades.json`：定义 5 种标准调湿硅胶规格及其标称相对湿度、湿幅宽度、缓冲指数与 `safety_margin_rank`（平局裁决优先级）。
- `config/vitrine_limits.json`：定义物理安全边界（换气率、湿偏、温幅、容积比上下限）、受保护珍贵文物等级列表、超窄湿幅阈值及离群降权系数。

## 3. HTTP JSON 接口契约

| 方法与路径 | 状态码 | 请求/响应说明 |
| :--- | :--- | :--- |
| `GET /healthz` | `200` | 返回服务存活状态、SQLite `journal_mode`（文件库为 `wal`）与规则数量 |
| `GET /routes` | `200` | 返回所有注册路由元数据列表 |
| `GET /gallery/db` | `200` | 返回文保库规则列表、检查点总数、已提交与已撤回批次数 |
| `POST /gallery/rules` | `201` / `400` | 请求体含 `rule_epoch`、`description`、可选 `weights` 与 `bias`，初始化 `version_seq=0` 基线快照 |
| `POST /gallery/silica/rank` | `200` / `400` / `409` | 请求体含 `batch_id`、`shard_id`、`rule_epoch`、`observations` 及可选 `expected_version_seq`/`window`；同 `batch_id` 同载荷幂等返回，异载荷或乐观锁版本过期返回 `409`。响应中 `batch_receipt.weights`、`batch_receipt.leaderboard`、`updated_weights` 与 `leaderboard` 均取自同一 `version_seq` |
| `POST /gallery/shards/retract` | `200` / `400` / `404` | 请求体含 `shard_id`、`rule_epoch`、`reason` 与可选 `dry_run`。撤回改为**反事实重建**：精确移除撤回快照中该分片的已提交批次后，从该分片首个批次之前的洁净状态重放其后所有存活批次（含撤回开始后才提交的补报，即使落在同一分片），使权重与榜单同"从未收到这些批次"时严格一致。`dry_run=true` 仅返回重建计划（`plan`）不写入。响应含 `retracted_batch_ids`、`restored_from_version`、`new_checkpoint_version`、`restored_weights`、`restored_leaderboard`。若历史批次缺少重放载荷或未配置重放器，返回 `400` 而不做不安全的回滚 |

> 撤回与补报并发时以单写事务串行化：补报在撤回重建期间照常入账，重建发布时会补放这些批次，因此"账本"与"榜单"始终同版。撤回中断（进程被杀）时整个发布事务回滚，已确认的撤回与补报均不受影响，重启后可安全重试。撤回重建的耗时约为重放存活批次一次，峰值内存与存活批次规模线性相关，不随榜单规模平方膨胀。

## 4. 数值验收与性能指标

- 五态等价对拍（单条、微批、合批、乱序、展厅分片）：分片摘要 SHA-256 严格一致，权重最大残差 `<= 1e-12`，候选规格排序 100% 一致，评分最大残差 `<= 1e-12`。
- `CLI bench`：以 JSON 输出 `num_cases`、`batch_size`、`total_pairs`、`elapsed_ms`、`throughput_cases_per_sec`、`throughput_pairs_per_sec`、`p95_ms`、`peak_kb`（基于 `tracemalloc`）与 `parity_verified`。
- 后续版本计划在 `POST /gallery/silica/rank` 中支持可选的露点预测窗口字段与再生周期元数据透传，保持向后兼容。
