> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 书画碑帖恒湿展柜调湿硅胶规格配对引擎 (`scroll_gel_match`)

面向博物馆书画、碑帖与高敏绢本恒湿展柜的调湿硅胶规格精排与微批分片归约服务。项目仅使用 Python 3.11 标准库，零第三方依赖，支持本机零配置运行单元测试、CLI 诊断、性能压测与 HTTP JSON 接口。

## 快速开始（本机纯 Python 测试与 CLI 探测）

运行全量单元测试（纯标准库 `unittest` 与兼容 `pytest`）：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src pytest -q
```

执行端到端演示、吞吐与内存基准测试、以及故障回放探测：

```bash
PYTHONPATH=src python3 -m scroll_gel_match demo
PYTHONPATH=src python3 -m scroll_gel_match bench --cases 600 --batch-size 16
PYTHONPATH=src python3 -m scroll_gel_match fault-replay
```

启动本地标准库 HTTP 服务：

```bash
PYTHONPATH=src python3 -m scroll_gel_match serve --host 127.0.0.1 --port 8080 --db /tmp/scroll_gel_gallery.sqlite3
```

## 系统架构与独立业务模块

`src/scroll_gel_match/` 下划分为 7 个物理独立子包（单向无环依赖，仅经公开 `contracts` / `service` 衔接）：

- `case_catalog`：展柜微环境观测与调湿硅胶规格目录接入、巡检半开时间窗裁剪、空展位与填充槽位掩码屏蔽、规范键微批切分与展厅分片。
- `rh_scaler`：规则代次锁定的五维特征缩放、缺失哨兵隔离、极端量级稳健映射与零方差保护。
- `desiccant_sum`：多展厅分片确定性归约（规范排序 + 高精度锚点平移二阶矩归约），保证单条、微批、合批、乱序与展厅分片五态一致，并抵御大偏移抵消。
- `mold_guard`：离群展柜密封胶条失效与温湿度探头尖峰分片降权隔离、物理安全界限裁决，以及宋元绢本等超窄湿幅长尾展品保护。
- `bead_ranker`：规则代次锁定的调湿剂规格配对精排模型、正则化梯度微批累积、换版强制清零隔离、梯度范数裁剪与平局确定性排序。
- `gallery_db`：SQLite WAL 持久化文保库，提供规则版本登记、批次幂等去重回执、乐观锁版本冲突检测、单写事务原子提交，以及迟到展厅分片的反事实重放式撤回与崩溃安全发布。
- `humidity_eval`：批前/批后候选规格排序一致性与评分残差对账、五态等价对拍验证器及 `O(N)` 吞吐/P95/`tracemalloc` 内存基准。

## HTTP JSON 接口一览

服务监听默认 `8080` 端口（宿主机映射 `18562`），提供以下业务接口：

- `GET /healthz`：服务健康检查与 SQLite WAL 日志模式状态。
- `GET /routes`：查询全部已注册接口清单。
- `GET /gallery/db`：查询文保库规则版本、检查点与已提交/已撤回批次统计。
- `POST /gallery/rules`：登记新展陈规则代次与基线权重。
- `POST /gallery/silica/rank`：提交展柜微批观测、执行调湿硅胶配对精排并持久化检查点。
- `POST /gallery/shards/retract`：撤回迟到或异常展厅分片，并对其后存活批次（含并发补报）做反事实重放，使权重与榜单同"从未收到这些批次"时一致；支持 `dry_run` 预演。

## 容器化部署（可选）

如需在独立容器中启动 HTTP 服务，可在项目根目录运行单容器编排：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18562/healthz
```
