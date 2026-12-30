# M4 长序列与全库召回实施计划

> **执行方式**：用 superpowers:executing-plans 或 superpowers:subagent-driven-development 逐任务实现，每个任务先写失败测试。步骤用 `- [ ]` 跟踪。合并前用 `/code-review` 审整个分支。

**目标**：在 KuaiRand-1K 上回答两个问题：历史序列多长才有收益、到多长不再有收益；在 437 万视频的全库里，双塔召回比热门和 ItemCF 好多少，好在哪类视频上。

**做法**：先把 1K 接入现有的 01–03 流程并单独审计。序列部分把全部普通流量存成一张事件表，每条样本只记三个位置，训练时在 GPU 上取窗口，网络沿用 M2 单塔。召回部分以（用户，天）为一次查询，对全库精确检索，按热度和新旧分桶评估，再单独比较 Faiss HNSW 与精确检索。

**技术栈**：沿用 Polars、PyTorch、OmegaConf、scipy（scikit-learn 自带依赖）；新增 `faiss-cpu`，以及只在 Colab 上安装的 `sentence-transformers`。

**设计依据**：`docs/superpowers/specs/2026-12-24-kuairand-feed-rec-design.md` 第 4、5、6.3、6.4、7、10 节。

**起点**：从 `main`（`27f740e`，已含 M3）新建分支 `feat/m4-sequence-recall`。

**结构**：Task 1–3 是公共数据；Task 4–5（序列）与 Task 6–10（召回）互不依赖，可以各自完成；Task 11–13 汇总。

## 写计划前核实的数据

| 事实 | 数值 | 来源 | 对方案的影响 |
|---|---|---|---|
| 1K 规模 | 1,000 用户，4,369,953 视频，普通流量 11,713,045 条，随机流量 43,028 条 | 官方 README | 人均约 1.17 万条；每个视频平均约 2.7 条 |
| 1K 压缩包 | 1,135,436,720 字节，MD5 `6b0b9c8222d67fcd4c676218edca3f1f` | Zenodo 10439422 | 写入 `download.py` |
| 文案表 | 3,222,932,768 字节，MD5 `9fd4e7587ffd0c8dc289d013858fb229`，列为 `final_video_id, caption, show_cover_text, duration` | Zenodo 18159199 | 与类目表、1K 日志相加约 9 GB，不能放进 Drive |
| 特征管线内存峰值 | 1/10 规模的模拟数据实测 1.74 GB，线性外推约 17 GB | 本机实测 | `03` 必须用高内存运行时 |
| 滚动表大小 | 同上，合计约 0.47 GB，外推约 4.7 GB | 本机实测 | 训练脚本不加载滚动表 |
| 单行 `transform` | 0.12 秒，外推约 1.2 秒 | 本机实测 | 数据契约中的逐行一致性检查约半分钟，不用改 |
| 窗口检索（`select_window`） | 批大小 4096、窗口 1000 时 CPU 约 11 毫秒；窗口 50 时结果与「最近 50 条」相同 | 本机实测 | 不必预先存每条样本的序列 |
| ItemCF 分解算法 | 与直接计算物品相似度的结果相差不超过 1e-14；100 个用户一天约 2 秒 | 本机实测 | 不必物化物品相似度矩阵 |
| 文案模型 | `BAAI/bge-small-zh-v1.5`，提交 `7999e1d3359715c523056ef9478215996d62a620`，MIT 许可 | Hugging Face | 固定版本 |

模拟数据的热度分布是假设的，外推值只用来选运行时，不写进报告。1K 的单列 `tab`、历史长度、冷视频占比都还不知道，由 Task 3 的审计给出。

## 相对设计文档的细化

1. **DIN 与 SIM 用同一条检索规则。** 在最近 L 条历史里先取与候选同一级类目的，再用最近的其他历史补满 50 条。L=50 时它就是「最近 50 条」，即 DIN；L=200 和 1000 就是硬检索 SIM。这样三者只差历史跨度。若 SIM 只取同类目、不补满，进入注意力的条数会不同。
2. **「无序列」用同一个网络，历史置空。** 参数量完全相同，差异只来自历史信息。
3. **序列实验只做长播。** 它与召回的正样本、M3 的主指标一致。
4. **召回要排除两类视频**：用户在查询日之前见过的，以及查询日还没有上传的。1K 的视频库由整个月的曝光构成，库里有未来才上传的视频，不排除就等于泄露。
5. **负样本也不能用未来视频。** 均匀负样本只从训练期末已可用的视频中抽，否则模型会学到「训练期没出现过的视频都是负的」。
6. **困难负样本作为单独的成对损失项**，不并入 softmax：均匀采样的负样本经 logQ 纠偏后分数会抬高约 15，未纠偏的困难负样本混在一起几乎不起作用。
7. **文案向量只在双塔中消融。** 长尾视频缺的是 ID 信息，召回最能看出文案的作用；精排不再加一组。
8. **HNSW 只与精确检索比较重合度、内存和耗时**，不做过滤。带「已看过」过滤的在线检索留给 M5。

## 实验组

**序列**（目标 `long_view`，每组 3 个种子，共 15 个网络）

| 组 | 历史 | 说明 |
|---|---|---|
| `seq0` | 空 | 与其他组同一网络 |
| `seq50` | 前一天及以前的最近 50 条 | DIN |
| `seq200` | 前一天及以前的最近 200 条中检索 50 条 | SIM |
| `seq1000` | 前一天及以前的最近 1000 条中检索 50 条 | SIM |
| `seq50_rt` | 当前曝光之前已播完的最近 50 条，含当天 | 实时对照，单独列表，不进长度曲线 |

**召回**

| 组 | 说明 | 种子 |
|---|---|---|
| `pop` | 前 3 天长播用户数最多的视频 | 无随机性，记为 0 |
| `itemcf` | 带时间衰减的 ItemCF，衰减系数在验证集上选 | 同上 |
| `tt` | 双塔，in-batch 负样本加全库均匀负样本，都做 logQ 纠偏 | 3 个 |
| `tt_text` | `tt` 的物品塔加 64 维文案向量 | 3 个 |
| `tt_hard` | `tt` 加「曝光未长播」的成对损失 | 3 个 |

## 判定规则（看测试结果之前定好）

单个差值的判定沿用 M3 的 `verdict`：95% 用户 bootstrap 区间不含 0，且全部种子严格同向，才写「有效」或「更差」；区间不含 0 但种子不同向写「不稳定，不下结论」；其余写「无显著差异」。

- **序列主指标**：普通流量测试段的长播 GAUC。依次比较 `seq50 - seq0`、`seq200 - seq50`、`seq1000 - seq200`。
- **序列主结论**由三段的判定得出：

| 三段判定 | 主结论 |
|---|---|
| 全部有效 | 到 1000 条仍有收益，未见上限 |
| 前面连续若干段有效，之后都不是有效 | 收益到 L 条为止，L 为最后一个有效段的终点 |
| 全部不是有效 | 未见序列收益 |
| 其他（不是有效的段之后又出现有效） | 收益不随长度单调，只列各段差值 |

- **实时序列**：先做打乱检验（Task 5）。检验区间不含 0.5 时，`seq50_rt` 的 GAUC 旁注明「含统计偏差，不作结论」，不论它高还是低。
- **召回主指标**：测试段 Recall@200，每个（用户，天）等权。主要比较 `tt - itemcf`。`tt - pop`、`tt_text - tt`、`tt_hard - tt`、NDCG@50、Recall@50、各分桶都是次要结果。
- 随机流量上的序列结果样本太少，只列数字，不下结论。
- 未做多重比较校正，报告里注明。无效也照实写。

## 全局约束

- `configs/base.yaml` 的 `features`、`net`、`single` 三段不增删任何键，`SPLIT_FILTERS` 不改，否则 M1–M3 的运行全部失效。`tests/test_results_m2.py` 中锁定的哈希必须保持通过。
- 1K 使用独立的 `work_dir`（Drive 上的 `feedrec-1k`），不与 Pure 共用：两者的 `interim/` 文件同名。
- 序列、滚动统计、召回历史和真实长播都只用普通流量。随机流量只用于两处：召回时算作「用户已看过」，序列实验另在随机测试段上列数字。
- 默认历史截止到前一天；词表、PCA、频次、均匀负样本池只用 4/24 及以前的数据。
- 当次曝光的结果只能作标签；历史曝光的结果可以作序列特征。
- 早停、选参只看 `valid`；测试段只跑一次。
- 1K 只有 1,000 个用户，不说明对新用户的泛化；召回率是在「这 1,000 人看过的视频」里算的，不代表线上召回率。这两条写进报告。
- LightGBM、torch、faiss 三者两两不在同一进程。
- 文档字符串、日志、注释用中文；库代码用 `get_logger`；新配置写入 `configs/base.yaml`；所有写入原子化，已完成的运行跳过。

## 审查重点

1. 批大小 4096、只有 1,000 个用户，同一批里平均每个用户有 4 条正样本：它们不能互为负样本。别人的正样本或均匀负样本若恰是该用户在其他批次的正例，也不能作负样本。（Task 9）
2. 推荐结果里出现用户已看过或当天还没上传的视频：三种召回都不允许。（Task 6、7、9）
3. 用户在查询日之前没有历史，或历史不足 50 条：不能产生 `nan`，空历史的序列向量为 0。（Task 5、9）
4. 文案为空、含换行和表情，或文案表缺少该视频：视频保留，文案向量为 0。（Task 1、8）
5. 编码 437 万条文案中途断线：重跑从未完成的分块继续，已完成的分块不变。（Task 8）
6. HNSW 找不满 K 个时返回 -1：不能被当成最后一个视频计入重合。（Task 10）

## 文件

| 文件 | 职责 |
|---|---|
| `configs/1k.yaml`（新）、`configs/{base,smoke}.yaml`（改） | 1K 档位；`dataset`、`raw_dir`、`audit_m4`、`seq`、`text`、`recall` |
| `src/feedrec/data/{download,convert,synthetic}.py`（改） | 按数据集选文件与目录；视频时长；文案 |
| `src/feedrec/data/audit_m4.py`（新） | 历史长度、同类目命中、冷视频占比、上传日期与文案覆盖 |
| `src/feedrec/features/pipeline.py`（改） | 加 `encode_items`、`load(tables=False)`，不改现有输出 |
| `src/feedrec/features/sequence.py`（新） | 事件表、样本指针、截止检查（不导入 torch） |
| `src/feedrec/features/text.py`（新） | 文案编码、PCA、分块存储 |
| `src/feedrec/eval/m4_runs.py`（新） | 各组的定义与运行目录（不导入 torch） |
| `src/feedrec/rank/sequence.py`（新） | 取窗口、`SeqNet`、训练预测、打乱检验（torch） |
| `src/feedrec/recall/data.py`（新） | 视频库、可用日期、已看过、查询与真实长播 |
| `src/feedrec/recall/baselines.py`（新） | 热门、ItemCF（不导入 torch） |
| `src/feedrec/recall/two_tower.py`（新） | 双塔与精确检索（torch） |
| `src/feedrec/recall/ann.py`（新） | Faiss 对比（不导入 torch、sklearn） |
| `src/feedrec/eval/recall_metrics.py`（重写） | 命中表、Recall、NDCG、覆盖率、分桶 |
| `src/feedrec/eval/report_m4.py`（新） | 汇总、判定、渲染、长度曲线图 |
| `scripts/10_sequence_data.py` … `15_report_m4.py`（新） | 入口，见各任务 |
| `notebooks/colab_m4.ipynb`（新） | Colab 运行器 |

---

### Task 1：接入 KuaiRand-1K

**文件**：改 `src/feedrec/data/{download,convert,synthetic}.py`、`src/feedrec/features/pipeline.py`、`scripts/00_download.py`、`scripts/01_prepare.py`、`configs/{base,smoke}.yaml`；新 `configs/1k.yaml`；测试 `tests/test_download.py`、`tests/test_convert.py`、`tests/test_pipeline.py`、`tests/test_synthetic.py`。

**接口**
- `base.yaml` 顶层加 `dataset: KuaiRand-Pure`、`raw_dir: null`（空表示 `work_dir/raw`）、`audit_m4: false`。
- `configs/1k.yaml`：

```yaml
# KuaiRand-1K。审计后填写 single_column_tabs 并锁定，训练开始后不得再改
dataset: KuaiRand-1K
split_locked: false
single_column_tabs: null
audit_m4: true
features:
  hash_buckets: 65536      # 437 万视频多数不足 5 次曝光，全部走哈希桶
```

- `dataset_files(dataset: str) -> dict[str, tuple[str, str]]`：Pure 为现有两个文件，1K 为 1K 压缩包、类目表、文案表。未知数据集报错。
- `convert_raw(raw_dir, interim_dir, dataset="KuaiRand-Pure")`：目录为 `raw_dir/<dataset>/data`。`videos.parquet` 增加 `video_duration_ms`（取自 `video_duration`）。存在文案表时，流式读取并按视频过滤，写 `interim/captions.parquet`（`video_id, text`，`text` 为文案与封面文字以空格相连，空值作空串）。
- `make_synthetic(raw_dir, ..., dataset="KuaiRand-Pure")`：增加确定性的文案表，不调用 `rng`，因此现有合成数据逐位不变。前 5 个视频没有文案行，另有文案含换行、逗号、引号和表情。
- `FeaturePipeline.encode_items(videos: pl.DataFrame) -> pl.DataFrame`：输入 `video_id, duration_ms`，按 `ITEM_SPARSE = ("video_id", "author_id", "cat1", "cat2", "first_tag", "music_type", "upload_type", "video_type", "duration_bucket")` 输出 `*_idx`，与 `transform` 共用 `_encode`。
- `FeaturePipeline.load(path, tables: bool = True)`：`tables=False` 时不读滚动表，此时调用 `transform` 抛 `DataContractViolation`。

- [ ] **步骤 1：写失败测试**

```python
def test_dataset_files_1k():
    f = dataset_files("KuaiRand-1K")
    assert f["KuaiRand-1K.tar.gz"][1] == "6b0b9c8222d67fcd4c676218edca3f1f"
    assert f["kuairand_video_captions.csv"][1] == "9fd4e7587ffd0c8dc289d013858fb229"
    assert "kuairand_video_captions.csv" not in dataset_files("KuaiRand-Pure")

def test_convert_reads_the_named_dataset(tmp_path):
    make_synthetic(tmp_path / "raw", dataset="KuaiRand-1K")
    convert_raw(tmp_path / "raw", tmp_path / "interim", "KuaiRand-1K")
    assert (tmp_path / "interim/log.parquet").exists()

def test_captions_survive_newlines_and_missing_rows(interim_dir):
    c = pl.read_parquet(interim_dir / "captions.parquet")
    assert c["text"].null_count() == 0 and c["video_id"].is_unique().all()
    assert c["text"].str.contains("\n").any()

def test_synthetic_logs_unchanged(raw_dir):
    """日志 CSV 的 MD5 与改动前相同（改动前先算出并写入本断言）"""

def test_encode_items_matches_transform(pipe, tables):
    rows = tables[0].head(200)
    a = pipe.encode_items(rows.select("video_id", "duration_ms"))
    assert a.equals(pipe.transform(rows).select(a.columns))

def test_load_without_tables_encodes_but_refuses_transform(pipe, tmp_path, tables): ...

def test_pure_feature_dir_name_is_locked():
    """目录名一变，M1–M3 的特征与全部运行都会失效（改动前先算出并写入本断言）"""
```

- [ ] **步骤 2：** 运行 `.venv/bin/python -m pytest -q tests/test_download.py tests/test_convert.py tests/test_pipeline.py tests/test_synthetic.py`，预期失败。
- [ ] **步骤 3：** 实现。两个脚本使用 `Path(cfg.raw_dir or Path(cfg.work_dir) / "raw")`。
- [ ] **步骤 4：** 测试通过；`tests/test_results_m2.py`、`tests/test_smoke.py` 通过。改动前后各用合成数据生成一次特征，`manifest.json` 的 `build_id` 必须相同。
- [ ] **步骤 5：提交** `feat: 接入 KuaiRand-1K 与视频文案`

### Task 2：M4 审计与 Colab 第一段

**文件**：新 `src/feedrec/data/audit_m4.py`、`tests/test_audit_m4.py`、`notebooks/colab_m4.ipynb`；改 `scripts/02_audit.py`。

**接口**：`run_audit_m4(log, videos, captions, cfg) -> dict`、`render_audit_m4(result) -> str`。`audit_m4: true` 时由 `02_audit.py` 追加到同一份报告和 JSON。内容只有计数，不含任何模型结果：
1. 每个切分中，样本在前一天及以前的历史条数的 10%、50%、90% 分位，以及达到 50、200、1000 条的样本占比。
2. 抽 2,000 条样本，最近 200 条和 1000 条历史中与候选同一级类目的条数中位数。
3. 验证段与测试段的真实长播（定义见 Task 6）按查询日之前的曝光次数分桶的占比：0、1–4、5–19、≥20。**0 次的占比决定了热门和 ItemCF 的 Recall 上限**，因为它们不可能推荐从未出现过的视频。
4. `upload_dt` 缺失，以及晚于首次曝光日期的视频占比；文案非空的视频占比。

- [ ] **步骤 1：写失败测试**

```python
def test_history_counts_exclude_same_day():
    """用户第 1 天 3 条、第 2 天 2 条：第 2 天两条样本的历史都是 3 条"""

def test_cold_share_by_hand():
    """两条真实长播，一条的视频此前曝光过 1 次、一条从未出现：占比各 0.5"""

def test_random_traffic_is_not_history(): ...
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现；**步骤 4：** 测试通过。
- [ ] **步骤 5：** notebook 沿用 `colab_m3.ipynb` 的参数格与 `run`。参数为 `profile=1k work_dir=/content/drive/MyDrive/feedrec-1k raw_dir=/content/raw-1k`：原始数据约 9 GB，只放 Colab 本地磁盘，`interim/` 才写入 Drive。`interim/log.parquet` 与 `captions.parquet` 都已存在时跳过 `00`、`01`。最后运行 `02_audit.py`，并打印剩余内存与磁盘。
- [ ] **步骤 6：提交** `feat: 1K 审计与 Colab 数据准备`

### Task 3：真实数据审计与锁定（需要用户在 Colab 上操作）

- [ ] **步骤 1：** 用户用**高内存**运行时执行 notebook 的数据部分，交回 `reports/audit_1k.{md,json}`。
- [ ] **步骤 2：** 与用户一起确认，并把结论写进设计文档 4.1、4.3：
  - 单列 `tab` 按 `detect_single_column_tabs` 的结果填写。
  - 切分日期不变。若某个切分为空，或 `date_mismatch` 报错，停下来讨论，不改阈值硬过。
  - 测试段中历史达到 1000 条的样本占比若低于 50%，长度曲线仍照做，报告在 L=1000 一行注明实际占比。
  - 冷视频占比、上传日期异常只记录，不改方案：可用日期的规则已经覆盖。
- [ ] **步骤 3：** 填写 `configs/1k.yaml` 的 `single_column_tabs`，设 `split_locked: true`，提交 `docs: 1K 审计结论，锁定切分`。

Task 4–12 可以先用合成数据开发，不必等这一步；Task 13 必须等。

### Task 4：事件表与样本指针

**文件**：新 `src/feedrec/features/sequence.py`、`scripts/10_sequence_data.py`、`tests/test_sequence_data.py`；改 `configs/{base,smoke}.yaml`、`tests/test_import_isolation.py`。

**接口**
- 配置：

```yaml
seq:
  target: long_view
  spans: [50, 200, 1000]   # 历史跨度；0（空历史）总是包含在内
  top_k: 50                # 进入注意力的条数，各组相同
  feedback_dim: 8
  gap_dim: 8
  attention: [32]
```

  smoke 覆盖：`spans: [5, 20, 60]`、`top_k: 5`、`feedback_dim: 4`、`gap_dim: 4`、`attention: [8]`。
- `build_sequence_data(cfg) -> None`：写 `<特征目录>/seq/`：
  - `events.parquet`：全部普通流量，按 `(user_id, time_ms, video_id)` 排序。列为 `user_id, day, time_ms, video_id_idx, author_id_idx, cat1_idx, feedback, long_view`。`day` 为距 1970-01-01 的天数。`long_view` 只供打乱检验用，模型不读。
  - `ptr_{train,valid,test_biased,test_random}.parquet`：与特征文件逐行对应，列为 `seq_start`（该用户第一条事件）、`seq_end`（第一条日期不早于样本日期的事件）、`seq_end_rt`（第一条 `time_ms` 不早于样本的事件）、`seq_time`（样本的 `time_ms`）、`event_row`（样本自身在事件表中的行号，随机流量为空）。全部是全局行号，历史为左闭右开区间。
  - `manifest.json`：`{"main": 主特征 build_id, "build_id": 各文件的 md5}`，最后写入。
- `feedback` 取值按优先级：点赞 5、长播 4、秒滑 3、点击 2、其他 1；0 留给空位。
- `load_events(cfg)`、`load_pointers(cfg, split)`、`seq_build_id(cfg) -> str`：清单缺失或 `main` 不符时抛 `DataContractViolation`，提示先运行 `10_sequence_data.py`。
- `check_cutoff(events, ptr, rows) -> None`：抽 500 行，核对 `[seq_start, seq_end)` 全属同一用户且日期早于样本、`[seq_start, seq_end_rt)` 的时间严格早于样本，并且 `seq_end` 处恰好不再满足。不满足就抛 `DataContractViolation`。脚本在写清单之前调用。

- [ ] **步骤 1：写失败测试**

```python
def test_pointers_by_hand():
    """一个用户：第 1 天 3 条，第 2 天 2 条同一毫秒、1 条更晚。
    第 2 天样本 seq_end=3；最晚一条 seq_end_rt=5；同一毫秒的两条互相看不到，seq_end_rt=3"""

def test_random_rows_point_into_standard_history(built):
    build_sequence_data(built)
    assert load_pointers(built, "test_random")["event_row"].null_count() == load_pointers(built, "test_random").height

def test_pointers_align_with_feature_rows(built):
    """events[event_row] 的 long_view 与特征文件的标签逐行相同"""

def test_truncated_log_gives_the_same_history(built):
    """只用样本日期之前的日志重建事件表，取到的历史内容不变：离线与在线一致"""

def test_check_cutoff_catches_a_shifted_pointer(built):
    with pytest.raises(DataContractViolation):
        check_cutoff(events, ptr.with_columns(pl.col("seq_end") + 1), rows)

def test_main_fingerprint_unchanged(built): ...

def test_stale_manifest_is_rejected(built): ...

def test_user_without_history_has_empty_range(built): ...
```

- [ ] **步骤 2：** 运行 `tests/test_sequence_data.py`，预期失败。
- [ ] **步骤 3：** 实现。样本行序沿用 `attach_play_time` 的校验方式确认与日志一致。指针用 numpy 的 `searchsorted` 按用户分段计算，不做逐行循环。
- [ ] **步骤 4：** 测试通过；`test_import_isolation` 追加：导入该模块后 `torch` 不在 `sys.modules`。
- [ ] **步骤 5：提交** `feat: 行为序列事件表与样本指针`

### Task 5：序列模型与打乱检验

**文件**：新 `src/feedrec/eval/m4_runs.py`、`src/feedrec/rank/sequence.py`、`scripts/11_sequence.py`、`tests/test_sequence.py`；改 `Makefile`（`TORCH_TESTS` 加 `tests/test_sequence.py`）。

**接口**
- `m4_runs.py`：`SeqVariant(name: str, span: int, realtime: bool)`；`seq_variants(cfg) -> list[SeqVariant]`，依次为 `seq0`、`seq{L}`…、`seq{最小 L}_rt`；`seq_run_dir(cfg, variant, seed) -> Path`，形如 `runs/seq200-long_view-s42-{hash}`。哈希含主特征与序列的 `build_id`、`cfg.net`、`cfg.single`、`top_k` 等结构参数和该组自己的 `span`、`realtime`，**不含** `spans` 列表。
- `select_window(cat1, start, end, query_cat, span, k) -> tuple[Tensor, Tensor]`：返回位置与掩码，形状都是（批，`min(k, span)`）。类目 0（未知）不算同类目。

```python
offset = torch.arange(span, device=end.device)
pos = end[:, None] - 1 - offset
ok = pos >= start[:, None]
same = ok & (cat1[pos.clamp(min=0)] == query_cat[:, None]) & (query_cat[:, None] > 0)
key = same.long() * 2 * span + ok.long() * span + (span - 1 - offset)   # 同类目优先，其次更近
idx = key.topk(min(k, span), dim=1).indices
return pos.gather(1, idx).clamp(min=0), ok.gather(1, idx)
```

- `SeqNet(cfg, pipe, span)`：`forward(dense, sparse)` 中 `sparse` 的最后三列为 `seq_start, seq_end, seq_time`，因此 `trainer.py` 不用改。事件张量用 `set_events(events)` 设为非持久缓冲区，不进检查点。
  - 历史与候选共用视频、作者、类目的嵌入表；历史另拼反馈向量和时间间隔向量。间隔取样本与事件 `time_ms` 之差，按分钟分桶：`floor(log2(1 + 分钟数))`，截到 0–15。不用天数，否则实时组当天的间隔全是 0；也不用检索后的位次，否则 L=50 与 DIN 不等价。
  - 注意力沿用 DIN：对历史、候选、差、积的拼接过 MLP 得权重，掩码后直接加权求和，**不做 softmax**。
  - 序列向量与 M2 `Encoder` 的输出拼接，再接 `cfg.single` 的专家与塔。`span=0` 时序列向量为 0，参数结构不变。
- `run_sequence(cfg, pipe, variant, seed, stage) -> None`：复用 `feature_loader`、`pending`、`train_model`、`predict`、`evaluate`、`save_run`，预测列为 `user_id, date, y, score`。实时组把 `seq_end_rt` 当作 `seq_end` 传入。
- `placebo(cfg, pipe, variant, seed) -> None`：只在 `valid` 上做。以 `seed` 为随机种子，在每个（用户，天）内把 `feedback` 与 `long_view` 一起打乱，事件位置不变；用已训练的模型重新预测，标签取打乱后的 `long_view`；写 `placebo.parquet`。标签此时与候选无关，GAUC 的期望应为 0.5；偏离即说明实时历史与标签有统计上的关联，而不是真实信号。对 `seq{最小 L}` 与 `seq{最小 L}_rt` 两组做，前者作对照。
- 入口：`python scripts/11_sequence.py profile=1k stage=valid|test`；`stage=valid` 末尾运行 `placebo`。管线用 `tables=False` 加载。

- [ ] **步骤 1：写失败测试**

```python
def test_window_of_top_k_is_the_most_recent():
    """span == k 时，选中的位置集合就是最近 k 条，与类目无关"""

def test_window_prefers_category_then_recency():
    """类目 [7,1,7,2,2]，候选 7，span=5，k=3：选中位置 {0, 2, 4}"""

def test_window_never_crosses_the_user_boundary(): ...

def test_unknown_category_falls_back_to_recency(): ...

def test_all_variants_have_equal_params(cfg, pipe):
    assert len({count_params(SeqNet(cfg, pipe, s))["total"] for s in (0, 5, 60)}) == 1

def test_empty_history_gives_zero_vector_and_finite_output(): ...

def test_time_gap_buckets():
    """0、1、3 分钟与 31 天分别落入 0、1、2、15 号桶"""

def test_events_outside_the_window_do_not_matter(net, batch):
    """改动 seq_end 及之后的事件，输出逐位不变"""

def test_events_are_not_in_the_state_dict(net): ...

def test_model_learns_from_history():
    """构造标签只取决于「上一条同类目是否长播」的数据：
    训练后 span=5 的 GAUC > 0.7，span=0 在 0.5 ± 0.05"""

def test_placebo_keeps_daily_counts(built):
    """打乱后每个（用户，天）的反馈计数不变，标签与反馈仍一一对应"""

def test_changing_spans_does_not_rename_other_runs(cfg):
    """spans 改为 [5, 20, 90]，seq5 与 seq20 的运行目录不变"""

def test_resume_skips_finished_runs(trained): ...
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现。
- [ ] **步骤 4：** 测试通过，`tests/test_trainer.py`、`tests/test_net_run.py` 原有断言仍通过。
- [ ] **步骤 5：提交** `feat: DIN / SIM 序列模型与打乱检验`
- [ ] **步骤 6：中途检查。** `make lint` 与全部测试通过；用合成数据跑通 `01`–`03`、`10`、`11`；审查 Task 1–5 的改动，修完再进入 Task 6。

### Task 6：全库召回的数据与指标

**文件**：新 `src/feedrec/recall/__init__.py`（空）、`src/feedrec/recall/data.py`、`tests/test_recall_data.py`；重写 `src/feedrec/eval/recall_metrics.py`、`tests/test_recall_metrics.py`；改 `configs/{base,smoke}.yaml`。

现有 `recall_metrics.py` 是 v1 遗留的字典版本，`src` 中没有调用方，由新实现取代，不保留旧函数。

**接口**
- 配置：

```yaml
recall:
  ks: [50, 200]                       # 主报 200；NDCG 用第一个
  popular_days: 3
  itemcf_decays: [0.7, 0.85, 1.0]     # 每过一天的权重，在验证集上选
  heat_edges: [1, 5, 20]              # 查询日之前的曝光次数：0 / 1–4 / 5–19 / ≥20
  fresh_edges: [2, 8, 31]             # 上传天数：0–1 / 2–7 / 8–30 / >30
```

  smoke 覆盖：`ks: [5, 20]`。
- `Corpus.build(cfg, pipe, split) -> Corpus`，`split` 为 `valid` 或 `test`，字段：
  - `library: pl.DataFrame`：时长有效的全部视频，按 `video_id` 排序，行号即物品编号；含 `encode_items` 的编号列与 `log_duration`。
  - `avail_day: np.ndarray`：从哪一天起可推荐，取「上传日」与「首次曝光的次日」中较早的；上传日缺失时只看后者。
  - `queries: pl.DataFrame`：`user_id, date`，只含当天有真实长播的（用户，天）。
  - `truth: pl.DataFrame`：`user_id, date, item, heat, fresh`。普通流量中当天长播、且该用户此前从未见过的视频，去重。查询日还不可用的真实长播保留在分母里，算作未召回。
  - `positives: pl.DataFrame`：普通流量的长播事件 `user_id, day, time_ms, item`，按用户、时间排序。
  - `blocked(user_id, day) -> np.ndarray`：该用户在 `day` 之前见过的物品，含随机流量。
- 推荐结果的统一格式：`user_id, date, item, rank`，`rank` 从 1 开始。
- `check_recs(recs, corpus) -> None`：出现已看过、尚不可用、重复物品或重复名次时抛 `DataContractViolation`。三种召回写结果前都调用。
- `recall_metrics.py`：
  - `hit_table(recs, truth) -> pl.DataFrame`：`truth` 加 `rank` 列，未命中为空。
  - `recall_table(hits, k) -> pl.DataFrame`、`ndcg_table(hits, k)`：每个（用户，天）一行，列为 `user_id, date, auc, n`，`auc` 存指标值，`n=1`。列名与 `user_day_auc` 相同，因此可以直接用现有的 `bootstrap_gauc`、`bootstrap_diff`、`seed_diffs`、`verdict`。NDCG 的理想命中数为 `min(真实数, k)`。
  - `coverage(recs, n_items, k) -> float`。
  - `recall_ceiling(truth, k) -> float`：`min(k, 真实数) / 真实数` 的平均。活跃用户一天的长播可能超过 50 个，Recall@50 到不了 1，报告必须同时给出上限。
  - `cold_random_recall(corpus, k) -> float`：从「已可用、但此前零曝光」的视频中随机推荐 K 个的期望 Recall。1K 的视频库只收录这 1,000 人当月看过的视频，零曝光的视频必然会在之后被看到，偏向新视频的模型会因此占便宜；这一行用来说明便宜有多大。

- [ ] **步骤 1：写失败测试**

```python
def test_metrics_by_hand():
    """真实 {a, b, c}，推荐 [x, a, y, b]：Recall@2 = 1/3，Recall@4 = 2/3，
    NDCG@4 = (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3) + 1/log2(4))"""

def test_no_hits_gives_zero_not_missing(): ...

def test_ceiling_by_hand():
    """两次查询的真实数为 1 和 100，k=50：上限为 0.75"""

def test_tables_work_with_existing_bootstrap(): ...

def test_truth_excludes_videos_seen_before(corpus): ...

def test_seen_on_the_same_day_is_still_truth(corpus):
    """当天先曝光未长播、后又长播的视频仍算真实长播"""

def test_unavailable_truth_stays_in_the_denominator(): ...

def test_future_upload_is_not_available():
    """上传日 4/30 的视频，4/29 不可推荐，4/30 可推荐"""

def test_missing_upload_date_needs_a_past_exposure(): ...

def test_random_exposures_block_but_are_not_truth(): ...

def test_heat_counts_only_past_standard_exposures(): ...

def test_check_recs_rejects_seen_unavailable_and_duplicates(corpus): ...

def test_cold_random_recall_matches_simulation(corpus):
    """与 2,000 次随机抽取的平均值相差不超过 3 个标准误"""
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现；**步骤 4：** 测试通过。
- [ ] **步骤 5：提交** `feat: 全库召回的查询、过滤与分桶指标`

### Task 7：热门与 ItemCF

**文件**：新 `src/feedrec/recall/baselines.py`、`scripts/13_recall.py`、`tests/test_recall_baselines.py`；改 `src/feedrec/eval/m4_runs.py`。

**接口**
- `m4_runs.py` 加 `RECALL_MODELS = ("pop", "itemcf", "tt", "tt_text", "tt_hard")`、`recall_seeds(cfg, model) -> list[int]`（前两者为 `[0]`）、`recall_run_dir(cfg, model, seed)`，形如 `runs/rc_itemcf-recall-s0-{hash}`。哈希只含主特征 `build_id` 与该模型自己的参数。
- `popular(corpus, k, days) -> pl.DataFrame`：查询日前 `days` 天内长播过它的不同用户数，同数时依次按曝光次数降序、物品编号升序。
- `itemcf(corpus, k, decay) -> pl.DataFrame`。对查询日 d，W 为（用户 × 物品）矩阵，元素为 `decay ** (d - 长播日)`，只含 d 之前的长播，同一视频取最近一次。物品相似度为 W 各列的余弦，用户得分为 `W S`。利用 `W S = (W Cᵀ) C`（C 为按列归一化的 W），只需要 1000×1000 的中间矩阵：

```python
norm = np.sqrt(np.asarray(W.multiply(W).sum(0)).ravel())
C = W @ sp.diags(np.divide(1, norm, out=np.zeros_like(norm), where=norm > 0))
scores = (W @ C.T).toarray()[users] @ C   # 分块取用户，避免一次生成 1000 × 数百万
```

  分数为 0 的物品不推荐，因此推荐数可以少于 K。
- `run_baseline(cfg, pipe, model, stage) -> None`：`itemcf` 在 `stage=valid` 时对每个衰减系数算 Recall@200，取最高的写入 `params.json`；`stage=test` 只用它。结果写 `pred_{valid,test}.parquet` 与 `result.json`，用 `is_done` 判断是否跳过。
- 入口：`python scripts/13_recall.py profile=1k model=pop,itemcf stage=valid|test`。

- [ ] **步骤 1：写失败测试**

```python
def test_itemcf_matches_explicit_item_similarity():
    """小矩阵上与先算完整物品余弦再打分的结果一致，误差 < 1e-9"""

def test_decay_prefers_recent_co_watches(): ...

def test_decay_one_ignores_dates(): ...

def test_recs_pass_check(corpus):
    for recs in (popular(corpus, 20, 3), itemcf(corpus, 20, 0.85)):
        check_recs(recs, corpus)

def test_future_events_do_not_change_recs(corpus):
    """改动查询日当天及以后的长播，该日的推荐不变"""

def test_user_without_history_gets_no_itemcf_recs_and_no_error(): ...

def test_test_stage_uses_the_decay_chosen_on_valid(built): ...
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现；**步骤 4：** 测试通过，且导入该模块后 `torch` 不在 `sys.modules`。
- [ ] **步骤 5：提交** `feat: 热门与 ItemCF 召回`

### Task 8：文案向量

**文件**：新 `src/feedrec/features/text.py`、`scripts/12_text_vectors.py`、`tests/test_text.py`；改 `pyproject.toml`（可选依赖 `text = ["sentence-transformers>=3"]`）、`configs/{base,smoke}.yaml`。

**接口**
- 配置：

```yaml
text:
  model: BAAI/bge-small-zh-v1.5
  revision: 7999e1d3359715c523056ef9478215996d62a620
  dim: 64
  max_length: 128
  batch_size: 512
  chunk: 100000
  pca_sample: 200000
```

  smoke 覆盖：`model: hash`、`dim: 8`、`chunk: 100`。`hash` 为不联网的字符 n-gram 哈希编码，只供测试与冒烟。
- `make_encoder(cfg) -> Callable[[list[str]], np.ndarray]`：正式模型用 `SentenceTransformer(model, revision=revision)`，设 `max_seq_length`，以 `encode(..., normalize_embeddings=True)` 输出。在函数内导入 `sentence_transformers`。
- `build_text_vectors(cfg, pipe, encoder) -> None`：
  1. 从 4/24 及以前有普通曝光、且文案非空的视频中，以固定种子抽最多 `pca_sample` 个，拟合 PCA，写 `text/pca.npz`。
  2. 按视频库顺序每 `chunk` 个一块，编码、投影，存 `text/part-{i:05d}.npy`（`float16`）；已存在的块跳过。空文案不编码，向量为 0。
  3. 最后写 `manifest.json`，含 `cfg.text`、主特征 `build_id`、视频数、全部块的 md5。开始前若目录中的参数记录（`params.json`）与当前配置不同，清空本目录的块重来。
- `load_text(cfg) -> np.ndarray`（视频数 × `dim`）、`text_id(cfg) -> str`。清单缺失时提示先运行 `12_text_vectors.py`。
- 脚本先编码一块并在日志中给出预计总时长。

- [ ] **步骤 1：写失败测试**

```python
def test_pca_sees_only_training_exposures(built):
    """改写只在 4/25 之后曝光的视频的文案，pca.npz 逐位不变"""

def test_missing_and_empty_captions_are_zero_rows(built): ...

def test_rows_follow_the_library(built):
    """第 i 行等于对第 i 个视频单独编码并投影的结果"""

def test_resume_encodes_only_missing_chunks(built):
    """删除一块和清单后重跑：编码器只收到该块的文案，其余块的修改时间不变，结果相同"""

def test_changed_model_discards_old_chunks(built): ...
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现；**步骤 4：** 测试通过。
- [ ] **步骤 5：提交** `feat: 视频文案向量`

### Task 9：双塔召回

**文件**：新 `src/feedrec/recall/two_tower.py`、`tests/test_two_tower.py`；改 `scripts/13_recall.py`、`configs/{base,smoke}.yaml`、`Makefile`（`TORCH_TESTS` 加该测试）。

**接口**
- 配置：

```yaml
recall:
  two_tower:
    dim: 64
    embedding_dim: 32
    hidden: [128]
    history: 50              # 用户塔对最近多少条长播取平均
    temperature: 0.05
    n_uniform: 4096
    logq: 0.5                # 2026-12-30 增加：纠偏强度，在 1K 验证集上选定
    hard_weight: 1.0         # 只用于 tt_hard
    lr: 0.001
    weight_decay: 0.00001
    batch_size: 4096
    epochs: 15
    patience: 3
```

  smoke 覆盖：`dim: 16`、`embedding_dim: 8`、`hidden: [16]`、`history: 5`、`n_uniform: 64`、`batch_size: 256`、`epochs: 2`。
- 物品塔输入：`ITEM_SPARSE` 各列的嵌入、`log_duration`，`tt_text` 另加文案向量。用户塔输入：用户嵌入，以及前一天及以前最近 `history` 条长播的视频、作者、类目嵌入的平均（与物品塔共用嵌入表，空历史为 0）。两塔输出都做 L2 归一化，塔内不用 BatchNorm。
- 训练样本：4/11–4/24 普通流量的长播。
- 损失：每行的候选为同批的 B 个正样本物品加 M 个均匀负样本，M 个由整批共用，从 `avail_day <= 4/24` 的物品中抽。

  ```
  logit(i, j) = cos(u_i, v_j) / τ - log Q(j)
  Q(j) = B/(B+M) · freq(j) + M/(B+M) · 1/N    freq 为 j 在训练正样本中的占比，N 为负样本池大小
  ```

  屏蔽该用户在训练期的**全部正例**（对角线除外），不论它来自同批的哪一行还是均匀采样；同批同用户的其他正样本、与本行相同的视频都已包含在内。屏蔽后做交叉熵，在 `float32` 下计算。`tt_hard` 另加 `hard_weight · softplus((s_hard - s_pos) / τ)`，`s_hard` 为同一用户同一天一条「曝光未长播」样本的余弦；当天没有则该行此项为 0；用户训练期内长播过的视频不作困难负样本。
- `known_positives(user, cand, pos_user, pos_item, n_users, n_items) -> Tensor`：返回（B，B+M）布尔矩阵，表示候选是否为该行用户的训练期正例。先对候选去重，再把全部训练正例映射到这些列，得到（用户数 × 去重候选数）的矩阵后按行取出，不逐对查找。模拟规模下每批 CPU 约 17 毫秒。
- `sampled_logits(u, v, known, log_q, tau) -> Tensor`：按上式返回屏蔽后的（B，B+M）矩阵，正样本在对角线；单独成函数以便测试。
- `TwoTower.forward(dense, sparse)` 返回每行的损失，配合 `loss_fn=lambda out, y: out.mean()` 与自定义 `score_fn`（验证段 Recall@200），直接复用 `train_model` 的断点续训与早停。
- `recommend(user_vec, item_vec, corpus, k, chunk=64) -> pl.DataFrame`：逐块精确计算内积，把已看过和不可用的置为负无穷后取 Top-K。
- `stage=test` 时，`tt` 的第一个种子另存 `item_vec.npy`、`query_vec.npy`（`float16`），供 Task 10 使用。
- 入口：`python scripts/13_recall.py profile=1k model=tt,tt_text,tt_hard stage=valid|test`。

- [ ] **步骤 1：写失败测试**

```python
def test_known_positives_are_never_negatives():
    """四种情况屏蔽后概率都为 0，对角线不受影响：同批同用户的其他正样本；同批其他用户的正样本，
    但本用户在别的批次长播过；与本行正样本相同的视频；均匀负样本恰为本用户的正例"""

def test_known_positives_match_pairwise_lookup(): ...

def test_logq_correction_by_hand(): ...

def test_uniform_pool_excludes_future_videos(corpus): ...

def test_history_stops_before_the_query_day(corpus):
    """改动查询日当天及以后的长播，用户向量逐位不变"""

def test_empty_history_is_finite(): ...

def test_recommend_matches_brute_force(corpus):
    """与逐用户过滤后排序的结果一致，且与 chunk 大小无关；结果通过 check_recs"""

def test_hard_term_is_zero_without_hard_negatives(): ...

def test_beats_random_on_learnable_data(built):
    """合成数据中 user % 5 == video % 5 时更易长播：训练后 Recall@20 高于随机推荐的 1.2 倍"""

def test_text_variant_requires_vectors(built):
    with pytest.raises(DataContractViolation, match="12_text_vectors"): ...

def test_resume_from_checkpoint_equals_uninterrupted(built): ...

def test_params_of_one_variant_do_not_rename_others(cfg):
    """改 hard_weight 只影响 tt_hard；改 text.dim 只影响 tt_text"""
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现；**步骤 4：** 测试通过。
- [ ] **步骤 5：提交** `feat: 双塔召回与 logQ 纠偏`

### Task 10：Faiss 精确检索与 HNSW

**文件**：新 `src/feedrec/recall/ann.py`、`scripts/14_ann.py`、`tests/test_ann.py`；改 `pyproject.toml`（`faiss-cpu>=1.9,<2`）、`configs/base.yaml`、`Makefile`、`tests/test_import_isolation.py`。

**接口**
- 配置 `recall.ann`：`m: 32`、`ef_construction: 100`、`ef_search: [200, 400, 800]`、`n_latency: 1000`。`ef_search` 不小于 K=200，否则候选数不够填满结果。
- `overlap(exact: np.ndarray, approx: np.ndarray) -> float`：每次查询的 Top-K 重合比例的平均，-1 不计入命中，分母恒为 K。
- `bench_ann(items, queries, k, cfg) -> dict`：先转回 `float32` 并重新归一化。比较 `IndexFlatIP` 与 `IndexHNSWFlat(dim, m, METRIC_INNER_PRODUCT)`。每个索引报告：构建秒数与线程数、`write_index` 后的文件大小、与精确检索的重合度、单线程逐条查询的 P50 与 P99 毫秒。另记 CPU 型号、核数、faiss 版本。
- 脚本读取 Task 9 存下的向量，写 `work_dir/ann/ann.json`，含来源运行目录名与提交号；来源相同则跳过。
- `Makefile` 新增 `test-faiss`，`test_ann.py` 单独一个进程，并从 `test-core` 排除。

- [ ] **步骤 1：写失败测试**

```python
def test_flat_equals_numpy_topk(): ...

def test_overlap_ignores_missing_results():
    assert overlap(np.array([[0, 1]]), np.array([[0, -1]])) == 0.5

def test_higher_ef_search_is_not_worse():
    """2 万个随机向量：ef_search=800 的重合度 ≥ ef_search=200 的重合度 - 0.01"""

def test_report_fields_are_finite(): ...
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现；**步骤 4：** 测试通过，且导入该模块后 `torch`、`lightgbm`、`sklearn` 都不在 `sys.modules`。
- [ ] **步骤 5：提交** `feat: Faiss HNSW 与精确检索对比`

### Task 11：M4 报告

**文件**：新 `src/feedrec/eval/report_m4.py`、`scripts/15_report_m4.py`、`tests/test_report_m4.py`；改 `tests/test_import_isolation.py`。

**接口**：`collect_m4(cfg) -> dict`、`render_m4(report) -> str`、`plot_spans(report, path)`、`span_conclusion(steps: list[tuple[int, str]]) -> str`（每项为该段终点长度与 `verdict` 的结果，按判定规则表输出主结论）。脚本写 `reports/m4_sequence_recall.{md,json}` 与 `reports/m4_spans.png`。只读预测文件，不导入 torch、lightgbm、faiss。

序列与召回分别调用 `check_runs`，各自要求测试提交一致。报告内容：
1. **长度曲线**：各组在两种流量上的 GAUC 与区间、相邻差值、种子同向数、判定；实际达到该长度的样本占比；参数量。图的横轴为 0、50、200、1000，等距排列，文字用英文。
2. **按活跃度分层**：按训练期日均曝光把用户三等分，每层列出全部长度的 GAUC 与区间，以及相邻长度的差值，即每层一条完整的长度曲线。
3. **实时序列**：`seq50_rt - seq50`，旁边列出两组的打乱检验 GAUC 与区间。
4. **召回总表**：五组的 Recall@50/200、NDCG@50、覆盖率，相对 `itemcf` 的差值；另列 Recall 上限与零曝光随机推荐的参照。
5. **召回分桶**：按热度、按新旧各一张表，每桶列真实长播占比与各组 Recall@200。
6. **消融**：`tt_text - tt`、`tt_hard - tt`，总体与各热度桶。
7. **ANN 表**。
8. **结论行**由脚本按判定规则生成；选中的衰减系数、最优轮次、种子、各提交号；已知局限。

- [ ] **步骤 1：写失败测试**

```python
@pytest.mark.parametrize("verdicts, want", [
    (["有效", "有效", "有效"], "到 1000 条仍有收益"),
    (["有效", "无显著差异", "更差"], "收益到 50 条为止"),
    (["有效", "有效", "不稳定，不下结论"], "收益到 200 条为止"),
    (["无显著差异", "无显著差异", "更差"], "未见序列收益"),
    (["无显著差异", "有效", "无显著差异"], "不随长度单调"),
])
def test_span_conclusion(verdicts, want):
    assert want in span_conclusion(list(zip([50, 200, 1000], verdicts)))

def test_biased_placebo_blocks_the_realtime_conclusion(m4):
    """打乱检验区间不含 0.5 时，实时一节出现「不作结论」，即使差值判定为有效"""

def test_deterministic_baseline_pairs_with_every_seed(m4):
    """tt - itemcf 的种子差值个数等于 cfg.seeds 的个数，itemcf 只有 1 次运行"""

def test_bucket_shares_sum_to_one(m4): ...

def test_activity_strata_use_training_period_only(m4): ...

def test_sequence_and_recall_may_come_from_different_commits(m4): ...

def test_missing_runs_and_validation_results_are_rejected(m4): ...

def test_report_has_no_nan_or_none(m4): ...
```

- [ ] **步骤 2：** 运行，预期失败；**步骤 3：** 实现，复用 `verdict`、`check_runs`、`fmt_*`；**步骤 4：** 测试通过，人工看图。
- [ ] **步骤 5：提交** `feat: M4 报告`

### Task 12：冒烟、Colab 与文档

**文件**：改 `scripts/run_smoke.py`、`tests/test_smoke.py`、`Makefile`、`notebooks/colab_m4.ipynb`、`CLAUDE.md`、`README.md`；新 `tests/test_smoke_m4.py`。

- [ ] **步骤 1：** `run_smoke.py` 加参数 `part=m123|m4|all`，默认 `all`。`m4` 依次为 `01`、`02`（`audit_m4=true`）、`03`、`10`、`11 valid`、`12`、`13 valid`、`11 test`、`13 test`、`14`、`15`，每步独立进程。`test_smoke.py` 改用 `m123`；`test_smoke_m4.py` 跑 `m4`，断言报告存在且不含 `nan`、`None`，第二遍运行时模型、文案分块、`ann.json` 的修改时间都不变。`Makefile` 把它设为独立目标 `test-smoke-m4`，`make -j5 test` 可并行。
- [ ] **步骤 2：** notebook 在数据部分之后依次为：检查 `split_locked` 与 `interim/`、`03` 与 `10`（高内存）、`11` 先跑 `seeds=[42]` 计时再跑全部、`12`、`13 stage=valid`、`CONFIRM_TEST = False` 保护的测试与 `14`、`15`、收尾。`test_smoke_m4.py` 用与 M3 相同的方式检查 notebook 只调用脚本，且 `stage=valid` 都在 `assert CONFIRM_TEST` 之前。
- [ ] **步骤 3：** `CLAUDE.md` 更新命令、数据流（10–15）、1K 的独立 `work_dir`，并加约定：默认历史截止到前一天；召回须排除已看过和尚不可用的视频；faiss 不与 torch、LightGBM 同进程。README 进度改为「代码完成，待训练」，补 1K 与文案表的 CC BY-SA 4.0 署名。
- [ ] **步骤 4：** 完整验证：`make lint`、`make -j5 test`、`make smoke`，人工通读合成数据报告。
- [ ] **步骤 5：** 在 Colab 上用同一提交跑一次 `run_smoke.py part=m4`，确认 faiss 与 sentence-transformers 的版本兼容。
- [ ] **步骤 6：提交** `feat: M4 全链路冒烟与 Colab 运行器`，随后用 `/code-review` 审整个分支。

### Task 13：真实数据运行

需要 Task 3 已锁定。由用户在 Colab 上操作，数据与特征用高内存运行时，训练用 GPU。

- [ ] **步骤 1：** 运行 `03`、`10`，记录用时与内存峰值，并打印 `work_dir` 已用大小和 Drive 剩余空间。后面还要写入文案向量（约 0.6 GB）、`tt` 的物品向量（约 0.6 GB）与各运行目录；剩余不足 5 GB 时停下，请用户清理后再继续。内存不足时停下，改用更大内存的运行时，不改特征代码：改动会影响 M1–M3 的特征指纹。
- [ ] **步骤 2：** `11 stage=valid seeds=[42]`，记录五组各自的用时与显存，据此估算其余种子的计算单元，告知用户后再继续。
- [ ] **步骤 3：** `12` 先看第一块给出的预计时长；`13 stage=valid` 跑完全部召回组。
- [ ] **步骤 4：** 只看验证结果，检查：指标无空值；最优轮次不是最后一轮；打乱检验结果；`itemcf` 选中的系数是否在网格边缘（在边缘就如实注明，不扩网格）；`tt` 的验证 Recall@200 是否高于 `pop`，若低于则先排查实现，不进入测试。向用户汇报，**经确认后**再跑测试。
- [ ] **步骤 5：** 运行 `11 stage=test`、`13 stage=test`、`14`、`15`，只跑一次，中途不换提交。
- [ ] **步骤 6：** 把 `audit_1k.*`、`m4_sequence_recall.*`、`m4_spans.png` 写入仓库，README 填实测结果，进度改为「已完成」。

**完成标准**：序列长度曲线、全库分桶召回表、ANN 表齐全，每条结论都符合判定规则。

## 已知局限（写进报告）

- 只有 1,000 个用户，用户 bootstrap 的区间会比 Pure 宽；结论不外推到新用户。
- 视频库只含这 1,000 人当月看过的视频，零曝光视频的召回率被高估，用零曝光随机推荐一行作参照。
- 真实长播来自线上推荐系统的曝光，没曝光过的好视频算作未命中，召回率是下界，且偏向与线上策略相似的模型。
- 历史只含普通流量；训练期前几天的历史不足 1000 条。
- 检索只用一级类目，不代表语义检索 SIM 的上限。

## 不做

- 1K 上的热度、LightGBM、DeepFM 精排基线：长度曲线的基线是 `seq0`。
- 多路召回融合与漏斗：M5。
- 长度 10、20、2000，SASRec，语义检索，IVFPQ：设计文档 6.6 的可选扩展。
- 温度、维度、负样本数的网格搜索：每次只改一个因素。
