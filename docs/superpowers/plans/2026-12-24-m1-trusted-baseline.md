# M1 可信基线 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把仓库重构为 `feedrec`，在 KuaiRand-Pure 上产出无泄露、带置信区间的热度 / LightGBM / DeepFM 基线。

**Architecture:** 原始 CSV → 统一日志 Parquet → 时间切分与标签 → 按天滚动的 `FeaturePipeline`（离线、在线同一入口）→ 三个基线 → 预测文件 → 统一评估与报告。脚本只做编排，逻辑都在 `src/feedrec/`。合成数据生成与真实数据同布局的 CSV，因此测试覆盖完整链路。

**Tech Stack:** Python 3.10–3.13、Polars、PyTorch、LightGBM、scikit-learn、OmegaConf、MLflow、pytest、ruff

**Spec:** `docs/superpowers/specs/2026-12-24-kuairand-feed-rec-design.md`

## Global Constraints

- 包名 `feedrec`，版本 `2.0.0`，`requires-python = ">=3.10,<3.14"`。
- 文档字符串、日志、注释用中文；库代码用 `get_logger`，不用 `print`；模块开头写 `from __future__ import annotations`。
- 切分（闭区间）：预热 4/08–4/10，训练 4/11–4/24，验证 4/25–4/29，测试 4/30–5/08，年份 2022。
- 滚动窗口只有 1 天和 3 天，只用样本日期之前的**普通流量**。
- 禁用 `video_features_statistic*` 文件；禁用列 `visible_status`、`user_active_degree`、`is_lowactive_period`，以及所有 `follow_user_num*`、`fans_user_num*`、`friend_user_num*`。
- `user_features` 只用 `register_days` 和 `onehot_feat0`–`onehot_feat17`，并可用开关整体去除。
- 随机种子 `[42, 2026, 7733]`；bootstrap 1000 次，按用户重采样，95% 区间。
- LightGBM 与 torch 不在同一进程中导入。
- 数据、特征、模型、预测文件不入库；结果 JSON 和报告入库。
- 报告不接受 `split="valid"` 的结果。
- 测试只需 CPU，不联网。

## Review Focus

1. Colab 中途断开，留下写到一半的文件 → 所有产物先写临时文件再改名；重跑时跳过已完成部分，从检查点续训。（Task 4、10、12）
2. 测试期出现训练时没见过的视频、作者、`tab` 或类目 → 走哈希桶或未知编号 0，统计特征回落到先验，不产生空值。（Task 8）
3. 点赞太稀疏，某切分没有同时含正负样本的用户 → GAUC 返回 `nan`，报告显示 `—`，不能显示成 0 或 0.5。（Task 9、10）
4. 日志含重复行、`duration_ms<=0`、负的播放时长 → 去重；时长非正的行删除并计数；负播放时长置 0。（Task 3）
5. 类目表缺少某些视频，或类目编码为 `-124` → 视频保留，类目为未知 0。（Task 3）

## 文件结构

```
configs/{base,pure,smoke}.yaml
src/feedrec/
  config.py                      load_config
  utils/{device,io,logger,seed}.py
  data/{schema,synthetic,download,convert,labels,split,audit}.py
  features/{rolling,pipeline}.py
  quality/contracts.py
  eval/{rank_metrics,bootstrap,recall_metrics,results,report}.py
  rank/{popularity,lgb,deepfm,trainer}.py
  rerank/mmr.py                  由 v1 迁入，M5 使用
scripts/{00_download,01_prepare,02_audit,03_features,04_train,05_report,run_smoke}.py
notebooks/colab_runner.ipynb
```

工作目录约定（`cfg.work_dir`，Colab 上位于 Drive）：`raw/`、`interim/`、`features/`、`runs/`、`mlruns/`。

---

### Task 1: 归档 v1 并迁移为 feedrec

**Files:**
- Delete: `app/`、`notebooks/`、`reports/`、`scripts/`、`configs/`、`requirements.txt`、`README_EN.md`、`docs/design_decisions.md`、`docs/superpowers/specs/2026-05-19-plan-b-enhancement-design.md`，以及 `src/ecom_rec/` 和 `tests/` 中下面未列为迁移的文件
- Move: `src/ecom_rec/utils/{device,io,logger,seed}.py` → `src/feedrec/utils/`；`eval/{rank_metrics,recall_metrics}.py` → `src/feedrec/eval/`；`rank/{deepfm,trainer,lgb}.py` → `src/feedrec/rank/`；`pipeline/rerank.py` → `src/feedrec/rerank/mmr.py`
- Modify: `pyproject.toml`、`Makefile`、`.gitignore`、`tests/test_recall_metrics.py`
- Create: `tests/test_mmr.py`（取自 `test_pipeline.py` 的 4 个 MMR 测试）、`tests/test_import_isolation.py`

**Interfaces:**
- Produces: `feedrec.utils.device.pick_device(prefer="auto")`、`feedrec.utils.logger.get_logger(name)`、`feedrec.utils.seed.set_seed(seed)`、`feedrec.utils.io.read_parquet(path)`、`feedrec.utils.io.write_parquet(df, path)`、`feedrec.utils.io.write_json(obj, path)`；两个写函数都是原子写

- [ ] **Step 1: 打标签** `git tag v1.0-amazon 189428c`，确认 `git show v1.0-amazon:README.md` 有输出，再 `git push origin v1.0-amazon`
- [ ] **Step 2: 用 `git mv` / `git rm` 完成迁移与删除**，所有 `__init__.py` 留空（v1 在其中导入 torch 会破坏进程隔离）
- [ ] **Step 3: 改 `pyproject.toml`**：`build-backend = "setuptools.build_meta"`；依赖为 `polars>=1.0,<2.0`、`pyarrow>=17`、`numpy>=1.26`、`scikit-learn>=1.5,<2`、`lightgbm>=4.5,<5`、`torch>=2.4`、`omegaconf>=2.3,<3`、`mlflow>=2.16`、`tqdm`、`rich`、`requests`；dev 为 `pytest>=8.3`、`ruff>=0.7`
- [ ] **Step 4: 建环境** `uv venv .venv && uv pip install -e ".[dev]"`；`.gitignore` 加 `work/`，并确认 `.venv/` 已忽略
- [ ] **Step 5: 写失败测试**

```python
# tests/test_import_isolation.py
def _modules_after(stmt: str) -> set[str]:
    out = subprocess.run([sys.executable, "-c", f"{stmt}; import sys; print(' '.join(sys.modules))"],
                         capture_output=True, text=True, check=True).stdout
    return set(out.split())

def test_lgb_path_does_not_import_torch():
    assert "torch" not in _modules_after(
        "import feedrec.rank.lgb, feedrec.eval.rank_metrics, feedrec.utils.seed, feedrec.utils.io")

def test_deepfm_path_does_not_import_lightgbm():
    assert "lightgbm" not in _modules_after("import feedrec.rank.deepfm, feedrec.rank.trainer")

def test_write_parquet_is_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(pl.DataFrame, "write_parquet", _raise_oserror)
    with pytest.raises(OSError):
        write_parquet(pl.DataFrame({"a": [1]}), tmp_path / "x.parquet")
    assert not (tmp_path / "x.parquet").exists()
```

- [ ] **Step 6: 运行** `pytest -v`，预期 torch 隔离与原子写测试 FAIL
- [ ] **Step 7: 实现**：`seed.py` 仅当 `"torch" in sys.modules` 时设置 torch 种子；`io.py` 写同目录 `.tmp` 文件后 `os.replace`
- [ ] **Step 8: 运行** `pytest -v && ruff check src tests`，预期全过
- [ ] **Step 9: Commit** `refactor: 归档 v1 并迁移为 feedrec`

---

### Task 2: 配置与合成数据

**Files:**
- Create: `configs/base.yaml`、`configs/pure.yaml`、`configs/smoke.yaml`、`src/feedrec/config.py`、`src/feedrec/data/synthetic.py`、`tests/conftest.py`
- Test: `tests/test_config.py`、`tests/test_synthetic.py`

**Interfaces:**
- Produces: `load_config(profile: str, overrides: list[str] = ()) -> DictConfig`；`config_hash(cfg) -> str`（12 位，不含 `work_dir`）；`make_synthetic(raw_dir: Path, n_users=200, n_videos=300, seed=0) -> None`
- 配置键：`work_dir`、`seeds`、`split.{warmup,train,valid,test}`（各为 `[起, 止]` ISO 日期）、`split_locked`、`single_column_tabs`、`features.{windows,use_user_table,min_freq,hash_buckets}`、`targets`、`lgb.*`、`deepfm.*`、`n_boot`

关键取值：`base.yaml` 中 `windows: [1, 3]`、`min_freq: 5`、`targets: [is_click, long_view, is_like]`（`is_skip` 只产出标签，M2 再训练）。`pure.yaml` 中 `split_locked: false`、`single_column_tabs: null`、`hash_buckets: 1024`。`smoke.yaml` 中 `split_locked: true`、`single_column_tabs: [1]`、`seeds: [42, 2026]`、`n_boot: 50`，模型 1–2 轮。

合成数据写入 `raw_dir/KuaiRand-Pure/data/`，文件名和列名与官方一致，含 `kuairand_video_categories.csv`。必须包含：`tab=1` 单列（`is_click` 严格等于有效播放公式）、`tab=0` 双列（未点击时 `play_time_ms=0`，约 30% 的点击播放不足 7 秒）；随机日志只在 4/22 之后；用户与类目之间有可学习的偏好；5 条重复行；3 条 `duration_ms=0`；10 个视频只在 4/30 之后出现；5 个视频不在类目表中。

- [ ] **Step 1: 写失败测试**

```python
def test_override_and_hash():
    a, b = load_config("smoke"), load_config("smoke", ["lgb.num_leaves=7"])
    assert b.lgb.num_leaves == 7 and config_hash(a) != config_hash(b)
    assert config_hash(a) == config_hash(load_config("smoke", ["work_dir=/other"]))

def test_pure_split_dates():
    assert load_config("pure").split.train == ["2022-04-11", "2022-04-24"]

def test_synthetic_layout(raw_dir):  # raw_dir 为 conftest 中 session 级 fixture
    names = {p.name for p in (raw_dir / "KuaiRand-Pure/data").glob("*.csv")}
    assert {"log_random_4_22_to_5_08_pure.csv", "log_standard_4_08_to_4_21_pure.csv",
            "log_standard_4_22_to_5_08_pure.csv", "user_features_pure.csv",
            "video_features_basic_pure.csv"} <= names
```

- [ ] **Step 2: 运行确认失败 → Step 3: 实现 → Step 4: 运行确认通过**：`pytest tests/test_config.py tests/test_synthetic.py -v`
- [ ] **Step 5: Commit** `feat: 配置加载与合成数据`

---

### Task 3: 转换与标签

**Files:**
- Create: `src/feedrec/data/schema.py`、`convert.py`、`labels.py`、`scripts/01_prepare.py`
- Test: `tests/test_convert.py`、`tests/test_labels.py`

**Interfaces:**
- Produces:
  - `schema.TARGETS = ("is_click", "long_view", "is_like", "is_skip")`、`schema.FORBIDDEN_COLUMNS: frozenset[str]`、`schema.OUTCOME_COLUMNS: frozenset[str]`（当次曝光的全部反馈、播放、停留字段）
  - `convert_raw(raw_dir: Path, interim_dir: Path) -> dict[str, int]`，写 `log.parquet`、`users.parquet`、`videos.parquet`，返回 `{"duplicates": n, "bad_duration": n}`
  - `log.parquet` 列：`user_id, video_id, date(pl.Date), time_ms, hour, tab, is_rand` 与全部反馈列、`play_time_ms, duration_ms`
  - `videos.parquet` 列：`video_id, author_id, upload_dt(pl.Date), upload_type, video_type, music_type, first_tag, cat1, cat2`
  - `detect_single_column_tabs(log, min_rows=1000, threshold=0.99) -> list[int]`
  - `add_labels(log, single_tabs: list[int]) -> pl.DataFrame`，新增可空列 `is_skip`

`hour = hourmin // 100`。单列判断：`valid` 为官方有效播放公式，要求 `P(valid | click=1)` 与 `P(click=1 | valid)` 都不低于阈值。不能用总体一致率，否则点击率低的双列 `tab` 也会显得一致。

- [ ] **Step 1: 写失败测试**

```python
def test_convert_cleans(raw_dir, tmp_path):
    stats = convert_raw(raw_dir, tmp_path)
    log = pl.read_parquet(tmp_path / "log.parquet")
    videos = pl.read_parquet(tmp_path / "videos.parquet")
    assert stats == {"duplicates": 5, "bad_duration": 3}
    assert log["play_time_ms"].min() >= 0 and log["duration_ms"].min() > 0
    assert log.schema["date"] == pl.Date
    assert videos["cat1"].null_count() == 0
    assert videos.filter(pl.col("cat1") == 0).height >= 5
    assert not schema.FORBIDDEN_COLUMNS & (set(log.columns) | set(videos.columns))

def test_detects_only_single_column(log):
    assert detect_single_column_tabs(log, min_rows=100) == [1]

def test_skip_label():
    # 列：tab, is_click, is_hate, play_time_ms, duration_ms -> 期望
    cases = [(1, 0, 0, 1000, 10000, 1),     # 单列秒滑
             (1, 1, 0, 9000, 10000, 0),     # 单列正常观看
             (0, 0, 0, 0, 10000, None),     # 双列未点击：无定义
             (0, 1, 0, 1000, 10000, 1),     # 双列点击后秒退
             (1, 0, 0, 1000, 4000, None),   # 视频短于 5 秒：无定义
             (0, 0, 1, 0, 10000, 1)]        # 点踩一律为正
    assert add_labels(_frame(cases), [1])["is_skip"].to_list() == [c[-1] for c in cases]
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_convert.py tests/test_labels.py -v`。类目表用 `scan_csv` 按出现过的视频过滤后再加载
- [ ] **Step 5: Commit** `feat: KuaiRand 转换与标签`

> 视频短于 5 秒时 `is_skip` 视为无定义而不是 0，因为很短的视频无法区分秒滑和看完。这是对设计文档的细化。

---

### Task 4: 下载

**Files:** Create `src/feedrec/data/download.py`、`scripts/00_download.py`；Test `tests/test_download.py`

**Interfaces:**
- Produces: `download(url: str, dest: Path, md5: str) -> None`；`extract(tar: Path, dest: Path) -> None`；`FILES: dict[str, tuple[str, str]]`

`FILES` 取值：
- `https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz`，md5 `0820331067a3784d9691136f772b35a7`
- `https://zenodo.org/records/18159199/files/kuairand_video_categories.csv`，md5 `8a4c772d3d8f8cf65fa1e1eb896f4177`

- [ ] **Step 1: 写失败测试**（用本地 `http.server`，不联网）
  - `test_download_ok`：内容与 md5 正确，无 `.part` 残留
  - `test_bad_md5_raises`：抛 `ValueError`，且 `dest` 不存在
  - `test_skip_when_valid`：已有正确文件时服务端请求数为 0
  - `test_resume_partial`：已有 `.part` 时发送 `Range` 头；服务端忽略 `Range` 返回 200 时从头写，最终内容仍正确
  - `test_extract_skips_forbidden`：包内含 `video_features_statistic_pure.csv` 时不解压该文件；使用 `tarfile` 的 `filter="data"`
- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_download.py -v`
- [ ] **Step 5: Commit** `feat: 数据下载与校验`

---

### Task 5: 时间切分与契约

**Files:** Create `src/feedrec/data/split.py`、`src/feedrec/quality/contracts.py`；Test `tests/test_split.py`

**Interfaces:**
- Produces: `assign_split(log, cfg) -> pl.DataFrame`（新增 `split` 列，取值 `warmup/train/valid/test`）；`class DataContractViolation(Exception)`；`check_temporal_disjoint(df)`；`check_feature_columns(names: list[str])`；`require_locked(cfg)`

- [ ] **Step 1: 写失败测试**

```python
def test_boundaries(log, cfg):
    d = assign_split(log, cfg).group_by("split").agg(lo=pl.col("date").min(), hi=pl.col("date").max())
    got = {r["split"]: (str(r["lo"]), str(r["hi"])) for r in d.to_dicts()}
    assert got == {"warmup": ("2022-04-08", "2022-04-10"), "train": ("2022-04-11", "2022-04-24"),
                   "valid": ("2022-04-25", "2022-04-29"), "test": ("2022-04-30", "2022-05-08")}

def test_overlap_raises(split_log):      # 把一条 valid 的 time_ms 改到训练期内
    with pytest.raises(DataContractViolation): check_temporal_disjoint(_corrupt(split_log))

@pytest.mark.parametrize("bad", ["visible_status", "play_time_ms", "is_click", "fans_user_num_range"])
def test_forbidden_feature_raises(bad):
    with pytest.raises(DataContractViolation): check_feature_columns(["video_long_view_3d", bad])

def test_unlocked_config_blocks_training():
    with pytest.raises(DataContractViolation, match="审计"): require_locked(load_config("pure"))
```

- [ ] **Step 2: 确认失败 → Step 3: 实现**（`require_locked` 在 `split_locked` 为假或 `single_column_tabs` 为空时抛错）**→ Step 4: 确认通过**：`pytest tests/test_split.py -v`
- [ ] **Step 5: Commit** `feat: 全局时间切分与数据契约`

---

### Task 6: 数据审计

**Files:** Create `src/feedrec/data/audit.py`、`scripts/02_audit.py`；Test `tests/test_audit.py`

**Interfaces:**
- Consumes: `assign_split`、`add_labels`、`detect_single_column_tabs`
- Produces: `run_audit(log, cfg) -> dict`；脚本写 `reports/audit_<profile>.json` 和同名 `.md`

返回键：`detected_single_tabs`（只用预热期和训练期日志判断）、`daily`（日期 × `is_rand`：曝光数、用户数、各目标正样本率）、`tabs`（每个 `tab` 的占比与两个条件概率）、`coverage`（切分 × `is_rand` × 目标：曝光数、用户数、人均曝光、可计算 GAUC 的用户占比）。

- [ ] **Step 1: 写失败测试**：`detected_single_tabs == [1]`；`daily` 覆盖 31 天；`coverage` 的占比与 `polars` 手工分组结果一致；修改测试期日志的 `is_click` 不改变 `detected_single_tabs`；结果可被 `json.dumps`
- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_audit.py -v`
- [ ] **Step 5: Commit** `feat: 数据审计报告`

---

### Task 7: 滚动统计

**Files:** Create `src/feedrec/features/rolling.py`；Test `tests/test_rolling.py`

**Interfaces:**
- Produces:
  - `estimate_prior(log, keys: list[str], target: str) -> tuple[float, float]`，返回 `(均值, 强度)`
  - `rolling_table(log, keys: list[str], targets: list[str], windows: list[int], priors: dict[str, tuple[float, float]], prefix: str) -> pl.DataFrame`
  - 输出列：`keys, date, {prefix}_{target}_{w}d, {prefix}_imp_rank_{w}d`；`date` 是**使用日期**，统计区间为 `[date-w, date-1]`

做法：先按 `keys, date` 聚合正样本数和有效分母（目标为空的行不计入分母），再把每天的计数平移 1..w 天后求和。排名为该使用日期内曝光量的分位，取值 (0, 1]。先验用 Beta-Binomial 矩估计，强度限制在 [1, 1000]。

- [ ] **Step 1: 写失败测试**

```python
def test_excludes_same_day_and_future():
    log = _log([("v1", "2022-04-08", 1), ("v1", "2022-04-09", 0), ("v1", "2022-04-10", 0)])
    t = rolling_table(log, ["video_id"], ["is_click"], [1, 3], {"is_click": (0.5, 2.0)}, "video")
    r = t.filter(pl.col("date") == date(2022, 4, 9)).row(0, named=True)
    assert r["video_is_click_1d"] == pytest.approx((1 + 0.5 * 2) / (1 + 2))
    r = t.filter(pl.col("date") == date(2022, 4, 11)).row(0, named=True)
    assert r["video_is_click_1d"] == pytest.approx((0 + 1) / (1 + 2))
    assert r["video_is_click_3d"] == pytest.approx((1 + 1) / (3 + 2))

def test_null_target_not_in_denominator():       # 2 行 is_skip 为 [1, None]，强度 2、均值 0.5 → (1+1)/(1+2)

def test_matches_naive_recompute(log):           # 随机抽 50 个 (键, 日期)，与逐行过滤重算比较，误差 < 1e-9

def test_prior_strength_adapts():                # 各视频点击率相同的数据，强度高于点击率差异大的数据
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_rolling.py -v`
- [ ] **Step 5: Commit** `feat: 按天滚动统计`

---

### Task 8: FeaturePipeline

**Files:** Create `src/feedrec/features/pipeline.py`、`scripts/03_features.py`；Modify `src/feedrec/quality/contracts.py`；Test `tests/test_pipeline.py`

**Interfaces:**
- Consumes: Task 5、7
- Produces:
  - `FeaturePipeline(cfg)`；`.fit(train_log, users, videos)`；`.update_state(standard_log)`；`.transform(rows) -> pl.DataFrame`；`.save(dir)`、`.load(dir)`
  - `.dense: list[str]`、`.sparse: list[str]`、`.vocab_sizes: dict[str, int]`
  - `transform` 的输入只需 `user_id, video_id, date, hour, tab, duration_ms`；其他列原样透传。离线批量与在线单行都用它
  - `check_rolling_integrity(pipeline, log, rows)`、`check_parity(pipeline, rows)`
  - 脚本写 `features/{train,valid,test_biased,test_random}.parquet` 与 `features/pipeline/`，`train/valid/test_biased` 为普通流量

特征清单：
- 稠密：视频、作者、`cat1`、用户 × 四个目标 × 两个窗口的平滑率，及各自的曝光排名；用户×作者、用户×`cat1` 的 `long_view` 平滑率；`log1p(duration_ms)`、`log1p(发布天数)`（下限 0）、`log1p(register_days)`。用训练集均值和标准差标准化。
- 稀疏：`user_id`、`video_id`、`author_id`、`cat1`、`cat2`、`first_tag`、`music_type`、`upload_type`、`video_type`、`tab`、`hour`、时长桶（训练集 10 等频）、`onehot_feat0`–`17`。编号 0 为未知。
- `video_id`、`author_id` 训练期出现不足 `min_freq` 次时进入哈希桶 `len(vocab) + 1 + id % hash_buckets`；其他列未知值为 0。
- 滚动率缺失时填该目标先验均值，排名缺失填 0。

- [ ] **Step 1: 写失败测试**

```python
def test_no_nulls_and_in_range(pipe, test_rows):       # test_rows 含训练期未见过的视频
    out = pipe.transform(test_rows)
    assert out.select(pipe.dense + pipe.sparse).null_count().sum_horizontal().item() == 0
    assert all(0 <= out[c].min() and out[c].max() < pipe.vocab_sizes[c] for c in pipe.sparse)

def test_unseen_video_is_hashed(pipe, new_video_row):
    assert pipe.transform(new_video_row)["video_id_idx"][0] > pipe.vocab_len("video_id")

def test_unseen_tab_is_unknown(pipe, row):
    assert pipe.transform(row.with_columns(tab=pl.lit(99)))["tab_idx"][0] == 0

def test_single_row_equals_batch(pipe, rows):          # 离线与在线一致
    batch = pipe.transform(rows)
    for i in (0, 7, 42):
        assert_frame_equal(pipe.transform(rows[i]), batch[i])

def test_future_labels_do_not_change_features(cfg, log, users, videos):
    # 把 4/30 及以后的反馈全部翻转，4/30 当天样本的特征必须不变

def test_random_traffic_not_in_state(pipe_inputs):     # update_state 收到 is_rand=1 的行时抛 DataContractViolation

def test_save_load_roundtrip(pipe, rows, tmp_path):

def test_user_table_switch(cfg_no_user):               # use_user_table=false 时不含 register_days 和 onehot_feat*
```

稀疏输出列统一命名 `{原列}_idx`，`.sparse` 与 `.vocab_sizes` 的键都用这个名字。`vocab_len(col) -> int` 返回独立编号个数。

- [ ] **Step 2: 确认失败 → Step 3: 实现**；`transform` 必须保持输入行序；`03_features.py` 先调用 `require_locked`，落盘前依次运行四项契约检查 **→ Step 4: 确认通过**：`pytest tests/test_pipeline.py -v`
- [ ] **Step 5: Commit** `feat: 离线在线同源特征管线`

---

### Task 9: 指标与置信区间

**Files:** Modify `src/feedrec/eval/rank_metrics.py`；Create `src/feedrec/eval/bootstrap.py`；Test `tests/test_rank_metrics.py`、`tests/test_bootstrap.py`

**Interfaces:**
- Produces:
  - `compute_auc(y, s) -> float`、`compute_logloss(y, p) -> float`；单一类别时 AUC 返回 `nan`（v1 返回 0）
  - `per_user_auc(y, s, user_ids) -> pl.DataFrame[user_id, auc, n]`，只含正负样本都有的用户
  - `gauc(table, weight: Literal["imp", "user"] = "imp") -> float`，空表返回 `nan`
  - `valid_user_ratio(y, user_ids) -> float`
  - `CI = NamedTuple(mean, lo, hi)`；`bootstrap_gauc(tables, n_boot, seed=42) -> CI`；`bootstrap_diff(a, b, n_boot, seed=42) -> CI`；`tables`、`a`、`b` 是每个种子一张表的列表，每次重采样对用户抽样后先算各种子 GAUC 再平均

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.parametrize("y", [[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
def test_all_ties_is_half(y):
    assert gauc(per_user_auc(np.array(y), np.full(5, 0.5), np.zeros(5, int))) == 0.5

def test_matches_sklearn_per_user():      # 20 个用户的随机整数分数（含同分），逐用户与 roc_auc_score 一致

def test_single_class_users_excluded_and_empty_is_nan():
    t = per_user_auc(np.array([1, 1, 0, 0]), np.arange(4.0), np.array([1, 1, 2, 2]))
    assert t.height == 0 and math.isnan(gauc(t))
    assert math.isnan(compute_auc(np.ones(3), np.arange(3.0)))

def test_weights_differ():                # 用户 A：10 次曝光 AUC=1；用户 B：2 次曝光 AUC=0 → imp 为 10/12，user 为 0.5

def test_diff_of_identical_models_is_zero():
    assert bootstrap_diff([t], [t], 200) == (0.0, 0.0, 0.0)

def test_ci_reproducible_and_contains_mean():

def test_diff_requires_same_users():      # 用户集合不一致时抛 ValueError
```

- [ ] **Step 2: 确认失败 → Step 3: 实现**（分组名次用 Polars `rank("average").over("user_id")`；bootstrap 用多项分布权重做矩阵运算，不逐次重建表）**→ Step 4: 确认通过**：`pytest tests/test_rank_metrics.py tests/test_bootstrap.py -v`
- [ ] **Step 5: Commit** `feat: 修复 GAUC 同分处理并加入置信区间`

---

### Task 10: 结果记录与报告

**Files:** Create `src/feedrec/eval/results.py`、`src/feedrec/eval/report.py`、`scripts/05_report.py`；Test `tests/test_report.py`

**Interfaces:**
- Produces:
  - `run_dir(cfg, model, target, seed) -> Path`：`work_dir/runs/{model}-{target}-s{seed}-{config_hash}`
  - `save_predictions(dir, split, df[user_id, y, score])`
  - `save_run(dir, meta: dict, metrics: dict[str, dict]) -> None`：写 `result.json` 并记录 MLflow；`meta` 必含 `model, target, seed, config_hash, git_sha`
  - `is_done(dir, split) -> bool`
  - `render_report(cfg, split: str, models, baseline: str) -> str`，`split` 只接受 `test_biased`、`test_random`
  - `05_report.py` 写 `reports/m1_baselines.md` 与 `reports/m1_baselines.json`

每个目标一张表，列为：模型、GAUC（95% CI）、用户等权 GAUC、AUC、LogLoss、有效用户占比、相对基线 GAUC 差值（95% CI）。差值区间跨零时标注"无显著差异"。表下注明切分、种子、配置哈希、git 提交号。

- [ ] **Step 1: 写失败测试**
  - `render_report(split="valid")` 抛 `ValueError`
  - 缺少某个种子的运行时抛 `FileNotFoundError`，信息中列出缺少的运行名
  - `nan` 显示为 `—`
  - 差值区间跨零时出现"无显著差异"，不跨零时不出现
  - 工作区有未提交改动时 `git_sha` 以 `-dirty` 结尾
  - 不同 `git_sha` 或 `config_hash` 的结果混用时抛 `ValueError`
- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_report.py -v`
- [ ] **Step 5: Commit** `feat: 结果记录与自动报告`

---

### Task 11: 热度与 LightGBM 基线

**Files:** Create `src/feedrec/rank/popularity.py`、`scripts/04_train.py`；Modify `src/feedrec/rank/lgb.py`；Test `tests/test_baselines.py`

**Interfaces:**
- Consumes: Task 8 的特征文件、Task 9、10
- Produces: `PopularityRanker(target)`，`.predict(df) -> np.ndarray`，直接返回 `video_{target}_3d` 反标准化后的值；`LGBRanker(params)`，`.fit(train, valid, dense, sparse, target)`、`.predict(df)`、`.save(path)`、`.load(path)`
- 脚本：`04_train.py profile=pure model=<popularity|lgb|deepfm> stage=<valid|test>`，逐个目标和种子运行。`stage=valid` 训练并只写验证指标；`stage=test` 要求模型已存在，只做预测，写 `test_biased` 与 `test_random`，已完成则跳过
- `popularity` 无随机性，三个种子写相同结果，以便统一配对

LightGBM 参数：`num_leaves 63`、`learning_rate 0.05`、`n_estimators 1000`、`early_stopping_rounds 50`、`feature_fraction 0.8`、`bagging_fraction 0.8`、`bagging_freq 1`、`min_data_in_leaf 100`。稀疏列作为类别特征，但不含 `user_id_idx`、`video_id_idx`、`author_id_idx`（基数过高，信息已由滚动统计表达）。

- [ ] **Step 1: 写失败测试**：两个模型的预测都在 [0, 1] 且长度一致；LightGBM 保存再加载后预测完全相同（v1 的 `load` 丢失特征名）；合成数据验证集 `long_view` 上 LightGBM 的 GAUC 大于 0.55；`stage=test` 在无模型时报错；重复执行 `stage=test` 不改写 `result.json` 的修改时间
- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_baselines.py -v`
- [ ] **Step 5: Commit** `feat: 热度与 LightGBM 基线`

---

### Task 12: DeepFM 与可续训训练器

**Files:** Modify `src/feedrec/rank/deepfm.py`、`trainer.py`、`scripts/04_train.py`；Test `tests/test_trainer.py`

**Interfaces:**
- Produces: `DeepFM(dense_dim, vocab_sizes, embedding_dim=16, hidden=(256, 128, 64), dropout=0.3)`，`.forward(dense, sparse) -> logits (batch,)`；`train_model(model, train, valid, cfg, ckpt_dir, seed) -> dict`；`predict(model, data, batch_size) -> np.ndarray`；`to_tensors(df, dense, sparse, target) -> TensorData`

要求：删除未使用的 `l2_loss`，改用 AdamW 的 `weight_decay`；早停指标为验证集 GAUC；**训练结束一律恢复最优权重**（v1 只在触发早停时恢复）；每轮原子写 `last.pt`，内容为模型、优化器、GradScaler、轮次、最优权重、早停计数、历史、随机数状态；存在 `last.pt` 时自动续训；CUDA 上支持 bf16 则用 bf16，否则 fp16 加 GradScaler，其余设备 fp32；数据整体放在设备上按索引取批，不用 DataLoader。

- [ ] **Step 1: 写失败测试**

```python
def test_restores_best_even_without_early_stop(monkeypatch):
    # 令验证 GAUC 依次为 0.6, 0.7, 0.5，共 3 轮、patience=5；返回模型的权重等于第 2 轮

def test_resume_equals_uninterrupted(tmp_path):
    # CPU 上连续训练 4 轮，与训练 2 轮中断后续训至 4 轮，最终权重逐元素相等

def test_corrupt_checkpoint_restarts(tmp_path):
    # last.pt 为无效字节时记录警告并从头训练

def test_unknown_index_has_zero_embedding():

def test_learns_signal():                 # 合成数据 long_view 验证 GAUC > 0.55
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest tests/test_trainer.py -v`
- [ ] **Step 5: Commit** `feat: DeepFM 与断点续训`

---

### Task 13: 全链路冒烟、Colab 与文档

**Files:** Create `scripts/run_smoke.py`、`notebooks/colab_runner.ipynb`；Rewrite `README.md`、`CLAUDE.md`、`Makefile`；Test `tests/test_smoke.py`

**Interfaces:**
- Consumes: 全部脚本
- Produces: `run_smoke.py work_dir=<dir>`：生成合成数据，以子进程依次运行 01–05 脚本（每个模型单独一个进程），报告写入 `work_dir/reports/`，不碰仓库的 `reports/`

Colab notebook 单元，每个单元只调用脚本：
1. 挂载 Drive，设置 `COMMIT` 与 `WORK_DIR=/content/drive/MyDrive/feedrec`
2. 克隆仓库并检出 `COMMIT`，`pip install -e .`，打印 GPU 型号
3. 下载与转换
4. 审计（**到此暂停，把 `reports/audit_pure.*` 交回**）
5. 特征
6. 三个模型 `stage=valid`
7. 三个模型 `stage=test`
8. 报告，并把 `reports/` 复制到 Drive

特征文件由 `04_train.py` 在 `local_cache` 配置非空时先复制到本地磁盘再读取。README 写项目问题、数据署名（KuaiRand，CC BY-SA 4.0）、运行方式、当前进度；结果表引用自动报告，在真实结果产出前写"尚未产出"。CLAUDE.md 更新为 v2 的命令、约定和契约。Makefile 只留 `install`、`test`、`lint`、`smoke`。

- [ ] **Step 1: 写失败测试**：`run_smoke.py` 退出码为 0；报告含三个模型、两个测试切分、置信区间；再次运行时 DeepFM 不重新训练；notebook 是合法 JSON 且不含训练逻辑（无 `import torch`、`import lightgbm`）
- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 运行** `pytest -v && ruff check src tests scripts && make smoke`，预期全过
- [ ] **Step 5: Commit 并推送** `feat: 全链路冒烟、Colab 运行器与文档`

---

### Task 14: 真实数据运行（需要用户操作 Colab）

- [ ] **Step 1（用户）**：运行 notebook 单元 1–4，交回 `audit_pure.json`
- [ ] **Step 2**：审查审计结果并与用户确认
  - `detected_single_tabs` 写入 `configs/pure.yaml`
  - 普通流量测试段 `long_view` 的有效用户占比低于 20% 时，提出调整切分日期；调整原因写入设计文档 4.1
  - 确认后设 `split_locked: true`，提交并推送
- [ ] **Step 3（用户）**：更新 `COMMIT`，运行单元 5–6，交回验证结果与消耗的计算单元
- [ ] **Step 4**：检查验证结果。任一模型 `long_view` GAUC 不高于 0.5，或 LightGBM 不如热度，先用 superpowers:systematic-debugging 排查，不进入测试
- [ ] **Step 5（用户）**：用 `features.use_user_table=false` 额外跑一次 LightGBM `stage=valid`，作为用户表泄露风险的消融
- [ ] **Step 6（用户）**：运行单元 7–8，测试集只跑这一次，交回 `reports/`
- [ ] **Step 7**：提交报告，更新 README，写三条以内的结论和局限；用实测消耗估算 M2 的算力
