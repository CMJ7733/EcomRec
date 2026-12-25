# M2 多目标与时长 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 M1 的特征与评估之上，产出多目标、时长、校准三张消融表，以及融合对比，全部带 3 个种子和置信区间。

**Architecture:** 一次运行 =（模型，种子），写一份含全部样本、全部目标的联合预测文件；校准、融合和报告只读预测文件，不加载模型，也不导入 torch。训练循环沿用 M1 的 `train_model`，只增加可替换的损失和早停函数。特征不重建，播放时长在训练时从 `interim/log.parquet` 逐行对齐取得。

**Tech Stack:** Python 3.10–3.13、Polars、PyTorch、scikit-learn、OmegaConf、pytest、ruff。不新增依赖。

**Spec:** `docs/superpowers/specs/2026-12-24-kuairand-feed-rec-design.md`（4.2、4.3、6.1、7、10 节）

## Global Constraints

- 沿用 M1 的全部约定：时间切分、种子 `[42, 2026, 7733]`、按用户 bootstrap 1000 次、GAUC 按（原始 `user_id`，`date`）分组、原子写、中文注释与日志。
- **不改特征，不重跑 `01`–`03`**。M1 的运行目录名必须不变，已有结果不失效。
- **测试集只跑一次**：选模型、拟合校准、搜融合权重都只用 `valid`。M2 的超参数在本计划中写死，不按验证结果调整。
- 当次曝光的 `play_time_ms` 与各反馈列只能作标签，不能进入网络输入。
- 主结果用 `features.use_user_table=false`；M2 不跑带用户表的对照。
- `is_skip` 可为空：不计入该目标的损失和指标。
- LightGBM 与 torch 不在同一进程；报告、校准、融合模块不得导入 torch。
- 每个对比只改一个因素，除此之外嵌入维度、优化器、批大小、轮数、早停规则完全相同。
- 报告由脚本生成，不手改；README 不写未实测的数字。

## Review Focus

1. Colab 在 `single` 训练到第 3 个目标时断开 → 前两个目标不重训，第 3 个从检查点继续，最终权重与不中断时一致。（Task 3）
2. 某批样本的 `is_skip` 全部为空 → 损失为有限值，该目标梯度为 0，不产生 `nan`。（Task 2）
3. 重跑过 `01` 或换了数据，日志与特征行序不再一致 → 报错终止，不能静默错配播放时长。（Task 4）
4. 测试集出现验证集没有的 `tab`，或某 `tab` 点赞正样本太少 → 用全局校准器，不报错、不产生空值。（Task 5）
5. 预测概率恰为 0 或 1（Isotonic 常见）→ 融合分与 LogLoss 仍为有限值。（Task 5）

## 关键决定

设计文档没有写明、由本计划定下的选择。**审阅时请重点看这一节。**

| # | 决定 | 理由 |
|---|---|---|
| 1 | "参数量对齐"指**每个网络**的非嵌入参数相同（误差 5% 内）。单塔为每个目标各训练一个网络，总参数约为多目标模型的 4 倍 | 多目标若胜出，不能归因于容量更大；报告同时列出总参数量，说明单塔的部署成本 |
| 2 | 单塔就是"1 个专家、1 个目标"的 MMoE，不用 DeepFM | DeepFM 含 FM 部分，直接比会同时改变两个因素 |
| 3 | `tab` 门控是用 `tab` 向量对其余输入向量逐维缩放（`2·sigmoid`，零初始化，初始等于不缩放） | MMoE 的线性门已经以 `tab` 向量为输入，再加一个 `tab` 偏置是重复的 |
| 4 | 四个目标的损失等权相加，不调权重 | 调权重会给多目标模型额外的调参机会 |
| 5 | 多目标早停与选模看点击、长播、秒滑三者的平均 GAUC，**不含点赞** | 验证集只有 2.5% 的用户能计算点赞 GAUC，噪声过大。单塔的点赞网络仍按自己的 GAUC 早停，报告中注明这一差别 |
| 6 | 时长实验只用单列 `tab` 的样本 | 双列未点击时播放为 0，反映的是没点开，不是不想看；按点击筛选又会用到当次结果。单列约占曝光的 86% |
| 7 | WLR 用经典形式：正样本为 `is_click`，按播放秒数加权，负样本权重为 1 | 与设计文档的判断一致：几率会高估时长。只比排序，MAE 显示 `—` |
| 8 | D2Q 报告两个分数：还原成秒数的 `d2q`，和分位数本身 `d2q_quantile` | 还原成秒数会把时长影响加回来，用于 XAUC 与 MAE；分位数才是去偏后的兴趣分 |
| 9 | 增加指标"首位视频时长"：每个（用户，天）中得分最高视频的平均时长，对照组内平均 | 设计文档的问题 2 要解释"偏向长视频"，XAUC 与 MAE 看不出方向 |
| 10 | 融合固定使用 Platt 校准后的概率；目标为点击、长播、未秒滑三个 GAUC 的平均，对手是同一口径下验证集最佳的单路 | 幂乘需要各路概率可比；点赞噪声大，只报告、不参与搜索 |
| 11 | M1 的 DeepFM 不进入 M2 的配对表 | 它的测试结果来自旧提交，重跑等于第二次使用测试集。README 可以并列引用两份报告，但必须注明不是配对检验 |

## 执行分工

全部任务由 Claude 实现；Task 8 的 Colab 训练与测试由用户运行。每个任务先写失败测试再实现；实现时若发现测试本身有误，先说明原因再改，不为了通过而放宽断言。

- 在独立 worktree 中执行：`git worktree add .claude/worktrees/feedrec-m2 -b feat/m2-multitask`。
- 依赖由 Claude 安装：`uv venv .venv -p 3.12 && uv pip install -e ".[dev]"`。
- 各任务的 Commit 步骤由 Claude 在读过 diff、亲自跑过测试后执行，以用户同意提交为前提。
- 测试与实现出自同一方，因此合并前用 `/code-review` 对整个分支做一次独立审查，逐条判断是否成立后再改。

## 文件结构

```
configs/{base,smoke}.yaml             改：net、single、mmoe、ple、watch、calib、fusion
src/feedrec/
  rank/multitask.py                   新：Encoder、MMoE、PLE、build_net（只有网络结构）
  rank/losses.py                      新：masked_bce、log_mse、wlr_loss、quantile_mse
  rank/watch.py                       新：D2QTransform（numpy，不含 torch）
  rank/net_run.py                     新：run_net，编排（模型，种子）的训练与预测
  rank/trainer.py                     改：train_model 可换损失与早停函数；多列标签
  rank/run.py                         改：抽出 pending
  features/store.py                   改：SPLIT_FILTERS、attach_play_time
  eval/results.py                     改：模型名常量、model_params；save_predictions 不限列
  eval/report.py                      改：抽出 check_runs；格式化函数改为公开名
  eval/bootstrap.py                   改：bootstrap_composite_diff
  eval/watch_metrics.py               新：user_day_xauc、top1_duration
  eval/calibration.py                 新：TabCalibrator、ece、pcoc
  eval/fusion.py                      新：fuse、composite、search_weights
  eval/report_m2.py                   新：collect_m2、render_m2
scripts/{03_features,04_train,run_smoke}.py   改
scripts/06_report_m2.py               新：写 reports/m2_ablation.{md,json}
notebooks/colab_m2.ipynb              新
```

模型名：多目标 `single`、`mmoe`、`mmoe_tab`、`ple`；时长 `wt_log`、`wt_wlr`、`wt_d2q`。

---

### Task 1: 配置与运行标识

**Files:** Modify `configs/base.yaml`、`configs/smoke.yaml`、`src/feedrec/eval/results.py`；Test `tests/test_results_m2.py`

**Interfaces:**
- Produces（`eval/results.py`）：
  - `MTL_MODELS = ("single", "mmoe", "mmoe_tab", "ple")`、`WATCH_MODELS = ("wt_log", "wt_wlr", "wt_d2q")`
  - `model_params(cfg, model: str) -> dict | DictConfig | None`，供 `run_hash` 使用
  - `net_run_dir(cfg, model: str, seed: int) -> Path`：目标位写 `multi` 或 `watch`，如 `runs/mmoe-multi-s42-<hash>`
  - `save_predictions(path, split, pred)`：原样写出全部列

`model_params` 的取值：M1 模型返回 `cfg.get(model)`（与现在相同）；`single`、`ple` 为 `{net, own: 同名段}`；`mmoe`、`mmoe_tab` 为 `{net, own: cfg.mmoe}`；`wt_*` 为 `{net, own: cfg.single, watch}`。

`base.yaml` 新增：

```yaml
net:                        # M2 所有网络共用
  embedding_dim: 16
  dropout: 0.3
  lr: 0.001
  weight_decay: 0.00001
  batch_size: 4096
  epochs: 15
  patience: 3
  targets: [is_click, long_view, is_like, is_skip]
  select_targets: [is_click, long_view, is_skip]   # 验证集点赞太稀疏，不参与早停与选模
# 宽度使非嵌入参数对齐：150,145 / 149,476 / 147,234（45 个稠密、12 个稀疏特征）
single: {expert: [384, 128], tower: [64]}
mmoe: {n_experts: 4, expert: [112, 64], tower: [32]}
ple: {n_shared: 1, n_specific: 1, level1: 88, level2: 64, tower: [32]}
watch: {clip_quantile: 0.995, n_buckets: 20}
calib: {min_count: 200, n_bins: 20}
fusion: {grid: [0, 0.5, 1, 2]}
```

`smoke.yaml` 覆盖：`net.{embedding_dim: 8, batch_size: 512, epochs: 2}`、`single.{expert: [32, 16], tower: [8]}`、`mmoe.{n_experts: 2, expert: [16, 8], tower: [8]}`、`ple.{level1: 16, level2: 8, tower: [8]}`、`watch.n_buckets: 5`、`calib.min_count: 30`、`fusion.grid: [0, 1]`。

- [ ] **Step 1: 写失败测试**

```python
@pytest.fixture
def mk(tmp_path):
    def f(*overrides):
        c = load_config("pure", [f"work_dir={tmp_path}", *overrides])
        write_manifest(c, "b")
        return c
    return f

def test_m1_run_hashes_unchanged(mk):
    """M1 结果已写入报告，目录名一变就会触发重训和重测"""
    c = mk()
    assert {m: run_hash(c, m) for m in ("popularity", "lgb", "deepfm")} == {
        "popularity": "200d29955025", "lgb": "6de0003c3068", "deepfm": "233b4b3f5f96"}

@pytest.mark.parametrize("override, changed", [
    ("net.lr=0.01", {*MTL_MODELS, *WATCH_MODELS}),
    ("mmoe.n_experts=3", {"mmoe", "mmoe_tab"}),
    ("single.tower=[8]", {"single", *WATCH_MODELS}),
    ("watch.n_buckets=7", set(WATCH_MODELS)),
    ("calib.min_count=1", set()),
    ("fusion.grid=[1]", set()),
])
def test_hash_covers_only_own_params(mk, override, changed):
    models = ("deepfm", *MTL_MODELS, *WATCH_MODELS)
    before = {m: run_hash(mk(), m) for m in models}
    assert {m for m in models if run_hash(mk(override), m) != before[m]} == changed

def test_net_run_dir_names(mk):
    c = mk()
    assert net_run_dir(c, "mmoe", 42).name.startswith("mmoe-multi-s42-")
    assert net_run_dir(c, "wt_d2q", 42).name.startswith("wt_d2q-watch-s42-")

def test_save_predictions_keeps_extra_columns(tmp_path):
    save_predictions(tmp_path, "valid", pl.DataFrame({"user_id": [1], "tab": [1], "p_is_like": [0.1]}))
    assert load_predictions(tmp_path, "valid").columns == ["user_id", "tab", "p_is_like"]
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest -q tests/test_results_m2.py tests/test_config.py tests/test_report.py`
- [ ] **Step 5: Commit** `feat: M2 配置与运行标识`

---

### Task 2: 多目标网络与损失

**Files:** Create `src/feedrec/rank/multitask.py`、`src/feedrec/rank/losses.py`；Test `tests/test_multitask.py`；Modify `Makefile`

**Interfaces:**
- Produces（`multitask.py`）：
  - `Encoder(dense_dim, vocab_sizes, embedding_dim, tab_index: int | None = None)`：输出 `cat([dense, 全部向量])`；编号 0 的向量恒为 0，初始化 `std=0.01`，与 `DeepFM` 一致。`tab_index` 非空时启用 `tab` 门控，缩放层为 `self.tab_scale = nn.Linear(embedding_dim, F * embedding_dim)`，权重和偏置初始化为 0，作用于全部 F 个向量
  - `MMoE(encoder, n_tasks, n_experts, expert, tower, dropout)`；`n_experts=1` 时不建门
  - `PLE(encoder, n_tasks, n_shared, n_specific, level1, level2, tower, dropout)`：两层。第 1 层各专家都以编码器输出为输入；每个目标的门对"共享专家 + 自己的专家"加权，共享门对全部专家加权。第 2 层的目标专家以该目标的第 1 层融合结果为输入，共享专家以共享融合结果为输入；第 2 层只有目标门。门都是一层线性加 softmax，输入为所在层的融合结果（第 1 层为编码器输出）
  - 两者 `forward(dense, sparse) -> (batch, n_tasks)` 的 logits
  - `build_net(cfg, model: str, pipe: FeaturePipeline, n_tasks: int) -> nn.Module`；`wt_*` 与 `single` 用同一网络
  - `count_params(model) -> dict[str, int]`，键 `total`、`non_embedding`
- Produces（`losses.py`），都接收 `(out, y)`、返回标量，内部先 `out.float()`：
  - `masked_bce`：`y` 为 `(batch, 目标数)`，`nan` 表示无定义；每个目标在自己的有效样本上取平均，再相加
  - `log_mse`：`y` 为播放秒数，对 `log1p(y)` 做均方误差
  - `wlr_loss`：`y` 两列为（`is_click`，播放秒数 `T`），即 `-(click·T·log p + (1-click)·log(1-p))` 的批内平均，用 `logsigmoid` 计算
  - `quantile_mse`：`sigmoid(out)` 对分位数的均方误差

隐藏层顺序沿用 DeepFM：`Linear → BatchNorm1d → ReLU → Dropout`；塔的最后一层是 `Linear(·, 1)`。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.parametrize("model, n_tasks, expected", [
    ("single", 1, 150_145), ("mmoe", 4, 149_476), ("ple", 4, 147_234)])
def test_param_counts_are_aligned(model, n_tasks, expected):
    net = build_net(load_config("pure"), model, _fake_pipe(n_dense=45, n_sparse=12), n_tasks)
    assert count_params(net)["non_embedding"] == expected

@pytest.mark.parametrize("model", ["single", "mmoe", "mmoe_tab", "ple"])
def test_output_shape(cfg, pipe, model): ...            # (batch, 4)，全部有限

def test_tab_gate_is_identity_at_init_then_depends_on_tab():
    enc = Encoder(2, [5, 5, 5], 4, tab_index=1)
    plain = Encoder(2, [5, 5, 5], 4)
    plain.embedding.load_state_dict(enc.embedding.state_dict())
    a, b = torch.tensor([[1, 1, 2]]), torch.tensor([[1, 3, 2]])
    d = torch.zeros(1, 2)
    assert torch.allclose(enc(d, a), plain(d, a))
    nn.init.normal_(enc.tab_scale.weight, std=100.0)
    assert not torch.allclose(enc(d, a)[:, 2:6], enc(d, b)[:, 2:6])   # 非 tab 特征也随 tab 变化

def test_ple_specific_expert_isolated():
    """目标 0 的损失不应给目标 1 的专属专家带来梯度。只看第 2 层：第 1 层的共享门会用到全部专家"""

def test_masked_bce_ignores_undefined():
    out = torch.randn(4, 2, requires_grad=True)
    y = torch.tensor([[1., float("nan")], [0., float("nan")], [1., 1.], [0., float("nan")]])
    want = bce(out[:, 0], y[:, 0]) + bce(out[2:3, 1], y[2:3, 1])
    assert torch.isclose(masked_bce(out, y), want)

def test_masked_bce_all_undefined_is_finite():
    out = torch.randn(4, 2, requires_grad=True)
    y = torch.tensor([[1., float("nan")]] * 4)
    loss = masked_bce(out, y); loss.backward()
    assert loss.isfinite() and out.grad.isfinite().all() and out.grad[:, 1].abs().sum() == 0

def test_wlr_optimum_overestimates_mean():
    """最优几率 = 正样本时长之和 / 负样本数，正样本多时明显高于平均时长"""
    y = torch.tensor([[1., 20.], [1., 10.], [0., 2.], [0., 1.]])
    logit = torch.full((4, 1), math.log(30 / 2), requires_grad=True)
    wlr_loss(logit, y).backward()
    assert abs(logit.grad.sum()) < 1e-5 and 30 / 2 > y[:, 1].mean()
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest -q tests/test_multitask.py`
- [ ] **Step 5: 改 `Makefile`**：torch 测试集中为变量 `TORCH_TESTS := tests/test_trainer.py tests/test_multitask.py tests/test_net_run.py`；`test` 依赖 `test-core`（忽略这些文件）和 `test-torch` 两个目标，两者是独立进程，可用 `make -j2 test` 并行。测试文件在 Task 3 才全部存在，`test-torch` 用 `$(wildcard $(TORCH_TESTS))`
- [ ] **Step 6: Commit** `feat: MMoE、PLE 与 tab 门控`

---

### Task 3: 多目标训练编排

**Files:** Create `src/feedrec/rank/net_run.py`；Modify `src/feedrec/rank/trainer.py`、`src/feedrec/rank/run.py`、`scripts/04_train.py`；Test `tests/test_net_run.py`、`tests/test_trainer.py`（只增不改）

**Interfaces:**
- Consumes: `build_net`、`masked_bce`、`net_run_dir`、`MTL_MODELS`、`WATCH_MODELS`
- Produces（`trainer.py`）：
  - `to_tensors(df, dense, sparse, target: str | list[str])`：列表时 `y` 为 `(n, 目标数)`，空值转 `nan`
  - `predict(model, data, batch_size, activation=torch.sigmoid) -> np.ndarray`
  - `train_model(model, train, valid, cfg, ckpt_dir, seed, loss_fn=None, score_fn=None)`；默认仍是 BCE 与 `_valid_score`，DeepFM 的数值行为不变。`score_fn(model, valid, batch_size) -> float`
- Produces（`run.py`）：`pending(path: Path, stage: str, filename: str) -> list[str]`，由 `run_one` 现有的跳过与重训判断抽出，两处共用
- Produces（`net_run.py`）：
  - `run_net(cfg, pipe, load_split, model: str, seed: int, stage: str) -> None`
  - 联合预测列：`user_id, date, tab, duration_ms`，四个标签列（原名，可空），四个概率列 `p_<目标>`。**包含全部样本**，不因某目标为空而删行
  - 权重文件 `net.pt` = `{"nets": {名称: state_dict}, "params": count_params 的合计}`。`single` 的名称是四个目标名，其他模型只有 `multi`。检查点在 `ckpt_<名称>/last.pt`，`net.pt` 写成后删除
  - `result.json` 的指标用扁平键 `<目标>/<指标>`，内容为 `evaluate` 在该目标有定义的样本上的结果；另有 `select`（`select_targets` 的 GAUC 平均）、`params_total`、`params_non_embedding`

早停分数：网络目标与 `select_targets` 的交集上的平均 GAUC；交集为空（单塔点赞）时用它自己的 GAUC。

`04_train.py`：`model` 可写逗号分隔的多个网络模型，在同一进程内依次训练，如 `model=single,mmoe`；M1 模型的用法不变。混写 `lgb` 与网络模型时直接报错。

- [ ] **Step 1: 写失败测试**

```python
def test_joint_predictions_cover_all_rows(run_env):
    run_net(*run_env.args, "mmoe", 42, "valid")
    pred, df = run_env.pred("mmoe", 42, "valid"), run_env.load("valid")
    assert pred.select("user_id", "date", "tab").equals(df.select("user_id", "date", "tab"))
    assert pred["is_skip"].null_count() == df["is_skip"].null_count() > 0
    assert all(pred[f"p_{t}"].is_between(0, 1).all() for t in TARGETS)

def test_metrics_skip_undefined_labels(run_env): ...    # is_skip/n 等于有定义的行数；select 等于三项平均

def test_single_trains_one_net_per_target(run_env): ... # net.pt 的 nets 键为四个目标；params_total 为四个网络之和

def test_test_stage_only_predicts(run_env, monkeypatch):
    run_net(*run_env.args, "mmoe", 42, "valid")
    monkeypatch.setattr(net_run, "train_model", lambda *a, **k: pytest.fail("测试阶段不应训练"))
    run_net(*run_env.args, "mmoe", 42, "test")
    assert is_done(net_run_dir(run_env.cfg, "mmoe", 42), "test_random")

def test_test_before_valid_raises(run_env): ...         # FileNotFoundError，提示先运行 stage=valid

def test_single_resumes_after_interrupt(run_env, tmp_path, monkeypatch):
    """第 3 个目标训练时断开：前两个不重训，最终权重与不中断时一致"""
    # 用包装后的 train_model 在第 3 次调用、跑完 1 轮后抛 KeyboardInterrupt；
    # 重跑后断言：前两个目标没有新增轮次；net.pt 各张量与另一目录中不中断的结果 torch.equal

def test_finished_run_is_skipped(run_env): ...          # 第二次调用不训练、不改 net.pt 的修改时间

def test_outcomes_never_reach_the_network(run_env):
    """翻转当次曝光的全部标签，预测不变"""

def test_default_loss_and_score_unchanged(cfg, pipe, data, tmp_path):   # 加在 test_trainer.py
    a, b = _model(cfg, pipe), _model(cfg, pipe)
    c = _cfg(cfg, epochs=2)
    train_model(a, *data, c, tmp_path / "a", seed=1)
    train_model(b, *data, c, tmp_path / "b", seed=1,
                loss_fn=nn.BCEWithLogitsLoss(), score_fn=trainer._valid_score)
    assert _same(a.state_dict(), b.state_dict())
```

`run_env` 是本文件的 fixture：用 `feats`、`pipe` 和临时 `work_dir`，`load("test_random")` 复用 `test_biased` 的数据；设备固定为 CPU（同 `test_trainer.py`）。

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest -q tests/test_net_run.py tests/test_trainer.py`，另开进程跑 `pytest -q tests/test_run.py tests/test_import_isolation.py`
- [ ] **Step 5: Commit** `feat: 多目标训练与联合预测`

---

### Task 4: 时长模型

**Files:** Create `src/feedrec/rank/watch.py`、`src/feedrec/eval/watch_metrics.py`；Modify `src/feedrec/features/store.py`、`scripts/03_features.py`、`src/feedrec/rank/net_run.py`；Test `tests/test_watch.py`、`tests/test_net_run.py`

**Interfaces:**
- Produces（`store.py`）：
  - `SPLIT_FILTERS`：由 `03_features.py` 的 `OUTPUTS` 移来，脚本改为导入
  - `attach_play_time(cfg, split: str, df) -> pl.DataFrame`：读 `interim/log.parquet`，经 `assign_split` 和同样的过滤后，要求 `user_id, video_id, time_ms` 与 `df` 逐行相等，再追加 `play_time_ms`；不等时抛 `DataContractViolation`。必须在任何其他过滤之前调用
- Produces（`watch.py`）：`D2QTransform(n_buckets)`，方法 `fit(play_ms, duration_ms)`、`to_quantile(play_ms, duration_ms)`、`to_ms(q, duration_ms)`、`save(path)`、`load(path)`（JSON）
- Produces（`watch_metrics.py`）：
  - `user_day_xauc(y, s, user_ids, dates) -> pl.DataFrame`：列与 `user_day_auc` 相同（`user_id, date, auc, n`），可直接用于 `gauc` 与 `bootstrap_*`。只比较 `y` 不同的样本对，预测同分记 0.5；没有可比样本对的组不输出。用 Polars 按（`user_id`, `date`）自连接实现，`n` 为组内全部样本数，输出按两键排序
  - `top1_duration(score, duration_ms, user_ids, dates) -> tuple[float, float]`：（首位视频平均时长，组内平均时长），单位毫秒，只含至少 2 条的组，各组等权，首位并列取平均
- `run_net` 支持 `wt_*`。预测列：`user_id, date, duration_ms, long_view, play_ms, score`，`wt_d2q` 另有 `quantile`。`score`：`wt_log` 为 `expm1(out)` 秒，`wt_wlr` 为 `exp(out)`，两者都先把网络输出转为 float64 再在 numpy 中计算；`score` 不截断，否则会产生同分、改变 XAUC，只在算 `wt_log` 的 MAE 时把负秒数按 0 计；`wt_d2q` 为还原的秒数。指标键 `xauc`、`mae`（秒；`wt_wlr` 为 `nan`）、`long_view_gauc`

`D2QTransform` 的取值规则：桶边界为训练期时长的等频分位点，去重；每桶存播放时长的 1001 个等距分位点 `grid`；`to_quantile = ((左插入位 + 右插入位 - 1) / 2 / 1000)`，截到 `[0, 1]`，即并列取中点；`to_ms` 用 `np.interp` 反查。

训练细节：三个模型只用 `cfg.single_column_tabs` 中的样本，训练、验证、测试相同；播放时长先按训练期 `clip_quantile` 截断再作训练标签；`play_ms` 和 MAE 用未截断的真实值；早停都看验证集 XAUC。

- [ ] **Step 1: 写失败测试**

```python
def test_d2q_removes_duration():
    dur, play = _duration_and_play(n=20_000)      # play = dur * U(0.01, 1.2)
    t = D2QTransform(5).fit(play, dur)
    q = t.to_quantile(play, dur)
    assert abs(np.corrcoef(dur, q)[0, 1]) < 0.05 < 0.4 < np.corrcoef(dur, play)[0, 1]

def test_d2q_round_trip(): ...                    # 单桶时 99% 的样本还原误差 < 200 毫秒
def test_d2q_ties_take_midpoint(): ...            # 一半播放为 0 时，0 的分位在 0.25 ± 0.01
def test_d2q_out_of_range_duration(): ...         # 时长超出训练范围落入首尾桶；分位在 [0, 1]
def test_d2q_save_load(tmp_path): ...             # 读回后 to_quantile、to_ms 逐位相同

def test_xauc_known_value():
    t = user_day_xauc([1., 2, 3, 3, 5, 5], [1., 3, 2, 2, 7, 8], [1, 1, 1, 1, 2, 2], [0] * 6)
    assert t.rows() == [(1, 0, pytest.approx(0.6), 4)]     # 用户 2 没有可比样本对

def test_xauc_equals_auc_on_binary_labels(): ...  # 随机 0/1 标签、含大量同分，与 user_day_auc 完全一致

def test_top1_duration():
    assert top1_duration([.9, .1, .5, .5, 1.], [30, 10, 20, 40, 99], [1, 1, 2, 2, 3], [0] * 5) == (30.0, 25.0)

def test_attach_play_time_rejects_misaligned_log(work): ...   # 打乱 interim 日志的两行后抛 DataContractViolation

# tests/test_net_run.py
@pytest.mark.parametrize("model", WATCH_MODELS)
def test_watch_only_uses_single_column(run_env, model): ...   # 预测行数等于单列 tab 的行数，分数全部有限
def test_large_logits_stay_finite_and_ordered(run_env): ...    # 网络输出为 90、91 时 wt_wlr 的分数有限且顺序不变
def test_log_mae_clips_but_score_does_not(run_env): ...       # 网络输出为 -0.5、-0.2 时分数不同，MAE 按 0 秒计
def test_wlr_has_no_mae(run_env): ...                         # result.json 中 mae 为 null
def test_d2q_transform_fitted_on_train_only(run_env): ...     # 篡改 valid 的播放时长，d2q.json 不变
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest -q tests/test_watch.py tests/test_pipeline.py` 与 `pytest -q tests/test_net_run.py` 可同时运行
- [ ] **Step 5: Commit** `feat: 时长模型与 XAUC`

---

### Task 5: 校准与融合

**Files:** Create `src/feedrec/eval/calibration.py`、`src/feedrec/eval/fusion.py`；Test `tests/test_calibration.py`、`tests/test_fusion.py`

**Interfaces:**
- Produces（`calibration.py`）：
  - `TabCalibrator(method: Literal["platt", "isotonic"], min_count: int)`，`fit(p, y, tab) -> Self`、`predict(p, tab) -> np.ndarray`。正、负样本都不少于 `min_count` 的 `tab` 单独拟合，其余及未见过的 `tab` 用全体样本拟合的校准器；属性 `tabs: list[int]` 为单独拟合的 `tab`
  - Platt：以截断到 `[1e-6, 1-1e-6]` 后的 logit 为唯一特征，用默认参数的 `LogisticRegression`（`C` 自 sklearn 1.10 起已弃用，不要设置）。Isotonic：`IsotonicRegression(out_of_bounds="clip")`
  - `ece(y, p, n_bins) -> float`：**等频**分桶，因为点赞正样本率只有 1.7%，等宽分桶几乎全落在一个桶里。桶边界为 `np.unique(np.quantile(p, 内部分位点))`，用 `searchsorted(side="right")` 分桶并跳过空桶，保证同分样本在同一个桶、结果与行序无关
  - `pcoc(y, p) -> float`：平均预测 / 平均标签；没有正样本时为 `nan`
- Produces（`fusion.py`）：
  - `ROUTES = ("is_click", "long_view", "is_like", "is_skip")`
  - `fuse(probs: dict[str, np.ndarray], weights: tuple[float, ...]) -> np.ndarray`：返回对数分 `Σ w·log p`，秒滑项为 `w·log(1 - p)`；概率先截断到 `[1e-6, 1-1e-6]`
  - `route_gaucs(score, pred: pl.DataFrame) -> dict[str, float]`：对点击、长播、点赞和 `not_skip`（标签取反，去掉空值）分别算 GAUC
  - `composite(gaucs) -> float`：`is_click`、`long_view`、`not_skip` 的平均
  - `search_weights(preds: list[pl.DataFrame], grid) -> tuple[tuple[float, ...], str]`：输入为各种子校准后的验证集预测，返回（种子平均 `composite` 最高的权重，最佳单路名）。去掉全 0 与只差倍数的组合；并列时取网格顺序靠前的

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrates_each_tab(method):
    # tab 1：logit = 2z+1；tab 0：logit = z-1；y ~ Bernoulli(sigmoid(z))；训练和检验各 8000 条
    c = TabCalibrator(method, 200).fit(*train)
    assert ece(y, p, 20) > 0.1 and ece(y, c.predict(p, tab), 20) < 0.03
    assert abs(pcoc(y, c.predict(p, tab)) - 1) < 0.05

def test_rare_and_unseen_tabs_use_global():
    # tab 2 只有 50 个正样本；tab 9 未出现过
    assert c.tabs == [0, 1]
    np.testing.assert_array_equal(c.predict(p, np.full(n, 2)), c.predict(p, np.full(n, 9)))

def test_ece_pcoc_known_values(): ...             # 手算：y=[0,0,1,1]、p=[.1,.3,.6,.8]、2 桶 → ece 0.25、pcoc 0.9

def test_ece_ignores_row_order(): ...             # 60% 的概率为 0.0 时，任意打乱行序，ece 相差 < 1e-12

def test_fuse_penalizes_skip(): ...               # 其他概率相同，秒滑概率更高的样本得分更低
def test_fuse_is_finite_at_zero_and_one(): ...
def test_grid_has_no_equivalent_weights():        # [0, .5, 1, 2] 的四元组合去重后剩 175 组
    assert len(candidate_weights([0, 0.5, 1, 2])) == 175
def test_search_recovers_informative_route(): ... # 只有长播概率有信息时，长播权重 > 0 且最佳单路为 long_view
```

`candidate_weights(grid) -> list[tuple[float, ...]]` 为公开函数。

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest -q tests/test_calibration.py tests/test_fusion.py`
- [ ] **Step 5: Commit** `feat: 分 tab 校准与多目标融合`

---

### Task 6: M2 报告

**Files:** Create `src/feedrec/eval/report_m2.py`、`scripts/06_report_m2.py`；Modify `src/feedrec/eval/report.py`、`src/feedrec/eval/bootstrap.py`；Test `tests/test_report_m2.py`、`tests/test_import_isolation.py`（只增不改）

**Interfaces:**
- Produces（`report.py`）：`check_runs(runs: dict[tuple, Path], split) -> tuple[str, dict[str, str]]`，由 `collect_report` 抽出缺失运行、混合测试提交、混合训练提交三项检查，返回（测试提交，{模型: 训练提交}），键的第一项为模型名；`_num`、`_ci`、`_diff` 改名为 `fmt_num`、`fmt_ci`、`fmt_diff`。M1 报告输出不变
- Produces（`bootstrap.py`）：`bootstrap_composite_diff(a, b, n_boot, seed=42) -> CI`，`a`、`b` 为 {目标: 每个种子一张 `user_day_auc` 表}。对各目标有效用户的**并集**只抽一次用户权重，每次重采样分别算各目标 GAUC 差值再平均；某目标没有有效组的用户对该目标贡献为 0。不能把各目标的表按（`user_id`, `date`）内连接，否则会丢掉只对部分目标有效的组
- Produces（`report_m2.py`）：`collect_m2(cfg) -> dict`、`render_m2(report: dict) -> str`、`select_model(cfg) -> str`（验证集 `select` 指标种子平均最高的多目标模型）
- `06_report_m2.py` 写 `reports/m2_ablation.md` 与 `.json`

报告内容，每张表都含 `test_biased` 与 `test_random` 两部分：

| 表 | 行 | 列 | 配对基线 |
|---|---|---|---|
| 1 多目标 | 每个目标下 `single`、`mmoe`、`ple` | GAUC（CI）、组等权 GAUC、AUC、LogLoss、有效用户占比、差值（CI） | `single` |
| 2 `tab` 门控 | 每个目标下 `mmoe`、`mmoe_tab` | GAUC（CI）、差值（CI） | `mmoe` |
| 3 时长 | `wt_log`、`wt_wlr`、`d2q`、`d2q_quantile` | XAUC（CI）、差值（CI）、MAE、长播 GAUC（CI）、差值（CI）、首位视频时长 | `wt_log` |
| 3b 时长分层 | 同上 | 4 个时长段各自的长播 GAUC 与有效用户占比 | — |
| 4 校准 | 选中模型的每个目标 × 不校准、Platt、Isotonic | ECE、PCOC、LogLoss、GAUC | — |
| 5 融合 | 四条单路、融合 | 四个目标的 GAUC、三项平均；融合行加与最佳单路的差值（CI）：三项平均一个，四个目标各一个 | 验证集最佳单路 |

- 表 1 前列出各模型的非嵌入参数、总参数。表 3 注明"首位视频时长"的组内平均值。
- 时长段用训练期单列样本时长的四分位点，表头写实际秒数。`d2q_quantile` 的 XAUC 照算，MAE 为 `—`。
- 校准器按种子分别在 `valid` 上拟合。表 4 的数值为种子平均，括号内写最小值与最大值。
- 表末写明：选中的模型及其验证分、融合权重、最佳单路、单独校准的 `tab`、种子、bootstrap 次数、特征标识、测试提交、各模型训练提交。
- 固定说明三条：校准只在普通流量验证集上拟合，正样本率不同的随机流量上不保证有效；单塔点赞网络按自己的 GAUC 早停；点赞可计算 GAUC 的用户很少，只作参考。
- 报告只列数字，不自动下结论。

- [ ] **Step 1: 写失败测试**（用随机生成的联合预测文件，不训练；`n_boot=50`）

```python
def test_report_has_all_tables(m2_runs): ...              # 五个小节标题、两种流量、七个模型名都出现
def test_missing_run_is_listed(m2_runs): ...              # 删一个 result.json → FileNotFoundError，含目录名
def test_mixed_commits_rejected(m2_runs): ...
def test_selection_and_fitting_use_valid_only(m2_runs):
    """把测试集标签全部翻转，选中的模型、融合权重、单独校准的 tab 都不变"""
def test_insignificant_difference_is_flagged(m2_runs): ... # 两个模型预测相同 → "无显著差异"
def test_skip_metrics_drop_undefined(m2_runs): ...
def test_composite_diff_matches_table(m2_runs): ...         # 三个目标的有效用户不同；ci.mean 与表中两行三项平均之差相等（1e-12）
def test_nan_is_dash(m2_runs): ...                        # 点赞全为 0 → 显示 —，不出现 nan
def test_report_does_not_import_torch():                  # 加在 test_import_isolation.py
    assert "torch" not in _modules_after("import feedrec.eval.report_m2, feedrec.features.store")
```

- [ ] **Step 2: 确认失败 → Step 3: 实现 → Step 4: 确认通过**：`pytest -q tests/test_report_m2.py tests/test_report.py tests/test_import_isolation.py`
- [ ] **Step 5: 核对 M1 报告未变**：`tests/test_report.py` 一行未改且全过
- [ ] **Step 6: Commit** `feat: M2 消融报告`

---

### Task 7: 全链路冒烟、notebook 与文档

**Files:** Modify `scripts/run_smoke.py`、`tests/test_smoke.py`、`CLAUDE.md`、`README.md`；Create `notebooks/colab_m2.ipynb`

- [ ] **Step 1: 扩展冒烟**：在 M1 步骤之后加 `04_train.py model=single,mmoe,mmoe_tab,ple,wt_log,wt_wlr,wt_d2q`，`stage=valid` 与 `stage=test` 各一个进程，再跑 `06_report_m2.py`
- [ ] **Step 2: 扩展 `test_smoke.py`**：断言 `m2_ablation.md` 存在且不含 `nan`；M1 的断言不动
- [ ] **Step 3: 写 `colab_m2.ipynb`**，不含训练逻辑，沿用 `colab_runner.ipynb` 的参数、`run` 函数、代码安装和结束步骤：
  1. 参数与代码（GPU 运行时，填 40 位提交号）
  2. 检查：当前配置的 `manifest.json` 与 `interim/log.parquet` 都存在，否则停止并提示先运行 `colab_runner.ipynb` 第 3、5 步。**不在这里重建特征**
  3. 先只训练 `mmoe` 的一个种子（`seeds=[42]`），记录用时和计算单元，再决定是否继续
  4. 训练其余网络，`stage=valid`。共 30 个网络：`single` 12 个、另外三个多目标模型 9 个、时长模型 9 个，其中 1 个已在上一步完成
  5. 测试与报告，由 `CONFIRM_TEST` 保护，只运行一次
- [ ] **Step 4: 更新 `CLAUDE.md`**：数据流加 `06_report_m2`；说明一次 M2 运行 =（模型，种子）、联合预测文件、逗号分隔的 `model`、`make -j2 test`；"不可破坏的约定"加两条——时长实验只用单列 `tab`，校准与融合只在 `valid` 上拟合
- [ ] **Step 5: README** 进度表 M2 改为"代码完成，待训练"，不写结果
- [ ] **Step 6: 完整验证**：`make lint`、`make -j2 test`、`make smoke`，预期全过；人工读一遍 `work/smoke/reports/m2_ablation.md`，确认每个单元格都有数或 `—`
- [ ] **Step 7: Commit** `feat: M2 全链路冒烟与 Colab 运行器`，之后用 `/code-review` 审查整个分支

---

### Task 8: 训练、测试与结论（需要用户在 Colab 操作）

- [ ] **Step 1: 用户**运行 `colab_m2.ipynb` 第 1–4 步，把日志交回
- [ ] **Step 2: Claude 检查验证结果**，以下任一项出现就先查原因，不进入测试：
  - 损失为 `nan`，或最优轮次是最后一轮（说明没有收敛）
  - 任一多目标模型的长播验证 GAUC 低于 0.55
  - 三个种子的验证 `select` 极差大于 0.01
  - `wt_*` 的验证 XAUC 不高于 0.5

  这些检查只用来发现错误。没有错误时，不因结果不理想而改超参数。
- [ ] **Step 3: 用户**把 `CONFIRM_TEST` 改为 `True`，运行第 5 步，交回 `reports/m2_ablation.*`
- [ ] **Step 4: 写结论**到 README，每条都引用报告中的差值与区间，逐一回答：
  - 多目标比单塔好在哪些目标、差在哪些目标？有的目标显著升、有的显著降，才能称为"跷跷板"
  - `tab` 门控是否优于把 `tab` 当普通特征？
  - 对数回归的首位视频时长是否高于组内平均？D2Q 分位数是否拉近，长播 GAUC 有没有代价？
  - 校准在普通流量上是否有效，换到随机流量后还成立吗？
  - 融合是否胜过最佳单路？

  区间跨零写"无显著差异"；无效的方法同样写入，并说明可能原因。
- [ ] **Step 5: 更新 README 进度表与 `CLAUDE.md`，Commit** `docs: 写入 M2 测试集结果与结论`

## 完成标准

- 契约测试与全部单元测试通过；M1 已有的断言一条未改，只追加新测试。
- `reports/m2_ablation.md` 含多目标、时长、校准三张消融表，以及 `tab` 门控与融合对比，全部来自同一测试提交。
- README 的每条结论都能在报告中找到对应的差值和区间。
