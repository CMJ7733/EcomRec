# CLAUDE.md

本文件为 Claude Code 在本仓库工作时提供指引。

## 项目

`feedrec`：基于 KuaiRand 真实曝光日志的短视频推荐系统。单人项目，重实验可信度和深度，不堆模型。
设计文档：`docs/superpowers/specs/2026-12-24-kuairand-feed-rec-design.md`；计划在 `docs/superpowers/plans/`。

## 环境

- 本地与云端只跑测试和合成数据冒烟（CPU）；完整训练统一在 Google Colab GPU 上，由用户操作 `notebooks/colab_runner.ipynb`（M1）、`notebooks/colab_m2.ipynb`（M2）、`notebooks/colab_m3.ipynb`（M3）与 `notebooks/colab_m4.ipynb`（M4，KuaiRand-1K）。
- 安装：`pip install -e ".[dev]"`。
- LightGBM、torch、faiss 两两不得出现在同一进程（macOS 上 OpenMP 冲突）。`feedrec.rank.lgb` 及其依赖不能导入 torch，`feedrec.recall.ann` 与 `scripts/14_ann.py` 不能带入 torch、LightGBM、sklearn，由 `tests/test_import_isolation.py` 保证。各级 `__init__.py` 保持为空。

## 命令

```bash
make test     # 全部测试，不联网；分五个进程，macOS 上不要直接运行 pytest（会死锁）。make -j5 test 可并行
make lint
make smoke    # 合成数据跑通 01–15 全链路；scripts/run_smoke.py part=m123 或 part=m4 只跑一部分
```

单个测试：`pytest -q tests/test_pipeline.py::test_single_row_equals_batch`。

脚本参数是 `key=value`：`profile` 选配置，`model`、`stage` 由脚本使用，其余覆盖配置，例如
`python scripts/04_train.py profile=pure model=lgb stage=valid lgb.num_leaves=31`。M2 网络可一次写多个：`model=single,mmoe`。

加载 torch 的测试文件要列入 `Makefile` 的 `TORCH_TESTS`；faiss 的测试只放在 `tests/test_ann.py`。`conftest.py` 已有名为 `cfg` 的会话级 fixture，测试文件不要重名。

## 数据流

```
00_download → raw/          官方 CSV（跳过 video_features_statistic*）
01_prepare  → interim/      log / users / videos.parquet
02_audit    → reports/      人工确认后在 configs/pure.yaml 设 single_column_tabs 和 split_locked
03_features → features/<配置指纹>/  先过四项数据契约，再写 train / valid / test_biased / test_random，最后写 manifest.json
04_train    → runs/         stage=valid 训练；stage=test 只预测
05_report   → reports/      只读测试集结果
06_report_m2 → reports/     M2 消融：只读预测文件，不加载模型
07_debias_data → features/<配置指纹>/debias/  随机流量的训练段、验证段特征与密度比权重（LightGBM）
08_debias   → runs/debias_*  stage=valid 训练 none / weight / pre / ft_rand / ft_std；stage=test 只测选中的参数并回放
09_report_m3 → reports/     名次对比、纠偏、回放与自动结论
10_sequence_data → features/<配置指纹>/seq/  M4（1K）：普通流量事件表与各切分的历史指针
11_sequence → runs/seq*     序列模型 seq0 / seq50 / seq200 / seq1000 / seq50_rt；stage=valid 时附打乱检验
12_text_vectors → features/<配置指纹>/text/  视频文案向量，与 pipeline/ 平级，不改变特征指纹
13_recall   → runs/rc_*     全库召回 pop / itemcf / tt / tt_text / tt_hard，全部精确检索
14_ann      → ann/          Faiss HNSW 与精确检索对比，只比近似误差与耗时
15_report_m4 → reports/     长度曲线、分桶召回、索引对比与自动结论
```

M1 的一次运行 =（模型，目标，种子）；M2 的一次运行 =（模型，种子），全部目标写在同一份联合预测文件里，含某目标无定义的行。M3 的一次运行 =（组，参数，种子），每个目标一个网络。播放时长不在特征文件中，由 `attach_play_time` 从 `interim/log.parquet` 逐行对齐取得：写进特征会改变指纹，使 M1 结果失效。

产物都在 `cfg.work_dir` 下（Colab 上为 Drive）。所有写入都是原子的，已完成的运行会跳过。

运行目录名包含特征内容指纹和该模型自己的超参数：特征重建后内容有变，或该模型参数有变，才会重训。改了模型代码但参数没变时不会自动重训，需手动删除对应的 `runs/` 目录。做特征消融时，`03_features.py` 与 `04_train.py` 要用相同的覆盖参数。

## 不可破坏的约定

- **时间**：滚动特征只看样本日期之前的普通流量；随机流量不进入统计。
- **拟合范围**：词表、时长分桶、标准化只用训练期。`users` / `videos` 只是静态查找表。
- **特征入口唯一**：离线和在线都走 `FeaturePipeline.transform`，不要另写一份。
- **GAUC 按（原始 `user_id`，`date`）分组**。跨天比较会让每天变化的用户特征与标签反向相关，严重低估含用户特征的模型（见 `user_day_auc`）。不能用 `user_id_idx`（未知用户都是 0，会并成一个假用户）。
- **测试集只跑一次**：调参只看 `stage=valid`。报告拒绝验证集和混合提交的结果。
- **`is_skip` 可为空**：双列未点击和短于 5 秒的视频没有定义，训练和评估前要过滤空值。
- **时长实验只用单列 `tab`**：双列未点击时播放为 0，反映的是没点开。
- **校准与融合只在 `valid` 上拟合**，选模也只看 `valid`。
- **随机流量不进入 `SPLIT_FILTERS`**：后者参与特征指纹，改动会使 M1、M2 的全部运行失效。随机样本单独存放在 `debias/`。
- **纠偏各组只用 `valid_random` 早停和选参**，选参只看长播 GAUC。
- **写「有效」要求 95% 区间不含 0，且全部种子严格同向**；只满足前者写「不稳定，不下结论」。
- **`is_click` 在单列与双列 `tab` 含义不同**，见 `data/labels.py`。
- **主结果不用用户表**：它没有快照日期，可能含未来信息。`features.use_user_table` 默认 `false`，开启只作对照，报告另存 `reports/with_user_table/`。
- **Pure 与 1K 分开**：1K 用 `profile=1k` 和单独的 `work_dir`、`raw_dir`。`features`、`net` 配置段增删键会改变 Pure 的指纹，M4 的参数只放在 `seq`、`text`、`recall` 段。
- **历史默认截止到前一天**：序列模型与召回的用户历史都不含当天；只有 `_rt` 组含当天，它的结论以打乱检验通过为前提。
- **召回的查询是（用户，天）**：排除查询日之前看过的和查询日还不可用的视频；不可用的真实长播留在分母里。评估全部用精确检索。
- `reports/**/m1_baselines.*`、`reports/m2_ablation.*`、`reports/m3_*` 与 `reports/m4_*` 由脚本生成，不手改；README 不写未实测的数字。

## 代码风格

- 文档字符串、日志、注释用中文；模块开头 `from __future__ import annotations`。
- 数据处理用 Polars；库代码用 `get_logger`，不用 `print`。
- 新增配置项写入 `configs/base.yaml`；拼错的覆盖项会直接报错。
