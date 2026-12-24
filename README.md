# feedrec：基于真实曝光日志的短视频推荐系统

使用快手公开的 [KuaiRand](https://github.com/chongminggao/KuaiRand) 数据集，研究短视频推荐中的四个问题：

1. **多目标与负反馈**：点击、长播、点赞、秒滑如何联合建模？
2. **时长去偏**：直接预测观看时长为什么会偏向长视频？
3. **曝光偏差**：普通流量上排第一的模型，在随机流量上还是第一吗？
4. **长序列**：历史序列从多长开始有收益？

## 进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| M1 | 可信基线：数据契约、特征、评估、热度 / LightGBM / DeepFM | 代码完成，真实数据结果尚未产出 |
| M2 | 多目标、时长去偏、校准 | 未开始 |
| M3 | 随机流量纠偏 | 未开始 |
| M4 | 长序列与全库召回 | 未开始 |
| M5 | 重排、端到端漏斗、在线服务 | 未开始 |

设计见 [设计文档](docs/superpowers/specs/2026-12-24-kuairand-feed-rec-design.md)。

## 结果

尚未产出。真实结果由 `scripts/05_report.py` 写入 `reports/m1_baselines.md`，不手工填写。

## 如何保证结果可信

- **全局时间切分**：预热 → 训练 → 验证 → 测试，互不重叠。
- **滚动特征不含当天**：每个样本只使用它之前 1 天和 3 天的日志。有测试保证翻转未来标签不会改变当前特征。
- **离线与在线同源**：训练和推理调用同一个 `FeaturePipeline.transform`，单行与批量结果逐位相同。
- **禁用会泄露的官方特征**：整月平均的视频统计表、发布时快照的状态和活跃度字段。
- **双测试集**：分别在普通流量（有偏）和随机流量（无偏）上评估。
- **置信区间**：3 个随机种子，按用户 bootstrap，模型对比使用配对差值；报告拒绝验证集结果。

## 运行

```bash
pip install -e ".[dev]"
```

用合成数据在 CPU 上跑通全链路，不需要下载数据：

```bash
make smoke
```

运行测试：

```bash
make test
```

真实数据的完整训练在 Google Colab 上进行，打开 [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) 按顺序执行。

## 目录

```
configs/          配置：base ← pure / smoke ← 命令行覆盖
src/feedrec/
  data/           下载、转换、标签、切分、审计、合成数据
  features/       滚动统计与特征管线
  quality/        数据契约
  rank/           排序模型与训练编排
  eval/           指标、置信区间、结果记录、报告
  rerank/         MMR 打散
scripts/          按编号依次运行的入口
```

## 局限

- KuaiRand-Pure 只含 7,583 个候选视频，随机流量上的结论不外推到全库。
- 离线日志只记录曝光过的视频，不能代表线上效果。

## 数据与许可

代码使用 MIT 许可。KuaiRand 数据集由 Gao 等人发布（CIKM 2022），使用 CC BY-SA 4.0 许可，本仓库不包含数据。

本项目由早期的 Amazon 评论推荐项目重构而来，旧版本见提交 [`189428c`](https://github.com/CMJ7733/EcomRec/tree/189428c)。旧版报告中的精排指标为验证集成绩，请勿引用。
