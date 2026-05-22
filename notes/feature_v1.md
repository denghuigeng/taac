# Feature V1 阶段记录

本文总结 `feature_update_r1/r2/r3` 的第一阶段特征工程改动，作为后续更深入特征工程的上下文。

## 总体思路

第一阶段主要做三类低成本增强：

1. 把超高基数但重要的 `domain_c_seq_47` 转成小词表/聚合特征，避免 86M raw embedding。
2. 强化时间建模，包括 recency、gap、timestamp 周期信息。
3. 显式建模 raw data 中强调的 `user_int` + `user_dense` element-wise 对齐特征。

所有结构性开关都要求 train/infer 使用一致代码；改变输入维度、side-info 数或 token 数后必须重新训练。

## R1: fid47 与 recency/gap

### `domain_c_seq_47`

`domain_c_seq_47` 默认不再作为 raw side-info 直接入模，避免 86M vocab embedding。仍从原始 parquet 列读取该列，用于派生：

- `seq_c` token 级 hotness bucket：基于 `seq_c_fid47_hotness_counts.npy`，小词表表示 train hotness。
- fused hotness / infer lift bucket：融合 train 与 infer 目标窗口 hotness，表达线上窗口相对历史 prior 的 shift。
- top-100k remap：按 train hotness 选 top 100k fid47 id，做精确头部 ID 记忆，0 表示 padding/OOV。
- 6 维 user dense 聚合：最近 128 个 fid47 交互的 hot ratio、mean/max log hotness，以及最近 2h 内 count、mean/max log hotness。

### 时间间隔

- 原有 `{domain}_time_bucket` 保留，表示 row timestamp 到 token timestamp 的 recency bucket。
- 模型侧改为 per-domain recency embedding：不同 sequence domain 用不同 time bucket embedding。
- 新增 `{domain}_gap_bucket`：相邻 token timestamp 的 gap bucket，所有 domain 共用一张 gap embedding。

## R2: Timestamp Fourier 周期特征

R2 增加 UTC timestamp Fourier 特征，避免 train/infer 机器时区不一致。

### Row-level timestamp

- 对样本 row-level `timestamp` 提取 UTC hour-of-day Fourier。
- 默认 `K=3`，hour 新增 6 维，追加到 `user_dense_feats`。
- 新增 row-level day-of-week Fourier 消融接口：`--use_user_timestamp_dow_fourier`，默认关闭；开启后再追加 6 维 UTC day-of-week Fourier。

### Sequence timestamp

- 对每个 sequence domain 的 timestamp fid 生成 `{domain}_time_dense`。
- 每个 token 12 维：hour Fourier 6 维 + day-of-week Fourier 6 维。
- padding position 全 0。
- 模型侧每个 domain 用 `Linear(12, D) + LayerNorm(D)` 投影后逐 token 加到 sequence token embedding。
- 模型会用非零 mask 重新清零 padding 的投影结果，避免 Linear bias / LayerNorm 给 padding 产生非零时间特征。

## R3: user_int + user_dense 对齐 match token

R3 建模 raw data 中明确 element-wise 对齐的 8 组特征：

```text
user_int_feats_{62-66, 89-91}
user_dense_feats_{62-66, 89-91}
```

开启 match token 后，这些 fid 会从原始“一锅端”的 `user_int_feats` / `user_dense_feats` 扁平输入中剔除，只保留 match token 分支，避免重复建模和噪声。

### Positive-stat match token

针对 `fid={62,63,64,65,66}`：

- dense value 是大正数长尾，按强度/次数/时长类统计处理。
- dataset 输出：
  - `user_match_pos_ids`: `[B, 5, 150]`
  - `user_match_pos_values`: `[B, 5, 150]`，为 `log1p(value)`
  - `user_match_pos_summaries`: `[B, 5, 3]`，为 `log1p(raw_len)`、`log1p(sum(value))`、`max(log1p(value))`
- 模型侧每个 fid 一张小 embedding 表，做 normalized value-aware pooling，再投影为 `user_match_pos_token`。

### Signed-score match token

针对 `fid={89,90,91}`：

- dense value 有正有负，保留 signed raw value。
- dataset 输出：
  - `user_match_signed_ids`: `[B, 3, 10]`
  - `user_match_signed_values`: `[B, 3, 10]`
  - `user_match_signed_summaries`: `[B, 3, 4]`，为 `log1p(raw_len)`、`sum(pos_value)`、`sum(abs(neg_value))`、`sum(abs(value))`
- 模型侧做 pos / neg / abs 三通道 weighted pooling，再投影为 `user_match_signed_token`。

### Token 数配置

R3 默认新增两个 NS token。为了保持 `rank_mixer_mode='full'` 下 `d_model=64` 可整除：

```text
user_ns_tokens = 3
item_ns_tokens = 2
match tokens = 2
user_dense token = 1
num_ns = 8
T = num_queries * 4 + num_ns = 2 * 4 + 8 = 16
```

即通过减少 rankmixer user NS token 数保持总 token 数不变，而不是增大 `d_model`。

## 当前主要 batch / 模型输入增量

- `user_dense_feats`: 原始未被 match 接管的 dense + fid47 dense 聚合 + row timestamp hour Fourier，可选 row timestamp day-of-week Fourier。
- `seq_c`: raw fid47 移除，追加 fid47 hotness / fused / lift / top-k remap 等 synthetic side-info。
- `{domain}_time_bucket`: per-token recency bucket。
- `{domain}_gap_bucket`: per-token adjacent gap bucket。
- `{domain}_time_dense`: per-token timestamp Fourier dense。
- `user_match_pos_*`: 62-66 的正值 value-aware match 输入。
- `user_match_signed_*`: 89-91 的 signed value-aware match 输入。

## 注意事项

- 所有改变 shape 或参数结构的开关必须 train/infer 同步，并重新训练。
- `rank_mixer_mode='full'` 必须始终检查 `D % T == 0`，可用 `helpers/check_params.py` 验证。
- `domain_c_seq_47` raw embedding 不建议常规开启；当前策略是小词表 + 聚合替代。
- 时间相关特征必须使用 UTC raw timestamp。
- match token 开启时，相关 fid 不再进入普通 user_int/user_dense 一锅端路径。
