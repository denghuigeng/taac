# Feature R2 更新说明

本轮修改在 R1 的 `fid47` 与 recency/gap 特征基础上，增加基于 timestamp 的 Fourier 周期时间特征。消融仍沿用代码常量控制，没有在 `train.py` 中新增冗余 CLI 参数。

## 修改内容概览

### user-item timestamp hour Fourier

- 对每条样本的 row-level `timestamp` 提取 hour-of-day Fourier 特征。
- 默认阶数 `K=3`，新增维度为 `2K=6`：
  - `sin(2πk * hour / 24)`，`k=1..K`。
  - `cos(2πk * hour / 24)`，`k=1..K`。
- 使用 UTC raw timestamp 计算 hour，避免 train/infer 机器时区不一致。
- hour 编码使用 `1..24`，其中 `0` 语义保留给 padding；row-level timestamp 没有 padding，因此正常样本不会取 0。
- 该特征追加到 `user_dense_feats`，不新增非序列 token，不改变 RankMixer 的 token 数约束。
- 默认不提取 day-of-week；如需消融，可在 `train.py` 中开启 `--use_user_timestamp_dow_fourier`，默认关闭。

### seq timestamp Fourier dense

- 对每个 sequence domain 的 timestamp fid 生成 per-position dense 特征 `{domain}_time_dense`。
- 默认阶数 `K=3`，每个 token 新增 `4K=12` 维：
  - hour-of-day Fourier: `2K` 维。
  - day-of-week Monday=1 Fourier: `2K` 维。
- padding token 的 `{domain}_time_dense` 全 0。
- hour 编码使用 `1..24`，day-of-week 使用 Monday=1 到 Sunday=7，`0` 保留给 padding。
- 仍使用 UTC raw timestamp 计算 hour/day。

### 模型侧融合

- `ModelInput` 新增字段：
  - `seq_time_dense: dict[str, torch.Tensor]`，shape `{domain: [B, L_domain, 12]}`。
- `dataset.py` 在 batch 中输出每个 domain 的 `{domain}_time_dense`。
- `trainer.py` 和 `infer.py` 将 `{domain}_time_dense` 搬运到 `ModelInput`。
- `model.py` 为每个 sequence domain 新增一个轻量投影：
  - `nn.Linear(12, D) + LayerNorm(D)`。
- 投影结果逐 token 加到 sequence token embedding 中，与 R1 的 side-info projection、domain recency embedding、gap embedding 并行相加。
- 模型侧会用 `{domain}_time_dense` 的非零 mask 把 padding position 的投影重新置 0，避免 Linear bias 或 LayerNorm 让 padding 产生非零时间特征。

## DataLoader batch 变化

R2 后 batch 中关键 shape：

- `user_dense_feats`: `torch.Tensor`, shape `[B, U_dense + 6(fid47 dense) + 6(timestamp hour Fourier)]`
  - 在 demo smoke test 中为 `[B, 930]`。
  - R1 demo shape 为 `[B, 924]`。

- `{domain}_time_dense`: `torch.Tensor`, shape `[B, L_domain, 12]`
  - 每个 domain 都会输出。
  - padding position 全 0。

其他 R1 字段保持不变：

- `{domain}_time_bucket`: row timestamp 到 token timestamp 的 recency bucket。
- `{domain}_gap_bucket`: 相邻 token timestamp gap bucket。
- `seq_c` 中的 fid47 hotness bucket 与 top-100k remap。

## 手动消融常量

### `dataset.py`

新增：

- `USE_USER_TIMESTAMP_HOUR_FOURIER`
- `USE_SEQ_TIMESTAMP_FOURIER`
- `TIME_FOURIER_K`
- `USER_TIMESTAMP_FOURIER_DIM`
- `SEQ_TIMESTAMP_FOURIER_DIM`
- `USER_TIMESTAMP_HOUR_FOURIER_SYN_FID`

沿用 R1：

- `USE_SEQ_C_FID47_RAW_SIDEINFO`
- `USE_SEQ_C_FID47_TRAIN_HOTNESS_BUCKET`
- `USE_SEQ_C_FID47_FUSED_HOTNESS_BUCKET`
- `USE_SEQ_C_FID47_INFER_LIFT_BUCKET`
- `USE_SEQ_C_FID47_TOPK_REMAP`
- `USE_SEQ_C_FID47_USER_DENSE`
- `USE_SEQ_GAP_BUCKETS`

### `model.py`

新增：

- `USE_SEQ_TIMESTAMP_DENSE`
- `TIME_FOURIER_K`
- `SEQ_TIMESTAMP_FOURIER_DIM`

沿用 R1：

- `USE_PER_DOMAIN_RECENCY_EMB`
- `USE_SEQ_GAP_BUCKET_EMB`

注意：训练和推理必须使用一致的代码常量。尤其是 `USE_USER_TIMESTAMP_HOUR_FOURIER` 会改变 `user_dense_dim`，`USE_SEQ_TIMESTAMP_DENSE` 会改变模型参数结构。

## 关键文件

- `dataset.py`: 生成 user timestamp hour Fourier dense、seq timestamp hour/dow Fourier dense，并输出 `{domain}_time_dense`。
- `model.py`: `ModelInput.seq_time_dense` 与逐 domain lightweight linear fusion。
- `trainer.py`: 训练阶段 batch -> `ModelInput` 时传入 seq time dense。
- `infer.py`: 推理阶段 batch -> `ModelInput` 时传入 seq time dense。

## 消融设置与 train/infer 同步

R2 的新增开关也只通过代码常量控制，不在 `train.py` 中新增 CLI。由于 R2 同时改变 `user_dense_dim`、batch 字段和模型参数结构，每个消融组合都要重新训练，并在 infer 阶段使用完全相同的 `dataset.py` / `model.py` 常量。

### 当前 R2 全量开启配置

`dataset.py`：

```python
USE_USER_TIMESTAMP_HOUR_FOURIER = True
USE_SEQ_TIMESTAMP_FOURIER = True
TIME_FOURIER_K = 3
USER_TIMESTAMP_FOURIER_DIM = 2 * TIME_FOURIER_K
SEQ_TIMESTAMP_FOURIER_DIM = 4 * TIME_FOURIER_K
```

`model.py`：

```python
USE_SEQ_TIMESTAMP_DENSE = True
TIME_FOURIER_K = 3
SEQ_TIMESTAMP_FOURIER_DIM = 4 * TIME_FOURIER_K
```

### 推荐消融组合

- 关闭 user-item timestamp hour Fourier：`dataset.py` 中 `USE_USER_TIMESTAMP_HOUR_FOURIER = False`。
  - `user_dense_dim` 会减少 `2K`，当前默认减少 6；必须重新训练，infer 同步代码。
- 关闭 seq timestamp Fourier：同时设置 `dataset.py` 中 `USE_SEQ_TIMESTAMP_FOURIER = False`，以及 `model.py` 中 `USE_SEQ_TIMESTAMP_DENSE = False`。
  - batch 不再输出 `{domain}_time_dense`，模型也不创建 `seq_time_dense_proj`；必须重新训练，infer 同步代码。
- 只保留 user timestamp Fourier：`USE_USER_TIMESTAMP_HOUR_FOURIER = True`，`USE_SEQ_TIMESTAMP_FOURIER = False`，`USE_SEQ_TIMESTAMP_DENSE = False`。
  - 用于判断 row-level 请求时间 hour 周期特征收益。
- 只保留 seq timestamp Fourier：`USE_USER_TIMESTAMP_HOUR_FOURIER = False`，`USE_SEQ_TIMESTAMP_FOURIER = True`，`USE_SEQ_TIMESTAMP_DENSE = True`。
  - 用于判断历史行为发生时间周期特征收益。
- 调整 Fourier 阶数：同步修改 `dataset.py` 和 `model.py` 中的 `TIME_FOURIER_K`。
  - `USER_TIMESTAMP_FOURIER_DIM` 与 `SEQ_TIMESTAMP_FOURIER_DIM` 会随之变化；必须重新训练，infer 同步代码。

### 关键同步规则

- `USE_SEQ_TIMESTAMP_FOURIER` 和 `USE_SEQ_TIMESTAMP_DENSE` 应成对开关。
  - `dataset=True, model=False`：batch 会多输出字段但模型不用，能跑但不是目标消融。
  - `dataset=False, model=True`：trainer/infer fallback 会喂全 0 dense，模型结构仍有 `seq_time_dense_proj`，这等价于训练一个永远输入 0 的额外模块，不建议作为正式消融。
- `TIME_FOURIER_K` 必须在 `dataset.py` 和 `model.py` 中一致。
  - 不一致会导致 `{domain}_time_dense` 的最后一维与 `nn.Linear(SEQ_TIMESTAMP_FOURIER_DIM, D)` 不匹配。
- `USE_USER_TIMESTAMP_HOUR_FOURIER` 必须 train/infer 一致。
  - 该开关改变 `user_dense_schema.total_dim`，进而改变 `user_dense_proj` 的输入维度；不一致会 strict load 失败。
- R2 特征和 R1 特征可以组合消融，但所有会改变 shape 的开关必须一起固定后重新训练。
  - 会改变 shape 的典型开关：`USE_USER_TIMESTAMP_HOUR_FOURIER`、`USE_SEQ_TIMESTAMP_FOURIER`/`USE_SEQ_TIMESTAMP_DENSE`、`TIME_FOURIER_K`、`USE_SEQ_C_FID47_TRAIN_HOTNESS_BUCKET`、`USE_SEQ_C_FID47_FUSED_HOTNESS_BUCKET`、`USE_SEQ_C_FID47_INFER_LIFT_BUCKET`、`USE_SEQ_C_FID47_TOPK_REMAP`、`USE_SEQ_C_FID47_USER_DENSE`、`USE_PER_DOMAIN_RECENCY_EMB`、`USE_SEQ_GAP_BUCKET_EMB`。

### 建议实验顺序

1. R1 全量 + R2 全量：当前默认配置。
2. R1 全量 + 关闭 user timestamp Fourier：验证请求 hour 周期特征。
3. R1 全量 + 关闭 seq timestamp Fourier：验证历史行为 hour/dow 周期特征。
4. R1 全量 + 只保留 seq timestamp Fourier：如果请求 hour 过拟合，保留更稳的历史行为周期信息。
5. 若 R2 有收益，再尝试 `TIME_FOURIER_K = 1/2/4`，但每个 K 都必须 train/infer 同步。
