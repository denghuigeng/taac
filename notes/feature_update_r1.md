# Feature R1 更新说明

## 修改内容概览

本轮修改围绕 `domain_c_seq_47` 和时间特征展开，目标是在不引入巨大 embedding 的前提下保留该列的有效信息，并增强序列时间建模。

### `domain_c_seq_47` 相关

- 默认从 `seq_c` 的普通 side-info 中移除 raw fid=47，避免创建 86M vocab 的巨大 embedding。
- 仍从 Parquet 的 `domain_c_seq_47` 物理列读取原始值，作为派生特征的数据源。
- 新增 `seq_c` token 级 hotness bucket 特征：
  - `train_hotness_bucket` 使用 `USER_CACHE_PATH/seq_c_fid47_hotness_counts.npy` 中的 train hotness。
  - `fused_hotness_bucket` 默认开启，融合 `seq_c_fid47_hotness_counts.npy` 与 `infer_seq_c_fid47_hotness_counts.npy`。
  - `infer_lift_bucket` 默认开启，表达 infer 目标窗口相对 train prior 的 log-ratio shift。
  - bucket 值为 0 表示 padding 或无效 id；正值进入固定小词表。
- 新增 `seq_c` token 级 top-100k remap 特征：
  - 从 train hotness counts 中选 top 100k item id。
  - remap 值为 `1..100000`；0 表示 padding 或不在 top-100k。
  - 替代 raw fid47 的精确 ID 记忆。
- 新增 6 维 user dense 聚合特征：
  - 最近 `K=128` 个 fid47 交互中的 hot token 占比。
  - 最近 `K=128` 个 fid47 交互中的 `mean(log1p(train_hotness))`。
  - 最近 `K=128` 个 fid47 交互中的 `max(log1p(train_hotness))`。
  - 最近 2h 内 fid47 有效 token 数。
  - 最近 2h 内 `mean(log1p(train_hotness))`。
  - 最近 2h 内 `max(log1p(train_hotness))`。

### 时间特征相关

- 原有 row-to-token recency bucket 仍由 dataset 生成 `{domain}_time_bucket`。
- 模型侧从共享 recency embedding 改为逐 sequence domain recency embedding：每个 domain 单独一张 time bucket embedding 表。
- 新增 per-token gap bucket：
  - dataset 为每个 sequence domain 输出 `{domain}_gap_bucket`。
  - gap 定义为相邻有效 token timestamp 的绝对差，首个 token gap 为 0，padding 为 0。
  - gap bucket 使用与 recency bucket 相同的 `BUCKET_BOUNDARIES` 和 bucket 数。
  - 模型侧使用一张共享 gap embedding 表，所有 domain 共用。

### 手动消融开关

当前不通过 train CLI 控制，而是在代码中手动改常量：

- `dataset.py`
  - `USE_SEQ_C_FID47_RAW_SIDEINFO`
  - `USE_SEQ_C_FID47_TRAIN_HOTNESS_BUCKET`
  - `USE_SEQ_C_FID47_FUSED_HOTNESS_BUCKET`
  - `USE_SEQ_C_FID47_INFER_LIFT_BUCKET`
  - `USE_SEQ_C_FID47_TOPK_REMAP`
  - `USE_SEQ_C_FID47_USER_DENSE`
  - `USE_SEQ_GAP_BUCKETS`
  - `SEQ_C_FID47_TOPK`
  - `SEQ_C_FID47_HOTNESS_BUCKETS`
  - `SEQ_C_FID47_HOT_COUNT_THRESHOLD`
  - `SEQ_C_FID47_DENSE_RECENT_K`
  - `SEQ_C_FID47_DENSE_RECENT_SECONDS`
- `model.py`
  - `USE_PER_DOMAIN_RECENCY_EMB`
  - `USE_SEQ_GAP_BUCKET_EMB`

注意：训练和推理必须使用相同代码常量，否则 checkpoint strict load 或输入 shape 会不一致。

## DataLoader batch 内容概要

`PCVRParquetDataset` 每次产出的 batch 是一个 dict。训练和推理大体一致，推理时 label 为全 0。

### 非序列特征

- `user_int_feats`: `torch.Tensor`, shape `[B, U_int]`
  - 用户侧离散/多值离散特征展平后的 id tensor。
  - id <= 0 会被置为 0，0 为 padding。

- `item_int_feats`: `torch.Tensor`, shape `[B, I_int]`
  - item 侧离散/多值离散特征展平后的 id tensor。

- `user_dense_feats`: `torch.Tensor`, shape `[B, U_dense + 6]`
  - 原始 user dense 特征展平后，再追加 6 维 `seq_c fid47` hotness 聚合特征。
  - 当前 smoke test 中 demo schema 下为 `[B, 924]`，其中原始 dense 为 918 维，新增 6 维。

- `item_dense_feats`: `torch.Tensor`, shape `[B, 0]`
  - 当前 baseline 没有 item dense，保留空 tensor 以兼容模型接口。

### 标签与元信息

- `label`: `torch.Tensor`, shape `[B]`
  - 训练阶段为 `(label_type == 2)` 的二分类标签。
  - 推理阶段全 0，仅用于占位。

- `user_id`: `list | None`
  - 只有 `include_user_id=True` 时返回 Python list；训练默认不返回。

- `timestamp`: `torch.Tensor`, shape `[B]`
  - 只有 `include_timestamp=True` 时返回。

- `_seq_domains`: `list[str]`
  - 当前 sequence domain 列表，通常为 `['seq_a', 'seq_b', 'seq_c', 'seq_d']`。

### 每个 sequence domain 的内容

对每个 `domain in _seq_domains`，batch 中包含：

- `{domain}`: `torch.Tensor`, shape `[B, S_domain, L_domain]`
  - 该 domain 的 sequence side-info id tensor。
  - `S_domain = len(sideinfo_fids[domain])`，不含 timestamp fid。
  - 对 `seq_c`，raw fid47 默认已移除，但追加了四个 synthetic side-info：train hotness bucket、top-100k remap、fused hotness bucket、infer lift bucket。
  - 因此 `seq_c` 当前 side-info 数量相对原 schema：`-1 raw fid47 +4 synthetic = +3`。
  - smoke test 中 `seq_c` shape 为 `[B, 12, L_c]`。

- `{domain}_len`: `torch.Tensor`, shape `[B]`
  - 每条样本该 domain 的有效序列长度，已按 `L_domain` 截断。
  - 对 `seq_c`，长度也会考虑 raw fid47 物理列的 clipped length，保证 derived feature 的有效长度被计入。

- `{domain}_time_bucket`: `torch.Tensor`, shape `[B, L_domain]`
  - row timestamp 到该 token timestamp 的 recency bucket。
  - 0 表示 padding；正值进入模型的逐 domain recency embedding。

- `{domain}_gap_bucket`: `torch.Tensor`, shape `[B, L_domain]`
  - 相邻 token timestamp gap 的 bucket。
  - 0 表示首 token 或 padding；正值进入模型的共享 gap embedding。

## 模型输入变化

`ModelInput` 新增字段：

- `seq_gap_buckets: dict[str, torch.Tensor]`
  - 结构与 `seq_time_buckets` 对齐。
  - trainer 和 infer 都会从 batch 中收集 `{domain}_gap_bucket`。

模型侧 sequence token embedding 当前由以下部分相加得到：

1. 各 side-info embedding concat 后 projection 到 `(B, L_i, D)`。
2. 逐 domain recency embedding：`time_embeddings[domain]({domain}_time_bucket)`。
3. 共享 gap embedding：`gap_embedding({domain}_gap_bucket)`。

非序列 token 数没有变化；新增 6 维 dense 仍进入原有 user dense token，不改变 RankMixer 的 token 数约束。

## 关键文件

- `dataset.py`: 特征开关、fid47 hotness/top100k、dense 聚合、gap bucket、batch 输出。
- `model.py`: `ModelInput.seq_gap_buckets`、逐 domain recency embedding、共享 gap embedding。
- `trainer.py`: 训练阶段 batch -> `ModelInput` 时传入 gap bucket。
- `infer.py`: 推理阶段 batch -> `ModelInput` 时传入 gap bucket，并恢复 `num_gap_buckets`。
- `train.py`: 训练时将 `num_gap_buckets` 写入 `train_config.json`，保证 infer 严格加载时结构一致。

## 消融设置与 train/infer 同步

R1 的大部分开关仍在 `dataset.py` 和 `model.py` 顶部用常量控制；当前 fid47 的三个 token 级 hotness/lift side-info 额外支持 `train.py` CLI 控制，并通过 checkpoint 中的 `train_config.json` 在 infer 阶段自动恢复。每组消融都要重新训练，不要只在 infer 阶段临时关闭某个特征。

### 当前 R1 全量开启配置

`dataset.py`：

```python
USE_SEQ_C_FID47_RAW_SIDEINFO = False
USE_SEQ_C_FID47_TRAIN_HOTNESS_BUCKET = True
USE_SEQ_C_FID47_FUSED_HOTNESS_BUCKET = True
USE_SEQ_C_FID47_INFER_LIFT_BUCKET = True
USE_SEQ_C_FID47_TOPK_REMAP = True
USE_SEQ_C_FID47_USER_DENSE = True
USE_SEQ_GAP_BUCKETS = True
SEQ_C_FID47_TOPK = 100000
SEQ_C_FID47_HOTNESS_BUCKETS = 32
SEQ_C_FID47_HOT_COUNT_THRESHOLD = 16
SEQ_C_FID47_DENSE_RECENT_K = 128
SEQ_C_FID47_DENSE_RECENT_SECONDS = 2 * 3600
```

`model.py`：

```python
USE_PER_DOMAIN_RECENCY_EMB = True
USE_SEQ_GAP_BUCKET_EMB = True
```

### 推荐消融组合

- 关闭 fid47 train hotness bucket：`--no_seq_c_fid47_train_hotness_bucket`。
  - 会减少 `seq_c` side-info 数和 `_seq_proj['seq_c']` 输入维度，必须重新训练；infer 从 `train_config.json` 同步结构。
- 关闭 fid47 fused hotness bucket：`--no_seq_c_fid47_fused_hotness_bucket`。
  - 会减少 `seq_c` side-info 数，并不再需要加载 `infer_seq_c_fid47_hotness_counts.npy` 给 fused 特征。
- 关闭 fid47 infer lift bucket：`--no_seq_c_fid47_infer_lift_bucket`。
  - 会减少 `seq_c` side-info 数，并移除 infer/train log-ratio shift 特征。
- 关闭 fid47 top-100k remap：`USE_SEQ_C_FID47_TOPK_REMAP = False`。
  - 会减少 `seq_c` side-info 数，并移除 top remap embedding 表，必须重新训练，infer 同步代码。
- 关闭 fid47 user dense 聚合：`USE_SEQ_C_FID47_USER_DENSE = False`。
  - 会让 `user_dense_dim` 减少 6，`user_dense_proj` 输入维度变化，必须重新训练，infer 同步代码。
- 关闭全部 fid47 派生特征：同时关闭 `--no_seq_c_fid47_train_hotness_bucket`、`--no_seq_c_fid47_fused_hotness_bucket`、`--no_seq_c_fid47_infer_lift_bucket`，并设置 `USE_SEQ_C_FID47_TOPK_REMAP = False`、`USE_SEQ_C_FID47_USER_DENSE = False`。
  - 这样不再需要加载 `USER_CACHE_PATH/seq_c_fid47_hotness_counts.npy` 或 `infer_seq_c_fid47_hotness_counts.npy`。
- 只保留 fid47 train hotness：保留 `USE_SEQ_C_FID47_TRAIN_HOTNESS_BUCKET = True`，关闭 fused/lift/topk/dense。
  - 用于判断低成本 train hotness bucket 本身的收益。
- 关闭 gap bucket：`dataset.py` 中 `USE_SEQ_GAP_BUCKETS = False`，并建议同步设置 `model.py` 中 `USE_SEQ_GAP_BUCKET_EMB = False`。
  - `train.py` 会把 `num_gap_buckets` 写成 0；infer 从 `train_config.json` 恢复结构。
- 对比共享/逐 domain recency embedding：将 `model.py` 中 `USE_PER_DOMAIN_RECENCY_EMB` 在 `True/False` 间切换。
  - 这个开关会改变 checkpoint 参数名和结构，必须 train/infer 同步。

### 不建议的消融

- 不建议开启 `USE_SEQ_C_FID47_RAW_SIDEINFO = True` 作为常规实验。
  - 当前 `run.sh` 使用 `--emb_skip_threshold 1000000`，raw fid47 的 86M vocab embedding 会被跳过，加入后只是多一个零向量 slice 和更大的 projection。
  - 如果同时放开 `emb_skip_threshold`，会引入极大的 embedding/optimizer state，占用不可接受。
- 不建议只改 infer 代码来关闭 R1 特征。
  - side-info 数、`user_dense_dim`、embedding 表、`num_gap_buckets` 任一不一致都可能导致 strict load 失败，或者得到与训练分布不一致的输入。

### train/infer 同步检查

- 每次 R1 消融训练后，确认 checkpoint 目录中的 `train_config.json` 记录了对应的 `num_gap_buckets` 与 `use_seq_c_fid47_*_bucket` 开关。
- 推理时必须使用同一份 `dataset.py` / `model.py` 结构；尤其是 `USE_SEQ_C_FID47_*`、`use_seq_c_fid47_*_bucket`、`USE_SEQ_GAP_BUCKETS`、`USE_SEQ_GAP_BUCKET_EMB`、`USE_PER_DOMAIN_RECENCY_EMB`。
- `SEQ_C_FID47_TOPK`、`SEQ_C_FID47_HOTNESS_BUCKETS` 会改变 embedding shape；`SEQ_C_FID47_HOT_COUNT_THRESHOLD`、`SEQ_C_FID47_DENSE_RECENT_K`、`SEQ_C_FID47_DENSE_RECENT_SECONDS` 不改变 shape，但也必须 train/infer 一致以避免特征分布偏移。
