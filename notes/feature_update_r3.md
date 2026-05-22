# Feature R3 更新说明

本轮修改在 R2 的时间 Fourier、fid47 hotness/top-k/recency、gap 特征基础上，增加 raw data 中强调的对齐 `user_int` + `user_dense` list 特征建模。核心目标是让模型显式看到同一位置的 `(id_j, value_j)`，而不是继续把 int array 和 dense array 分开处理。

## 修改内容概览

### 对齐 match 特征来源

使用 raw data 中明确 element-wise 对齐的 8 组特征：

```text
user_int_feats_{62-66, 89-91}
user_dense_feats_{62-66, 89-91}
```

`dataset.py` 会从原始 parquet 列重新读取这些配对 list，不依赖已经扁平化后的 `user_int_feats` / `user_dense_feats` slice。原因是当前 schema 中 int dim 来自 p99，而 dense dim 来自 max，同一个 fid 的扁平长度不总是一致。

开启对应 match token 后，这些 fid 会从原始“一锅端”的 `user_int_feats` / `user_dense_feats` 扁平输入中剔除，只保留 match token 分支，避免同一信号既被普通 mean pooling / dense projection 消化，又被 value-aware token 重复建模产生噪声。

### positive-stat match token

针对 `fid={62,63,64,65,66}`：

- 这些 dense value 在 demo 抽样中是大正数长尾，按强度/次数/时长类统计处理。
- `dataset.py` 输出：
  - `user_match_pos_ids`: shape `[B, 5, 150]`。
  - `user_match_pos_values`: shape `[B, 5, 150]`，为 `log1p(value)`。
  - `user_match_pos_summaries`: shape `[B, 5, 3]`，分别为 `log1p(raw_len)`、`log1p(sum(value))`、`max(log1p(value))`。
- 模型侧每个 fid 一张小 embedding 表，执行 value-aware pooling：

```text
e_j = Emb_f(id_j)                     # (B, L_f, E)
w_j = log1p(value_j)                  # (B, L_f)
pooled_f = sum_j normalize(w_j) * e_j # (B, E)
```

然后拼接 5 个 fid 的 pooled embedding 与 summary，投影为一个独立 NS token：`user_match_pos_token`。

### signed-score match token

针对 `fid={89,90,91}`：

- 这些 dense value 在 demo 抽样中有正有负，范围约 `[-0.8, 0.9]`，不能当成纯正权重或做 `log1p`。
- `dataset.py` 输出：
  - `user_match_signed_ids`: shape `[B, 3, 10]`。
  - `user_match_signed_values`: shape `[B, 3, 10]`，保留 signed raw value。
  - `user_match_signed_summaries`: shape `[B, 3, 4]`，分别为 `log1p(raw_len)`、`sum(pos_value)`、`sum(abs(neg_value))`、`sum(abs(value))`。
- 模型侧每个 fid 一张小 embedding 表，执行三通道 signed pooling：

```text
pos_pool_f = weighted_pool(Emb(id), relu(value))
neg_pool_f = weighted_pool(Emb(id), relu(-value))
abs_pool_f = weighted_pool(Emb(id), abs(value))
```

然后拼接 3 个 fid 的 pos/neg/abs pooled embedding 与 summary，投影为一个独立 NS token：`user_match_signed_token`。

## DataLoader batch 变化

R3 后 batch 新增字段：

- `user_match_pos_ids`: `torch.Tensor`, shape `[B, 5, 150]`。
- `user_match_pos_values`: `torch.Tensor`, shape `[B, 5, 150]`。
- `user_match_pos_summaries`: `torch.Tensor`, shape `[B, 5, 3]`。
- `user_match_signed_ids`: `torch.Tensor`, shape `[B, 3, 10]`。
- `user_match_signed_values`: `torch.Tensor`, shape `[B, 3, 10]`。
- `user_match_signed_summaries`: `torch.Tensor`, shape `[B, 3, 4]`。

其他 R2 字段保持不变：

- `user_dense_feats`: 仍包含未被 match token 接管的原始 dense、fid47 dense、row timestamp hour Fourier。
- `{domain}_time_dense`: sequence timestamp hour/dow Fourier。
- `{domain}_time_bucket`: row timestamp 到 token timestamp 的 recency bucket。
- `{domain}_gap_bucket`: 相邻 token timestamp gap bucket。
- `seq_c` 中的 fid47 hotness bucket 与 top-100k remap。

## 模型侧融合

`ModelInput` 新增 6 个 match 字段，对应上述 batch 输出。

`model.py` 新增两个独立 NS token：

- `user_match_pos_token`：来自 `fid=62-66` 的 positive-stat value-aware pooling。
- `user_match_signed_token`：来自 `fid=89-91` 的 signed pos/neg/abs pooling。

这两个 token 插入在 `user_dense_tok` 之后、`item_ns` 之前：

```text
[user_ns, user_dense_tok, user_match_pos_token, user_match_signed_token, item_ns]
```

## RankMixer token 数变化

R3 默认开启两个 match token，因此如果保持 `user_ns_tokens=5`、`item_ns_tokens=2`、`num_queries=2`，则：

```text
num_ns = 5 + 1(user_dense) + 2(match) + 2 = 10
T = 2 * 4 + 10 = 18
```

`rank_mixer_mode='full'` 要求 `D % T == 0`，`d_model=64` 不满足。

当前 `run.sh` 的默认处理是更保守地保持 `d_model=64` 不变，同时把 `user_ns_tokens` 从 5 调整为 3：

```text
num_ns = 3 + 1(user_dense) + 2(match) + 2 = 8
T = 2 * 4 + 8 = 16
64 % 16 == 0
```

这样新增 match token 后，RankMixer 的总 token 数仍与 R2 默认配置一致，训练成本和 `T` 约束都更稳。

## 手动消融常量

### `dataset.py`

新增：

```python
USE_USER_MATCH_POS_TOKEN = True
USE_USER_MATCH_SIGNED_TOKEN = True
USER_MATCH_POS_FIDS = (62, 63, 64, 65, 66)
USER_MATCH_SIGNED_FIDS = (89, 90, 91)
USER_MATCH_POS_MAX_LEN = 150
USER_MATCH_SIGNED_MAX_LEN = 10
```

### `model.py`

新增：

```python
USE_USER_MATCH_POS_TOKEN = True
USE_USER_MATCH_SIGNED_TOKEN = True
USER_MATCH_POS_SUMMARY_DIM = 3
USER_MATCH_SIGNED_SUMMARY_DIM = 4
```

训练和推理必须使用一致的代码常量。尤其是两个 `USE_USER_MATCH_*_TOKEN` 会改变模型参数结构和 NS token 数。

## 开启 / 关闭配置方式

### 当前 R3 全量开启配置

`dataset.py`：

```python
USE_USER_MATCH_POS_TOKEN = True
USE_USER_MATCH_SIGNED_TOKEN = True
```

`model.py`：

```python
USE_USER_MATCH_POS_TOKEN = True
USE_USER_MATCH_SIGNED_TOKEN = True
```

`run.sh`：

```bash
--d_model 64
--user_ns_tokens 3
--item_ns_tokens 2
--num_queries 2
--rank_mixer_mode full
```

### 关闭全部 match token

`dataset.py`：

```python
USE_USER_MATCH_POS_TOKEN = False
USE_USER_MATCH_SIGNED_TOKEN = False
```

`model.py`：

```python
USE_USER_MATCH_POS_TOKEN = False
USE_USER_MATCH_SIGNED_TOKEN = False
```

如果关闭后想回到 R2 的 token 配置，`run.sh` 可改回：

```bash
--d_model 64
--user_ns_tokens 5
--item_ns_tokens 2
--num_queries 2
```

此时：

```text
num_ns = 5 + 1 + 2 = 8
T = 16
```

### 只开启 positive-stat match token

`dataset.py`：

```python
USE_USER_MATCH_POS_TOKEN = True
USE_USER_MATCH_SIGNED_TOKEN = False
```

`model.py`：

```python
USE_USER_MATCH_POS_TOKEN = True
USE_USER_MATCH_SIGNED_TOKEN = False
```

推荐 `run.sh` 设为：

```bash
--d_model 64
--user_ns_tokens 4
--item_ns_tokens 2
--num_queries 2
```

此时：

```text
num_ns = 4 + 1 + 1 + 2 = 8
T = 16
```

如果保持 `d_model=64` 即可；核心是每次改 token 结构都要重新检查 `D % T`，更稳的做法是继续保持 `num_ns=8`。

### 只开启 signed-score match token

`dataset.py`：

```python
USE_USER_MATCH_POS_TOKEN = False
USE_USER_MATCH_SIGNED_TOKEN = True
```

`model.py`：

```python
USE_USER_MATCH_POS_TOKEN = False
USE_USER_MATCH_SIGNED_TOKEN = True
```

推荐同样保持 `num_ns=8`：

```bash
--d_model 64
--user_ns_tokens 4
--item_ns_tokens 2
--num_queries 2
```

此时：

```text
num_ns = 4 + 1 + 1 + 2 = 8
T = 16
```

## 关键同步规则

- `dataset.py` 和 `model.py` 中的 `USE_USER_MATCH_POS_TOKEN` 必须一致。
- `dataset.py` 和 `model.py` 中的 `USE_USER_MATCH_SIGNED_TOKEN` 必须一致。
- 每次开启/关闭 match token，都要重新训练；infer 阶段必须使用相同代码。
- 若 `rank_mixer_mode='full'`，修改 match token 数后必须重新检查：

```text
T = num_queries * S + num_ns
D % T == 0
```

- 推荐优先通过调整 `user_ns_tokens` 保持 `num_ns=8`，而不是盲目增大 `d_model`。

## 验证

已完成本地检查：

- `python3 -m py_compile dataset.py model.py trainer.py train.py infer.py` 通过。
- demo parquet smoke test 通过：
  - `user_match_pos_ids`: `[8, 5, 150]`。
  - `user_match_signed_ids`: `[8, 3, 10]`。
  - 开启 match token 后，`user_int_schema` / `user_dense_schema` 中不再包含 `62-66,89-91`。
  - forward logits shape 为 `[8, 1]` 且全 finite。
