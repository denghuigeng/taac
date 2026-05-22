# Match 特征建模分析

本文聚焦 `notes/raw_data.md` 中特地强调的这一组对齐特征：

```text
user_int_feats_{62-66, 89-91}:   list<int64>
user_dense_feats_{62-66, 89-91}: list<float>
```

原始说明明确指出：同一个 fid 下，int list 与 dense list element-wise 对齐，且长度相同。也就是说，第 `j` 个 int id 与第 `j` 个 float value 共同描述同一个 entity/category 的强度、统计量或打分。

## 1. 为什么这组特征值得单独建模

当前 baseline 实际上把这组配对关系拆散了：

- `user_int_feats_*` 进入 NS tokenizer，多值特征只做 id embedding 后 mean pooling。
- `user_dense_feats_*` 被 padding/truncate 后拼入一个大的 `user_dense_feats`，最后整体投影成 1 个 dense token。
- 模型没有在 element 粒度看到 `(id_j, value_j)` 这一对。

这会丢掉非常关键的信息：

```text
用户有某个兴趣 id，并且这个兴趣 id 对应的强度是多少。
```

仅 mean pooling id 会把“强兴趣”和“弱兴趣”混在一起；仅整体 dense token 又不知道每个 value 对应哪个 id。这个问题和推荐系统里典型的 value-aware sparse feature / weighted multi-hot feature 非常像，通常是高性价比改造点。

## 2. 统计观察

### 2.1 schema 维度和 vocab

从 `helpers/get_stats/*/schema_compact_view.txt` 与当前 `schema.json` 看，这 8 个 fid 的情况大致是：

| fid | vocab train/infer | q99 int dim train/infer | dense dim train/infer | max len train/infer |
| ---: | ---: | ---: | ---: | ---: |
| 62 | 11 / 11 | 4 / 4 | 6 / 6 | 6 / 6 |
| 63 | 49 / 48 | 7 / 7 | 15 / 19 | 15 / 19 |
| 64 | 51 / 51 | 12 / 12 | 26 / 23 | 26 / 23 |
| 65 | 425 / 425 | 26 / 27 | 111 / 75 | 111 / 75 |
| 66 | 1403 / 1403 | 39 / 40 | 150 / 133 | 150 / 133 |
| 89 | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| 90 | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| 91 | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |

关键点：

- vocab 都很小，特别是 62-64/89-91；65/66 也只有 425/1403，embedding 成本很低。
- 65/66 的 list 很长，是更像“用户兴趣分布”的多值特征。
- 当前 int schema 用 p99 dim，dense schema 用 max dim，因此部分 fid 的 int dim 与 dense dim 不一致；如果要做 element-wise 融合，最好从原始列重新读这一组配对 list，而不是依赖已扁平化后的两个 schema slice 对齐。

### 2.2 demo 抽样显示 62-66 与 89-91 是两类完全不同的 dense value

在 `demo_data/demo_1000.parquet` 抽样中：

- 62-66 的 dense value 全为正，数值非常大且长尾：
  - median 大约 2.3e4 到 3.1e4。
  - p90 大约 2.6e5 到 4.3e5。
  - max 可到 1.8e7。
- 89-91 的 dense value 有正有负，范围约 `[-0.8, 0.9]`：
  - 单 row 内正负值近似相互抵消，sum 接近 0。
  - max/positive mass/negative mass 比原始 sum 更有信息。
- 抽样中同 fid 的 int/dense list 长度完全一致，符合 raw_data 说明。

这说明不要用同一套变换处理所有 8 个 fid：

- 62-66 更像 count / duration / exposure / strength 一类正值统计，应做 `log1p`、clip、归一化后作为权重。
- 89-91 更像 signed score / embedding-like coefficient / preference direction，应保留符号，不能简单 `log1p` 或只取正权重。

## 3. 建模直觉

### 3.1 62-66：weighted multi-hot，比普通 mean pooling 更合理

对 62-66，最自然的形式是：

```text
id_emb_j = Emb_f(id_j)                         # (B, dim_f, E)
w_j      = transform(value_j)                  # (B, dim_f)
pooled   = sum_j w_j * id_emb_j / sum_j w_j    # (B, E)
```

这里 dense value 很可能表达该 id 的强度、次数、时长或置信度。使用它作为权重，比当前“不管强弱直接 mean pooling”更符合数据语义。

推荐的 `transform(value)`：

1. `log1p(value)`：压缩 1e7 级长尾。
2. per-fid clip：clip 到 train p99/p999 或固定上界。
3. row 内归一化：`w / (sum(w)+eps)` 或 softmax over valid positions。
4. 可保留一个 magnitude summary：例如 `log1p(sum(value))`，避免纯归一化后丢掉“总强度”。

注意：如果只做 normalized weighted pooling，用户 A 的 `[10, 20]` 和用户 B 的 `[10000, 20000]` 会得到相同分布，因此还需要额外保留总量、max、有效长度等聚合特征。

### 3.2 89-91：signed value-aware pooling，不能只做正权重

89-91 的 value 有正有负，且 row 内 sum 常接近 0。这里更像“某个小 vocab id 对应一个带方向的分数”。建议不要用普通 softmax 权重，因为 softmax 会丢符号。

更合理的形式：

```text
e_j      = Emb_f(id_j)                         # (B, dim_f, E)
v_j      = dense_j                             # signed, roughly [-1, 1]
pos_pool = sum_j relu(v_j) * e_j
neg_pool = sum_j relu(-v_j) * e_j
abs_pool = sum_j abs(v_j) * e_j / sum_j abs(v_j)
```

然后拼接或投影：

```text
match_f = MLP([pos_pool, neg_pool, abs_pool, summary(v)])
```

这样模型可以区分“强正偏好 id”和“强负偏好 id”。如果只做 `sum(v_j * e_j)`，正负可能互相抵消，信息损失较大。

### 3.3 这组特征应该单独形成 token，而不是继续塞进大 dense token

这组配对特征有明确语义，不应该继续完全混入一个 900+ 维 `user_dense` token。建议新增一个或多个 match token：

- 一个 `match_token_all`：聚合 8 个 fid 的 value-aware 表征后投影到 `D`。
- 或两个 token：
  - `match_pos_stat_token`: 来自 62-66 的正值统计。
  - `match_signed_score_token`: 来自 89-91 的 signed score。

从工程和 RankMixer token 数约束看，第一版建议只加 1 个 token，收益明确后再拆成 2 个 token。

如果当前 `rank_mixer_mode='full'` 要求 `D % T == 0`，加 token 会改变 `T`。可以优先选择两种低风险路线：

1. 不增加 token，把 match 表征加到现有 user_dense token 或拼入 `user_dense_proj` 前。
2. 增加 token时同步调整 `user_ns_tokens` / `rank_mixer_mode`，保证 `D % T == 0`。

从表达力看，单独 token 更好；从快速消融看，拼入 user_dense 更稳。

## 4. 推荐实验路线

### P0：先做 cheap 聚合 dense 特征

先不改 tokenizer 结构，只从这 8 组配对 list 中生成少量 dense summary，追加到 `user_dense_feats`。

对 62-66 每个 fid：

- `valid_len` bucket 或归一化长度。
- `log1p(sum(value))`。
- `log1p(max(value))`。
- `mean(log1p(value))`。
- top1 id / top1 value 的 id embedding 不在 P0 做，但可以记录为下一步。

对 89-91 每个 fid：

- `sum(pos_value)`。
- `sum(abs(neg_value))`。
- `max(value)`。
- `min(value)`。
- `sum(abs(value))`。

优点：实现简单，不改变 int embedding 和 token 结构；能快速判断这些配对 dense value 是否有预测力。

### P1：value-aware pooling，替换或并联当前 int mean pooling

针对每个 fid 单独建小 embedding，然后用对应 dense value 做 pooling：

- 62-66：`log1p(value)` normalized weighted pooling。
- 89-91：positive/negative/absolute signed pooling。

输出方式建议：

```text
match_vec_f = ValueAwarePool_f(ids_f, values_f)     # (B, E 或 D_small)
match_token = Linear(concat(match_vec_f for f in fids)) -> (B, D)
```

第一版可将 `match_token` 加到现有 user_dense token：

```text
user_dense_tok = user_dense_proj(user_dense_feats) + match_proj(match_vec)
```

这样不改变 `num_ns`，也不触碰 RankMixer 的 `T` 约束。

### P2：单独 match token

如果 P1 有收益，再把 match 表征作为独立 NS token，让 query generator 和 HyFormer block 显式访问它。

候选拆法：

- 1 token：全部 8 个 fid 的 match 表征。
- 2 token：62-66 一个 token，89-91 一个 token。
- 进一步按 fid 拆 token 不建议第一轮做，token 数会增加，`D % T` 约束和 GPU 成本都会变麻烦。

### P3：更细的 top-id / top-value 特征

对 62-66，value 长尾极强，top positions 可能最有用：

- 每个 fid 取 top-1/top-3 value 对应的 id。
- top id embedding + top value log scale。
- top value 占 sum 的比例，表达兴趣集中度。

这类特征比全 list attention 便宜很多，也符合这组特征“小 vocab + value 强度”的结构。

## 5. 实现注意事项

### 5.1 从原始列读取，别直接用扁平 schema slice 对齐

因为当前 schema 中：

- user_int dim 来自 p99 quantile。
- user_dense dim 来自 max length。

同一个 fid 的 int/dense flatten dim 不总是相等，例如 train 中 fid65 int p99 dim=26，但 dense max dim=111。若直接按扁平 slice 做 element-wise 融合，会错过 tail，甚至在 train/infer schema 不同的情况下产生不一致。

建议在 `dataset.py` 中为这些 fid 单独读取原始 `user_int_feats_{fid}` 和 `user_dense_feats_{fid}`，在 batch conversion 阶段生成 match 特征。

### 5.2 62-66 要做长尾压缩

不要把 raw value 直接喂 MLP 或作为 unbounded weight。demo 中 value 可到 1e7 级，直接使用容易造成训练不稳定。优先：

```text
x = log1p(max(value, 0))
x = clip(x, upper)
w = x / (sum(x) + eps)
```

如果想让模型感知总量，把 `log1p(sum(value))` 作为额外 dense summary，而不是放大 pooling 权重。

### 5.3 89-91 要保留符号

不要对 89-91 使用 `log1p` 或 abs-only pooling 作为唯一信号。至少保留：

- positive mass。
- negative mass。
- max/min。
- signed weighted embedding 或 pos/neg 双通道 embedding。

### 5.4 保留 empty/missing 信息

部分 fid 在 demo 中会出现 len=0，特别是 91。空 list 本身可能有信息。建议显式提供：

- `valid_len == 0` indicator。
- 或在 value-aware pooling 中加入 learned empty embedding。

P0 可以先用 length summary 覆盖这点。

## 6. 推荐最终优先级

1. 先做 P0 dense summary，最低成本验证信号强度。
2. 若 P0 有收益，做 P1 value-aware pooling，并先加到现有 user_dense token，避免改变 token 数。
3. 若 P1 稳定收益，再做 P2 独立 match token。
4. 对 62-66 追加 top-value id 特征；对 89-91 追加 pos/neg 双通道 pooling。

我的直觉判断：这组特征的收益潜力高于普通 dense 归一化，因为 raw_data 明确告诉我们它们是 element-wise 对齐的结构化信号。最值得避免的是继续把 id 与 value 分开建模；最值得先做的是低成本的 value-aware pooling。
