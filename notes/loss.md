# Loss 实验笔记

## 0. 当前事实

当前代码虽然口头上常说 BCELoss，但实际训练路径是 `BCEWithLogits`：`trainer.py` 里模型输出 raw logits，再用 `F.binary_cross_entropy_with_logits(logits, label)`。这是对的，不建议退回先 sigmoid 再 BCE。

和 loss 选择最相关的事实：

- 训练正样本率约 `9.5917%`，负/正约 `9.43`，不是极端稀疏，但负样本仍显著占主导。
- trainer 早停和 best ckpt 以 valid AUC 为准，logloss 只是辅助记录；如果平台最终也是 AUC，则排序 loss 的优先级高于纯校准 loss。
- infer 数据没有真实 label，`label_type=0` 只是占位，不能从 infer label 推断先验。
- infer 是 train 之后紧邻的未来窗口：train timestamp max 约 `2026-03-23 07:40:35`，infer timestamp 约 `2026-03-23 07:40:35 ~ 09:13:44`。
- infer 序列长度略长，尤其 `seq_d`：train mean `2455`，infer mean `2578`；`seq_c` train mean `513`，infer mean `533`。
- `domain_c_seq_47` 的 infer 分布有明显长尾/新颖性：按 occurrence 看有 `89.35%` 在 train 中出现过，但按 unique id 只有 `63.12%` 在 train 中出现过，即 infer 有大量低频或未见 id。
- 当前 `run.sh` 仍用 `--split_mode row_group`，而 infer 是时间上紧邻 train 的未来窗口；loss 实验最好至少用 timestamp valid 复核一次，否则可能把 row-group split 的偶然性当成 loss 收益。

因此我的判断：第一阶段不要追求 train loss 更低，而是用 loss 改变梯度分配，让模型更重视少数正样本、难负样本、近期分布和长尾历史，从而提高 AUC。

## 1. 实验原则

1. 保留 BCE 作为 anchor，每个 loss 实验都要和同配置 BCE 对比 AUC、logloss、best epoch、训练是否更早过拟合。
2. 如果最终指标是 AUC，优先试 pairwise / hard-negative / mild class weight；如果最终指标含 logloss，再做 calibration。
3. 不要直接上过强 `pos_weight=9.43` 当主方案；它可能主要改变概率校准，未必涨排序。
4. focal 当前默认 `alpha=0.1` 不适合这里，因为代码里 alpha 是正类权重，会进一步压低本来只有 9.6% 的正样本。
5. loss 改动尽量只影响 train；infer 通常不需要同步改，除非做 temperature/logit-shift 这类推理后处理。

## 2. P0：BCEWithLogits 继续作为基线

公式：

```text
L_bce = BCEWithLogits(z, y)
z: logits, shape [B]
y: label,  shape [B]
```

它的优点是稳定、校准友好、和当前 valid logloss 一致。缺点是负样本多时，easy negatives 很快占据大量梯度；而 AUC 关心的是正负排序，不关心绝大多数 easy negatives 被压到多低。

建议保留一个完全不改 loss 的 baseline，后续所有结果只和同一随机种子、同一 split、同一特征配置比较。

## 3. P1：Weighted BCE，先扫轻中度正样本权重

公式：

```text
L = BCEWithLogits(z, y, pos_weight=w_pos)
```

候选：

```text
w_pos = 1.5 / 2 / 3 / 5 / 9.43
```

我的优先级：`2 -> 3 -> 5 -> 9.43`。`9.43` 是按 train 先验做完全 class balance，但在 AUC 任务里不一定最好；过大会让模型过度抬正样本，logloss 变差，也可能把某些本来应该低分的弱正样本拉得太高。

可能收益：

- 正样本 embedding / sequence pattern 学得更快，尤其多 epoch 但正样本梯度不足时。
- 对 recall 型排序有帮助。

风险：

- 如果 valid AUC 上升但 logloss 明显变差，说明更多是校准偏移。
- 如果最终指标含 logloss，weighted BCE 训练后的 posterior 会偏；理论上可在 infer 对 logits 减去 `log(w_pos)` 做常数校准，但这不改变 AUC。

## 4. P1：BCE + Batch Pairwise Rank Loss

这是我认为最值得优先尝试的 AUC 向 loss。

在一个 batch 内取正样本 logits `z_pos` 和负样本 logits `z_neg`，做 pairwise softplus：

```text
L_pair = mean softplus(-(z_pos - z_neg) / tau)
L = L_bce + lambda * L_pair
```

推荐候选：

```text
tau = 1.0
lambda = 0.05 / 0.1 / 0.2 / 0.5
```

当前正样本率约 9.6%，`batch_size=128` 时平均约 12 个正样本、116 个负样本，一个 batch 约 1400 对正负 pair，计算量可控。它比 weighted BCE 更直接对齐 AUC，因为 AUC 本质就是正样本分数高于负样本分数的概率。

实现变体：

- 全量 batch pairs：最简单，先试。
- hard negative pairs：每个正样本只取当前分数最高的 top-k negatives，例如 `k=16/32`，更接近 pAUC。
- detached hard weighting：先根据 `z_neg` 选 hard negatives，但不要让选择逻辑引入额外梯度。

我的直觉：如果平台指标主要是 AUC，`BCE + 0.1 * pairwise` 或 `BCE + 0.2 * hard-pairwise` 比单纯 weighted BCE 更可能涨分。

## 5. P1：Hard Negative / OHEM BCE

普通 BCE 会持续优化大量已经很容易的负样本。可以对 unreduced BCE 做样本级加权：

```text
bce_i = BCEWithLogits(z_i, y_i, reduction=none)
L = mean(w_i * bce_i)
```

候选权重：

```text
w_i = 1 + beta * stopgrad(sigmoid(z_i))      for y_i = 0
w_i = 1                                     for y_i = 1
beta = 0.5 / 1.0 / 2.0
```

或者只保留负样本中 loss/top-score 最高的 top-q：

```text
q_neg = 0.25 / 0.5
```

这类 loss 的目标是少管已经很低分的 easy negatives，多管和正样本抢排名的 hard negatives。它通常比 focal 更可控，因为只改负样本梯度。

风险：label 噪声或天然相似的负样本会被反复放大，可能导致 valid logloss 抖动；建议和 BCE 混合，不要完全替代 BCE。

## 6. P2：Focal Loss，但不要用当前默认 alpha

当前实现：

```text
L = alpha_t * (1 - p_t)^gamma * BCEWithLogits(z, y)
alpha_t = alpha * y + (1 - alpha) * (1 - y)
```

这里 `alpha` 是正类权重。正样本率只有 9.6%，所以 `alpha=0.1` 会进一步削弱正样本，不建议作为正式实验。

建议 sweep：

```text
alpha = 0.5 / 0.75 / 0.9
gamma = 0.5 / 1.0 / 2.0
```

优先组合：

```text
alpha=0.75, gamma=1.0
alpha=0.75, gamma=2.0
alpha=0.9,  gamma=1.0
```

直觉：这个数据不是极端稀疏，`gamma=2` 可能过强；`gamma=1` 更稳。focal 的收益主要来自降低 easy examples 权重，但它同时会影响正负两类，调不好会比 hard-negative BCE 更不稳定。

## 7. P2：Asymmetric Focal / ASL

推荐作为 focal 的更细粒度替代：正样本少动，负样本多做 focusing。

```text
L_pos = - (1 - p)^gamma_pos * y * log(p)
L_neg = - p^gamma_neg * (1 - y) * log(1 - p)
L = L_pos + L_neg
```

候选：

```text
gamma_pos = 0 / 1
gamma_neg = 2 / 4
negative_clip = 0 / 0.02 / 0.05
```

它适合“负样本多且 easy negatives 多”的场景，比标准 focal 更符合当前任务。先试：

```text
gamma_pos=0, gamma_neg=2, clip=0.02
gamma_pos=0, gamma_neg=4, clip=0.05
```

如果它涨 AUC 但 logloss 下降不明显，这是正常现象；ASL 本来更偏 ranking，而不是严格概率校准。

## 8. P2：Label Smoothing / Soft Targets

如果 label 有噪声，可以轻微平滑：

```text
y_smooth = y * (1 - eps) + 0.5 * eps
eps = 0.01 / 0.02 / 0.05
L = BCEWithLogits(z, y_smooth)
```

这个方向优先级不如 pairwise/weighted BCE。它可能让 logloss 更稳、减少过拟合，但也会压低正负 margin；如果最终只看 AUC，太大的 smoothing 可能伤排序。建议只试 `eps=0.01/0.02`。

## 9. P2：Logit Adjustment / Prior Correction

二分类里可以把 train 先验写进 loss：

```text
pi = 0.09591683
prior_logit = log(pi / (1 - pi)) ~= -2.244
L = BCEWithLogits(z + prior_logit_adjustment, y)
```

这类方法更多是校准和 class-prior 修正，不是我最看好的涨 AUC 方向。更实用的是：

- 初始化最后一层 bias 为 `logit(pi)`，让训练初期输出先验概率附近。
- 如果用了 `pos_weight` 并且看重 logloss，infer 阶段做常数 logit shift 校准。

如果只看 AUC，常数 shift 不改变排序，因此不要把这类实验排太前。

## 10. P3：Group-balanced BCE

train 和 infer 的分布不完全一致，普通 BCE 会让样本量大的旧分布主导梯度。可以按 group 做均衡：

```text
L_g = mean BCE over samples in group g
L = mean_g L_g
```

可选 group：

- timestamp bucket：按样本 `timestamp` 分天/小时，近期 bucket 单独成组。
- `seq_c` / `seq_d` length bucket：短、中、长序列。
- `seq_c_fid47` hotness bucket：recent/top ids 的 train hotness 分桶，例如 `0, 1, 2-3, ..., 8192+`。
- user activity bucket：四个 domain 长度或非空情况。

这个方向的目标不是追求 class balance，而是防止“老时间、高热 item、短序列”样本太多，导致模型在 infer 的近期长尾场景下泛化差。

如果每个 group 内正样本太少，可以退一步用 sample weight：

```text
w_i = clip(1 / sqrt(freq(group_i)), w_min, w_max)
L = mean(w_i * BCE_i)
```

推荐 clip：

```text
w_min = 0.5
w_max = 2.0 或 3.0
```

## 11. P3：Group DRO / Worst-group Loss

如果某些分布切片明显是 infer 重点，例如低热度 `seq_c_fid47`、超长 `seq_d`、最近 timestamp，可以用 Group DRO 思路：

```text
L = eta * logsumexp(L_g / eta)
```

`eta` 越小越偏 worst group。候选：

```text
eta = 0.05 / 0.1 / 0.2
```

实际使用时不建议 group 太多，先用 4 到 8 个粗 group，否则每个 batch 里 group 太稀，loss 噪声会很大。我的建议是先做：

```text
recent_time vs old_time
seq_c_fid47_hot vs seq_c_fid47_tail
seq_d_long vs seq_d_short
```

DRO 的收益点是分布鲁棒性，风险是牺牲整体平均 AUC。它适合放在 baseline 已经稳定后做小规模实验。

## 12. 推荐实验顺序

按性价比排序：

1. `BCE + pos_weight=2/3/5`：成本最低，快速判断正样本是否欠权重。
2. `BCE + 0.1/0.2 * batch_pairwise`：最贴近 AUC，优先级最高。
3. `BCE + hard_negative_pairwise(top16/top32)`：如果普通 pairwise 有收益，再试 hard 版本。
4. `focal alpha=0.75 gamma=1/2`：替换当前危险的 `alpha=0.1` 默认。
5. `ASL gamma_pos=0 gamma_neg=2/4 clip=0.02/0.05`：比 focal 更偏 hard negative。
6. `time-decay BCE`：专门应对 infer 是未来窗口的问题。
7. `fid47-tail weighted BCE/pairwise`：专门应对 infer 长尾 unique id 增多。
8. `density-ratio weighted BCE`：如果能稳定拿到 train/infer unlabeled hist，这是最系统的分布差异应对方案。

建议每次只改一个 loss 因子；如果要混合，先固定 BCE，再逐步加 `pairwise` 或 `sample_weight`。

## 13. 我最看好的三组配置

### 13.1 AUC 主线

```text
L = BCE + 0.1 * PairwiseSoftplus
```

理由：和 AUC 最一致，且不强依赖 class prior。若有效，再试 `lambda=0.2` 和 hard negative top-k。

### 13.2 正样本欠学习排查

```text
L = BCEWithLogits(pos_weight=3)
```

理由：比 `9.43` 温和，能快速验证正样本梯度是否不足。若 AUC 明显涨，再扫 `2/5/9.43`。

### 13.3 分布差异主线

```text
L = mean(w_shift(x) * BCE_i) + 0.1 * PairwiseSoftplus
```

其中 `w_shift(x)` 由 timestamp、序列长度、`seq_c_fid47` hotness bucket 共同决定。这个方向最贴近线上 infer 分布，但需要先把权重统计做稳。

## 14. 针对 train/infer 分布差异的特殊 loss 计算

### 14.1 问题定义

当前 train 和 infer 的差异主要不是 schema 不同，而是 covariate shift：

- infer 是 train 之后的未来 1.5 小时左右，时间分布更靠后。
- infer 的 `seq_c`、`seq_d` 更长，长历史用户比例略高。
- infer 的 `domain_c_seq_47` unique tail 更重，大量 item id 在 train 中未出现或只低频出现。
- train 正样本率可见，infer label prior 不可见；因此不要用 infer 的 `label_type=0` 估计负样本先验。

普通 BCE 优化的是 train empirical risk：

```text
E_train[L(f(x), y)]
```

但线上想要的是：

```text
E_infer[L(f(x), y)]
```

如果只存在 covariate shift，可以用 importance weighting 近似：

```text
E_infer[L] = E_train[p_infer(x) / p_train(x) * L]
```

### 14.2 Transductive density-ratio weighted loss

如果规则和工程允许使用 unlabeled infer 特征统计，最直接的特殊 loss 是 density-ratio weighted BCE：

```text
g = bucket(x)
w_g = clip((count_infer[g] + alpha) / (count_train[g] + alpha) * norm, 0.5, 3.0)
L = mean(w_g * BCEWithLogits(z, y))
```

`bucket(x)` 不要太细，推荐先用这些低成本维度：

```text
timestamp_hour_or_recent_bucket
seq_c_len_bucket
seq_d_len_bucket
seq_c_fid47_recent_hotness_bucket
seq_c_fid47_tail_indicator
```

其中 `seq_c_fid47_recent_hotness_bucket` 可以来自 train counts：

```text
0 / 1 / 2-3 / 4-7 / 8-15 / 16-31 / 32-63 / 64-127 / 128+
```

权重需要归一化到 batch mean 约 1，避免等效学习率乱跳：

```text
w = w / mean_batch(w)
```

直觉：这会显式提高“更像 infer 的 train 样本”的梯度权重，尤其是近期、长序列、低热/未见 fid47 相关样本。它比盲目加大正样本权重更精准，因为它对齐的是 covariate 分布，而不是 label prior。

风险：如果 bucket 太细，权重噪声会很大；如果 infer hist 只是小样本或和最终评测不一致，会过拟合当前 infer 分布。建议 `clip 0.5~3.0`，不要放开到 10 以上。

### 14.3 时间衰减 loss

如果不想显式用 infer 统计，可以用 train 内部的时间衰减近似未来窗口：

```text
w_time = exp((timestamp - t_max_train) / tau)
w_time = clip(w_time / mean(w_time), 0.5, 3.0)
L = mean(w_time * BCE_i)
```

候选：

```text
tau = 12h / 24h / 48h
```

这个 loss 的逻辑是：线上 infer 紧跟 train 尾部，越新的 train 样本越像 infer。它对 AUC/logloss 的影响要用 timestamp split 验证；用 row_group split 可能会误判。

### 14.4 fid47-tail aware loss

`domain_c_seq_47` 的 infer unique tail 更重，而这个特征又明显重要。可以给低热/未 topK 的样本更高权重：

```text
w_tail = 1 + beta * I(sample_has_recent_low_hot_fid47)
L = mean(w_tail * BCE_i)
```

候选：

```text
low_hot threshold = 0 / <=1 / <=16 / not_in_top100k
beta = 0.2 / 0.5 / 1.0
```

更稳的版本是只作用在 pairwise 项上：

```text
L = BCE + lambda * mean(w_pair * softplus(-(z_pos - z_neg)))
w_pair = max(w_tail_pos, w_tail_neg)
```

这样不会过度改变整体概率校准，但会强迫模型在长尾场景里拉开正负排序。

### 14.5 Group DRO for infer-heavy buckets

如果已经知道某些 bucket 在 infer 占比更高，可以对这些 bucket 做 DRO：

```text
L_g = mean BCE in bucket g
L = eta * logsumexp(L_g / eta)
```

推荐 group 不超过 8 个，例如：

```text
recent_time_old_time x fid47_hot_tail x seq_d_long_short
```

这等价于让模型不要在某个 infer-heavy group 上特别差。它比 density-ratio 更激进，适合在普通 weighted loss 有收益后再试。

## 15. 最后判断

如果只能跑很少实验，我会按这个顺序：

```text
1. BCE baseline 复现
2. BCE pos_weight=3
3. BCE + 0.1 * batch_pairwise
4. BCE + 0.2 * hard_pairwise_top32
5. BCE + time_decay(tau=24h)
6. BCE + density_ratio_weight(timestamp, seq_len, fid47_hotness)
```

其中第 3/4 是最像“为 AUC 涨分”的 loss，第 5/6 是最像“为 train/infer 分布差异兜底”的 loss。我的炼丹直觉是：单纯 focal 未必是主菜，`BCE + pairwise ranking + 轻量分布权重` 更可能在这个任务上稳定涨分。
