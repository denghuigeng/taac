# Learning Rate Scheduler Notes

## 当前训练形态

当前代码不是上一届常见的全局 `AdamW`：`trainer.py` 已经把 `nn.Embedding.weight` 全部归到 sparse 参数，用 `Adagrad(lr=sparse_lr, weight_decay=sparse_weight_decay)`；其他参数归到 dense 参数，用 `AdamW(lr=lr, betas=(0.9, 0.98))`。因此 scheduler 不宜简单对两个 optimizer 使用同一条 lr 曲线。

`run.sh` 当前有效配置是：

- dense: `AdamW(lr=1e-4, betas=(0.9, 0.98))`
- sparse: `Adagrad(lr=0.05, weight_decay=0.0)`
- `batch_size=256`, `grad_accum_steps=4`, `num_epochs=20`, `patience=3`
- `split_mode=timestamp`, `valid_ratio=0.1`
- `use_amp bf16`, `clip_grad_norm_=1.0`
- `reinit_sparse_after_epoch=1`, 但 `reinit_cardinality_threshold=0` 默认表示不重置任何 embedding

按 101 万训练样本、10% timestamp valid 粗略估计，每 epoch 约 `0.9 * 1010000 / 256 / 4 = 888` 个 optimizer step，20 epoch 约 1.8 万 step。这个量级更适合用 step-based scheduler，不适合按 epoch 做很粗的 `StepLR` / `MultiStepLR`。

## 数据约束

`helpers/get_stats` 里的统计对 scheduler 的主要含义：

- train 扫描 101 万行、1000 个 Row Group；infer 扫描 31 万行、1000 个 Row Group。
- train 正例率约 9.59%，二分类目标有明显不均衡，但不是极端稀疏点击率。
- train timestamp 到 `2026-03-23 07:40:35`，infer 从同一时间后开始到 `09:13:44`，是非常近的未来时间切片；valid 也应尽量模拟这种未来切片。
- sequence 很长且接近 cap：train p99 为 `seq_a=1990, seq_b=1993, seq_c=2551, seq_d=3961`；infer p99 为 `seq_a=1991, seq_b=1994, seq_c=2630, seq_d=3965`。infer 的 `seq_c/seq_d` 略长。
- sparse ID 极高基数且长尾很重：例如 `seq_c fid=47 vocab=86.3M`, `seq_b fid=69 vocab=64.7M`, `seq_c fid=29 vocab=5.76M`。很多 embedding 行在一个 epoch 内只被很少更新。
- 推荐 embedding rows 约 1.615 亿，但当前 `--emb_skip_threshold 1000000` 会跳过超高基数特征的显式 embedding；剩余 embedding 仍然包含大量中高基数和长尾特征。

结论：dense 主干需要 warmup 和平滑退火；sparse embedding 更需要保留对长尾/晚到样本的学习能力，不应该和 dense 主干一起被强力 decay 到很低。

## 推荐优先级

### 方案 A：dense warmup + cosine；sparse 常数 lr（首选）

这是当前结构下最稳妥的第一选择。

- dense `AdamW`: 使用 `LambdaLR` 或 `SequentialLR(LinearLR + CosineAnnealingLR)`。
- sparse `Adagrad`: 不挂 scheduler，保持 `sparse_lr=0.05`。
- warmup: 5% 总 optimizer steps，或至少 500 step；当前 20 epoch 约 1.8 万 step，可取 800-1000 step。
- cosine eta_min: dense lr 的 3%-10%，即 `3e-6` 到 `1e-5`；不建议直接退到 `1e-6`，因为 infer 是紧邻未来切片，过早过低会削弱后期适配。
- dense base lr: 当前 `1e-4` 偏保守；若训练稳定，可直接试 `2e-4` 或 `3e-4` 配 warmup，不建议一上来照搬 `8e-4`。

为什么适合当前：

- dense 主干包含 projection、LongerEncoder、query generator、RankMixer、classifier，这些参数对初始阶段梯度尺度敏感，warmup 有价值。
- embedding 已由 `Adagrad` 根据历史累计梯度自适应缩小频繁 ID 的有效步长；长尾 ID 本身更新少，再额外 cosine decay 容易让后期出现的 ID 学不到。
- `Adagrad` 与 epoch 后高基数 embedding reinit 逻辑耦合。如果未来开启 `reinit_cardinality_threshold`，重建 sparse optimizer 后再叠加 scheduler 会让“重启后 embedding 处在低 lr”或“optimizer state 重建但 scheduler state 不一致”的问题更明显。

建议配置习惯：

```text
--lr 2e-4 或 3e-4
--sparse_lr 0.05
warmup_steps = max(500, int(0.05 * total_optimizer_steps))
min_dense_lr = 0.05 * lr
sparse scheduler = none
```

如果只想最小改动，可以先保留 `--lr 1e-4`，只给 dense 加 5% warmup + cosine 到 `5e-6`。但从比赛调参角度，`1e-4` 配 scheduler 的收益可能不如把 dense base lr 提到 `2e-4/3e-4`。

### 方案 B：dense warmup + cosine；sparse 短 warmup 后常数 lr

这是方案 A 的轻微增强，适合观察到 early loss 抖动、embedding 梯度过大、或开启更多未跳过 embedding 后显存/梯度更不稳定的情况。

- dense: 同方案 A。
- sparse: 只做 200-500 optimizer step 的 linear warmup，从 `0.1 * sparse_lr` 到 `sparse_lr`，之后保持常数。
- 不对 sparse 做 cosine decay。

为什么适合当前：

- 当前 `sparse_lr=0.05` 对 `Adagrad` 是合理的 CTR/推荐常见量级，但初始未累计梯度时有效步长最大。
- 超高基数 feature 已被 `emb_skip_threshold` 跳过，但中高基数序列和 item/user sparse 特征仍多；短 sparse warmup 可以减少最初几个 step 的 embedding 冲击。
- 之后保持常数，让后期时间切片与长尾 ID 仍有足够学习能力。

建议配置习惯：

```text
--lr 2e-4 或 3e-4
--sparse_lr 0.05
warmup_dense_steps = max(500, int(0.05 * total_optimizer_steps))
warmup_sparse_steps = 200 到 500
min_dense_lr = 0.05 * lr
sparse after warmup = constant
```

如果后续把 `sparse_lr` 提到 `0.08/0.1`，这个方案比纯常数 sparse lr 更安全。

### 方案 C：dense warmup + cosine with floor；sparse 分段常数

这是更偏推荐系统经验的策略：dense 退火，sparse 只在中后期小幅降档，而不是连续退火。

- dense: 5% warmup + cosine 到 `0.05 * lr`。
- sparse: 前 60%-70% steps 保持 `0.05`，后 30%-40% steps 降到 `0.02` 或 `0.03`。
- 如果使用 epoch-end validation 和 early stopping，按 optimizer step 而不是 epoch 边界降档。

为什么适合当前：

- sparse 参数的长尾学习需要持续步长，但后期为了稳定 ranking/logloss，可以小幅降档。
- 相比 cosine 把 sparse lr 退到很低，分段常数更不容易错杀后期新鲜样本、短未来切片和低频 ID。
- infer 紧邻 train 末尾，后期样本更接近线上分布，后期 sparse lr 不宜太小。

建议配置习惯：

```text
sparse_lr = 0.05 for step < 0.65 * total_optimizer_steps
sparse_lr = 0.02 or 0.03 afterwards
```

这个方案适合在方案 A/B 已经稳定后再试，不建议作为第一版实现，因为它多一个需要决定的降档比例。

## 不建议优先尝试的做法

- 不建议全局统一 `AdamW + cosine` 替代当前双 optimizer。当前 embedding 与 dense 参数的优化器差异是有意义的，尤其面对 1.6 亿级 embedding row 与长尾 ID。
- 不建议对 sparse `Adagrad` 使用和 dense 完全相同的 cosine decay，尤其不建议退到 `1e-6` 量级。这样会让后期长尾 ID 基本停止学习。
- 不建议 `ReduceLROnPlateau` 作为主方案。timestamp valid 很窄，AUC/logloss 噪声和时间切片偏差会把 lr 调度变成验证集驱动的偶然决策。
- 不建议 `OneCycleLR` 作为第一选择。它对最大 lr、pct_start、总步数更敏感；当前还有 `Adagrad` sparse optimizer 和 early stopping，容易和推荐场景的长尾学习冲突。
- 不建议 epoch-level `StepLR`。当前每 epoch 约 888 optimizer step，early stopping patience 又短，按 epoch 降 lr 太粗。
- 不建议照搬上一届 `base_lr=8e-4` 给当前 dense 主干。当前模型有长序列压缩、RankMixer token mixing、bf16、global grad clipping 和双 optimizer；`8e-4` 可作为后续上界探索，但第一批推荐从 `2e-4/3e-4` 开始。

## 和上一届配置的关系

上一届三个配置里，最值得借鉴的是：

- `AdamW(betas=(0.9, 0.98))`：当前 dense optimizer 已采用。
- warmup + cosine：适合 dense 主干，可以保留。
- parameter grouping：当前已更进一步地按 `nn.Embedding` vs 非 embedding 分成 `Adagrad` 与 `AdamW`。
- mixed precision：当前 `bf16` AMP 已采用。

但上一届的全局 `AdamW` 或 embedding lr 仅做 `base_lr * 0.5` 不应直接照搬。当前 sparse 特征不是 AdamW 参数组，而是独立 `Adagrad`；scheduler 也应体现这个差异。

## 实现建议

实现时建议只新增少量训练参数：

```text
--lr_scheduler none|dense_cosine|dense_cosine_sparse_warmup|dense_cosine_sparse_step
--lr_warmup_ratio 0.05
--lr_warmup_steps 0          # >0 时覆盖 ratio
--lr_min_ratio 0.05
--sparse_warmup_steps 0
--sparse_decay_step_ratio 0.65
--sparse_final_lr 0.02
```

训练循环里 scheduler step 应发生在 optimizer step 之后，并且只在 `should_step` 或 epoch 末 leftover optimizer step 后调用一次，不能按 micro-batch 调。

如果实现方案 A，代码复杂度最低：只给 `dense_optimizer` 建 scheduler；`sparse_optimizer` 不建 scheduler。TensorBoard 可以额外记录 `LR/dense` 和 `LR/sparse`，方便检查 warmup/decay 是否按 optimizer step 而不是 micro step 生效。

## 建议试配顺序

1. `dense_cosine`: `lr=2e-4`, `sparse_lr=0.05`, warmup 5%, dense min ratio 0.05, sparse constant。
2. `dense_cosine`: `lr=3e-4`, `sparse_lr=0.05`, warmup 5%, dense min ratio 0.05, sparse constant。
3. `dense_cosine_sparse_warmup`: `lr=3e-4`, `sparse_lr=0.05`, dense warmup 5%, sparse warmup 300 step。
4. 若前面稳定但后期 logloss 抖动，试 `dense_cosine_sparse_step`: sparse 在 65% total steps 后降到 `0.02/0.03`。
5. 只有当上述都稳定且欠拟合明显时，再把 dense `lr` 上探到 `5e-4`；`8e-4` 应作为激进上界，不作为当前默认。

优先看 timestamp valid 的 AUC/logloss，同时关注后几个 epoch 是否出现 valid 变好但 train loss 继续大幅下降的过拟合迹象。当前 infer 是紧邻未来 1.5 小时，过早把 lr 衰减到接近 0 不一定是好事。