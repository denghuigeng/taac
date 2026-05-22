# Schema 与 ID Reindex 说明

## 当前 reindex 策略总览

当前项目把各种离散 id 分成两层表示：

1. Parquet 原始数据中的 raw id：外部数据空间里的原始编号。
2. 模型实际输入的 compact id：由 `id_reindex_meta.json` 中记录的映射文件产生。

reindex 映射只使用 train 阶段数据构建。infer 阶段遇到 train 中没有出现过的 raw id 时，直接映射为 `0`。这里 `0` 复用 embedding 的 padding id 语义，因此 unseen id 不会产生 out-of-bound，也不会扩展 checkpoint 中的 embedding 表。

当前策略不 reindex 以下字段：

- `user_id`：用于提交预测结果的外部用户标识，不作为当前模型的 embedding 特征。
- `item_id`：当前要求不统计、不 reindex 的外部 item 标识。
- `label_type`、`label_time` 等标签/监督相关列。
- 样本级 `timestamp`。
- 各 sequence domain 的 timestamp fid，例如 `seq_c` 的 `ts_fid=27`。

当前策略会 reindex 进入 embedding 的 id 类特征：

- `user_int` 中 `vocab_size > 0` 的特征。
- `item_int` 中 `vocab_size > 0` 的特征。
- `seq` 中 `vocab_size > 0` 且不是该 domain `ts_fid` 的 side-info 特征。
- 包括 `seq_c` fid 47；但 fid47 的 hotness/count 相关静态文件仍然使用 raw id，见后文。

## dataset.py 中的运行时 reindex

`PCVRParquetDataset` 新增了 `reindex_meta_path` 参数。只要传入该路径，dataset 初始化时会：

1. 读取 `id_reindex_meta.json`。
2. 找到其中列出的每个 `id_reindex_*.npy`。
3. 用 `np.load(path, mmap_mode='r')` 加载 map。
4. 按 `(group, fid)` 放入 `self._reindex_maps`。
5. 用模块级 `_ID_REINDEX_MAPS` 缓存 mmap 对象，减少同一进程内重复加载。

实际 batch 转换时，reindex 的发生位置如下：

- `user_int` scalar：读 raw id -> non-positive 置 0 -> reindex -> compact id。
- `user_int` list：padding/truncation -> non-positive 置 0 -> 整个矩阵 reindex。
- `item_int` scalar/list：同上。
- sequence side-info：先填充到 `[B, L_i]`，再 reindex，然后做 compact vocab 的 out-of-bound 检查。
- match token 输入：fids 62-66 与 89-91 在构造 match token 前也会 reindex。

`_apply_reindex` 的核心逻辑是：

```python
out = zeros_like(arr)
valid = (arr > 0) & (arr < reindex_map.shape[0])
out[valid] = reindex_map[arr[valid]]
```

因此三类值会变成 `0`：

- raw id 本身 `<= 0`。
- raw id 超过 map shape，即大于 train 阶段见过的最大 raw id。
- raw id 在 shape 范围内，但 train 没出现过，对应 remap 值仍为 0。

dataset 的 OOB 检查发生在 reindex 之后，所以它检查的是 compact id 是否小于 compact schema 中的 `vocab_size`。这要求 `schema_path` 和 `reindex_meta_path` 必须配套。

## 与 seq_c fid 47 hotness 文件的兼容关系

`seq_c` fid 47 同时有两种含义：

1. raw 历史 item id，用来查询 hotness/count 静态文件。
2. 可选的 sequence side-info id，用来进入 embedding。

已有 hotness 文件保持 raw id 索引：

- `seq_c_fid47_hotness_counts.npy`
- `infer_seq_c_fid47_hotness_counts.npy`

这两个文件不能被 reindex 成 compact-id 版本，否则会破坏现有特征逻辑。

当前 dataset 的处理顺序保证兼容：

1. 先把 `domain_c_seq_47` 读入 `fid47_raw`。
2. 用 raw id 查询 train counts / infer counts。
3. 基于 raw id 生成 hotness bucket、fused hotness bucket、infer lift bucket、topk remap、fid47 dense 特征。
4. 如果 fid47 作为直接 sequence side-info 进入 embedding，再走普通 side-info 路径进行 reindex。

因此：fid47 的统计静态文件仍然使用 raw id；只有送入 embedding 的 fid47 id 才使用 compact id。

## Train 阶段使用到的静态文件

我已经在平台完成了 `id_reindex` 构建，train 阶段需要关注以下静态文件。

### 必需的 reindex 文件

- `USER_CACHE_PATH/id_reindex_meta.json`
- `USER_CACHE_PATH/id_reindex_schema.json`
- `USER_CACHE_PATH/id_reindex_*.npy`

`train.py` 默认路径解析：

- `--reindex_meta_path` 或环境变量 `ID_REINDEX_META_PATH` 优先。
- 否则使用 `USER_CACHE_PATH/id_reindex_meta.json`。
- `--schema_path` 优先。
- 否则使用 `USER_CACHE_PATH/id_reindex_schema.json`。

当前代码会显式检查 reindex meta 是否存在。也就是说，启用当前实现后，训练不再应该用 raw schema + 无 reindex map 的老路径。

### fid47 hotness 相关文件

如果当前训练配置启用了 fid47 派生特征，还需要：

- `USER_CACHE_PATH/seq_c_fid47_hotness_counts.npy`
- `USER_CACHE_PATH/infer_seq_c_fid47_hotness_counts.npy`

具体依赖关系：

- `use_seq_c_fid47_train_hotness_bucket`: 需要 train counts。
- `use_seq_c_fid47_fused_hotness_bucket`: 需要 train counts + infer counts。
- `use_seq_c_fid47_infer_lift_bucket`: 需要 train counts + infer counts。
- `USE_SEQ_C_FID47_TOPK_REMAP`: 当前代码由 train counts 构建 topk remap。
- `USE_SEQ_C_FID47_USER_DENSE`: 当前代码由 train counts 构建用户级 dense 特征。

这些 count 文件继续以 raw fid47 id 为索引，不能与 compact id schema 混淆。

### checkpoint sidecar

训练保存 checkpoint 时，`trainer.py` 会把训练时的 `schema_path` 复制到 checkpoint 目录，文件名固定为 `schema.json`。在默认 reindex 路径下，这个 checkpoint 内的 `schema.json` 是 compact schema，即 `id_reindex_schema.json` 的副本。

`train_config.json` 也会保存训练时的参数，包括 feature flag、模型结构参数、batch size、sequence length 等。infer 会依赖它恢复模型结构。

## Infer 阶段使用到的静态文件

infer 阶段必须使用和 train 相同的 compact id 空间。

### schema 解析顺序

`infer.py` 的 schema 解析顺序是：

1. 优先使用 `MODEL_OUTPUT_PATH/schema.json`。
2. 如果 checkpoint 目录没有该文件，回退到 `USER_CACHE_PATH/id_reindex_schema.json`。

正常情况下，checkpoint 目录里应该有 `schema.json`，并且它是训练时复制进去的 compact schema。

### reindex map

infer 固定需要：

- `USER_CACHE_PATH/id_reindex_meta.json`
- meta 中引用的所有 `id_reindex_*.npy`

infer 数据中的 raw id 会通过这些 train 阶段构建的 map 转成 compact id。没有出现在 train 中的 id 全部变成 `0`。

### fid47 hotness 文件

infer 是否需要 fid47 count 文件，由 checkpoint 的 `train_config.json` 中保存的 feature flag 决定。只要训练时启用了对应特征，infer 就必须能加载相同的静态文件：

- train-count/topk/dense 相关逻辑需要 `seq_c_fid47_hotness_counts.npy`。
- fused/lift 相关逻辑需要 `infer_seq_c_fid47_hotness_counts.npy`。

## 当前项目中的各种 schema

### 1. 原始 raw schema：仓库根目录 `schema.json` 或数据目录 `schema.json`

这是你手上的这份 `schema.json` 通常代表的含义。它描述的是 raw parquet 数据布局，而不是 reindex 后的模型 compact id 空间。

结构含义：

- `user_int`: 每项是 `[fid, raw_vocab_size, dim]`。
- `item_int`: 每项是 `[fid, raw_vocab_size, dim]`。
- `user_dense`: 每项是 `[fid, dim]`。
- `seq`: 每个 domain 包含 `prefix`、`ts_fid`、`features`。
- `seq.features`: 每项是 `[fid, raw_vocab_size]`，其中 timestamp fid 的 `vocab_size` 通常为 0。

用途：

- 告诉 stats 脚本有哪些原始列、列名如何拼出来。
- 告诉 v3 reindex 脚本哪些特征要扫描。
- 提供非序列多值特征的 `dim`。
- 提供 sequence domain 的 `prefix` 与 `ts_fid`。

这份 raw schema 通常不应该手动改成 compact vocab。它更像数据契约和静态构建入口。

### 2. reindex compact schema：`USER_CACHE_PATH/id_reindex_schema.json`

这是 v3 脚本根据 raw schema 和 train 数据生成的模型 schema。它保持以下内容不变：

- fid。
- feature 顺序。
- 非序列特征 dim。
- sequence domain 名称。
- sequence prefix。
- `ts_fid`。
- dense feature dim。

它会改写：

- `user_int` 的 `vocab_size`。
- `item_int` 的 `vocab_size`。
- 非 timestamp sequence side-info 的 `vocab_size`。

用途：

- train 阶段构建 embedding 表大小。
- train 阶段构建 `FeatureSchema` 与 `feature_specs`。
- infer 阶段在 checkpoint schema 缺失时作为 fallback。

这份 schema 必须和 `id_reindex_meta.json` 同源。

## 什么时候需要手动上传 schema.json

### 正常情况：不需要手动修改仓库里的 raw `schema.json`

推荐流程是：

1. 用 raw schema 运行 `helpers/get_stats_v3/run.sh`。
2. 在 `USER_CACHE_PATH` 得到 `id_reindex_schema.json` 和 `id_reindex_meta.json`。
3. train 默认读取 `USER_CACHE_PATH/id_reindex_schema.json`。
4. trainer 把 compact schema 复制进 checkpoint，命名为 `schema.json`。
5. infer 优先读取 checkpoint 内的 `schema.json`。

这时你手上的仓库根目录 `schema.json` 不需要改，也不应该改成 compact 版本。
