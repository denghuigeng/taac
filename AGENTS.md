这是一个主题为“统一非序列特征与序列特征”的推荐系统算法大赛的 baseline 代码，需要提交所有运行需要代码到云平台的（虚拟）根目录上进行训练
训练阶段需要包含一个 run.sh 入口脚本，推理阶段需要一个 infer.py 入口脚本；先完成训练阶段，将模型的 ckpt 保存到 TRAIN_CKPT_PATH/{{train_dir_name}}/model.pt 中（详细见构造逻辑 trainer.py），然后在推理阶段在平台上选择模型配合 infer.py 进行预测
平台真实训练数据位于 `/data_ams/academic_training_data`，目前观测为 1000 个 parquet part，每个 part 约 1 个 Row Group；因此当前代码按 Row Group 切分时近似等价于按文件切分。

比赛基于 AUC 进行评估

进行修改时请：
1. 不要写防御式编程，有问题提前 raise
2. 不要写过于冗长的代码，保持简洁，不要过度包装
3. 不要写冗长的注释，只考虑关键步骤的注释，同时在注释中写清楚 shape，如
4. 同步考虑 train 阶段和 infer 阶段的实现，避免只实现了 train 阶段导致 infer 阶段无法使用
```
a = get_embedding()  # (B, L_i, D)
```
思考问题时请：
1. 优先从数据本身出发
2. 注意工程的实现效率，提供计算的 GPU 资源比较紧张

---
常用符号约定：

数据 & 特征工程侧：
- `B`: 当前 batch 的样本数；最后一个 batch 可能小于 `batch_size`。
- `RG`: Parquet Row Group；`N_rg` 表示 Row Group 数，训练/验证切分以 RG 为单位。
- `fid`: schema 中的原始 feature id，如 `user_int_feats_{fid}`。
- `vs`: 某个离散 feature 的 `vocab_size`；id=0 约定为 padding。
- `dim_f`: 单个非序列 feature 在扁平 tensor 中占用的长度，标量为 1，多值特征大于 1。
- `offset_f`: feature `f` 在扁平 tensor 中的起始位置。
- `U_int`: `user_int_feats` 的扁平总维度，即 `user_int_schema.total_dim`。
- `I_int`: `item_int_feats` 的扁平总维度，即 `item_int_schema.total_dim`。
- `U_dense`: `user_dense_feats` 的扁平总维度，即 `user_dense_schema.total_dim`。
- `I_dense`: `item_dense_feats` 的扁平总维度；当前 baseline 通常为 0。
- `domain`: 序列域名，如 `seq_a/seq_b/seq_c/seq_d`。
- `S_domain`: 某个 `domain` 的 side-info 特征数，即 `len(sideinfo_fids[domain])`，不含时间戳 fid。
- `L_domain`: 某个 `domain` 的 padding/truncation 长度，即 `_seq_maxlen[domain]`。
- `len_domain`: batch 内每条样本该 domain 的有效长度 tensor，shape `[B]`。
- `ts_fid_domain`: 某个 `domain` 的时间戳 feature id。
- `tb_domain`: 某个 `domain` 的 time bucket tensor，shape `[B, L_domain]`。
- `N_tb`: time bucket embedding 槽位数，即 `NUM_TIME_BUCKETS`。

模型 & 训练 & 推理侧：
- `B`: 当前 batch 的样本数，和数据侧一致。
- `D`: `d_model`，主干 token 维度
- `E`: `emb_dim`，单个离散 feature embedding 维度。
- `H`: `num_heads`，attention head 数。
- `Dh`: 单个 head 的维度，`Dh = D // H`。
- `S`: sequence domain 数量，即 `len(seq_domains)`；注意不要和数据侧 `S_domain` 混用。
- `i`: sequence domain 的下标；`domain_i` 表示第 `i` 个 domain。
- `F_i`: 第 `i` 个 domain 的 side-info 特征数，等价于数据侧该域的 `S_domain`。
- `L_i`: 第 `i` 个 domain 当前序列 token 长度；进入模型时通常等于 `L_domain`，经过 `LongerEncoder` 后可能变为 `top_k`。
- `M`: non-sequence token 数，即 `num_ns`。
- `Nq`: 每个 domain 生成的 query token 数，即 `num_queries`。
- `T`: RankMixer 输入 token 总数，`T = Nq * S + M`；`rank_mixer_mode='full'` 时要求 `D % T == 0`。
- `A`: `action_num`，输出 logit 维度；当前二分类训练默认 `A=1`。
- `K`: `num_hyformer_blocks`，HyFormer block 层数；避免和 attention 的 K/key 混写。
- `top_k`: `LongerEncoder` 保留的最近有效 token 数。
- `Q/K/V`: attention 中的 query/key/value；不要和 `K=num_hyformer_blocks` 混用在同一段说明里。
- `mask`: padding mask，shape 通常为 `[B, L_i]`，语义为 True 表示 padding。
- `logits`: 模型输出，训练默认 shape `[B, 1]`，squeeze 后为 `[B]`。
- `y`: label tensor，shape `[B]`，当前为 `label_type == 2`。

---
提醒：
* 在 demo_data 目录下的是比赛方提供的 1000 训练数据示例
* 平台上用于 train 和用于 infer 的机器的时区是不同的，处理时间时请强制使用 UTC，如 `datetime.fromtimestamp(ts, timezone.utc)`
* 如果你需要了解原始数据的特征，请参考 notes/raw_data.md
* 你可以从 helpers/origin/ 中找到官方提供的原始 baseline 代码用来和当前仓库内容对比
* 你可以从 helpers/get_stats/infer_stats/ 和 helpers/get_stats/train_stats/ 中分别找到 infer 阶段和 train 阶段的全局数据统计（有需要请优先查看 .txt 文件， .json 文件很大，适合脚本阅读）
* 你可以从 notes/platform.md 中获取关于平台使用、数据分布获取、flash_attn 库使用等更多信息
* train 阶段数据的时间分布为 1 周，但是 infer 阶段时间只涵盖了 train 数据之后的 2h，这是两者分布的最大差别
* 当前项目实现了 reindex 策略，如果你需要了解其中的设计以及 schema 相关的配置方案，请参考 notes/schema.md

---
关于 domain_c_seq_47 列特征：
* 这列数据代表用户历史交互的 item_id，能够通过 `np.load(os.path.join(USER_CACHE_PATH, "seq_c_fid47_hotness_counts.npy"), mmap_mode='r')` 加载其在 train 数据中的交互次数；通过 `np.load(os.path.join(USER_CACHE_PATH, "infer_seq_c_fid47_hotness_counts.npy"), mmap_mode='r')` 加载其在 infer 数据中的交互次数；由此能够得到其交互热度
* domain_c_seq_47 中的 item_id 与 train & infer 阶段的原始 `item_id` 列不重合（min(`item_id`) = max(`domain_c_seq_47`) + 1）
* 关于该列特征的更多统计信息见 helpers/get_stats_v2/seq_c_fid47_stats 中的静态文件

---
关于静态 hotness cache：
* `helpers/get_stats_v4/seq_sparse_hotness.py` 负责生成这些缓存；train / infer 都写到 `USER_CACHE_PATH`，infer 文件统一加 `infer_` 前缀
* 可直接 `np.load(..., mmap_mode='r')` 读取的 v4 count array：
  * `seq_b_fid69_hotness_counts.npy` / `infer_seq_b_fid69_hotness_counts.npy`
  * `seq_c_fid29_hotness_counts.npy` / `infer_seq_c_fid29_hotness_counts.npy`
  * `seq_c_fid34_hotness_counts.npy` / `infer_seq_c_fid34_hotness_counts.npy`
  * `seq_a_fid38_hotness_counts.npy` / `infer_seq_a_fid38_hotness_counts.npy`
  * `seq_d_fid23_hotness_counts.npy` / `infer_seq_d_fid23_hotness_counts.npy`
* 同目录还会生成对应的 `*_hotness_summary.{json,txt}`、`*_hotness_meta.json`、`*_hotness_top.json`
* 这些 count array 的语义都是 `counts[item_id] = raw history 中该 id 的正样本出现次数`，`0` 保留为 padding
* v2 / fid47 相关逻辑若需要热度统计，继续沿用 `seq_c_fid47_hotness_counts.npy` / `infer_seq_c_fid47_hotness_counts.npy`，读取方式与上面一致
