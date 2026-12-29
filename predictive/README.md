# JUDO 第一阶段联合训练

从 JUDO 根目录运行。默认使用本地 judo 环境、models/Qwen2.5-VL-7B-Instruct 和 /data/disk1/projects/datasets 下的 MMAD、Real-IAD/*.zip。可以通过 JUDO_PYTHON 和 JUDO_DATA 修改路径。

## 当前实验

```bash
python -m predictive.status stage1
tail -f predictive_runs/stage1_F.log
```

每个 tmux 会话独占一个实验，现有其他进程会继续运行。每个实验从同一基座开始，用种子 42 做 200 次更新，每步累积 4 个任务。第 0 步和每隔 50 步在相同的留出样本上验证。每个非零验证步在 step_N 保存 LoRA 和适用的 normality.pt，根目录的 optimizer.pt 仅保留最新状态。配置、日志和逐题输出分别见 config.json、metrics.jsonl 和 val_N.json。

| GPU | 会话 | 训练目标 |
|---|---|---|
| 0 | judo_stage1_C | 比较描述、领域知识、工业选择题与解释的混合 SFT |
| 1 | judo_stage1_D | C 加合成样本、正常特征预测、定位及证据注入 |
| 2 | judo_stage1_E | D 加光照变化下的残差一致性及正常负例 |
| 3 | judo_stage1_F | E 加正常和干预图的 Yes/No 二分类与排序 |

D 至 F 每 20 个任务随机排列 6 个合成、5 个真实比较、5 个领域 QA、4 个工业 QA。C 去掉合成任务，按剩余比例抽取。C 与 D 之间同时变更了采样和多个组件，无法单独估计预测器贡献。E、F 的配对约束区别也包含二分类。更新数相同，计算量不同。

图像统一为 448×448。冻结视觉塔先编码观测与参考，再将四种互补遮挡视图分别编码。每个位置仅使用其被遮挡视图的预测。跨注意力从正常参考获取信息。残差经投影形成定位分数，选 16 个带位置的局部 token 和一个全局 token 放在图像后。训练中仅监督回答部分，比较和解释用自然语言，工业选择题先输出选项。单图领域 QA 直接使用冻结视觉特征。详细默认值见 implement-stage/ASSUMPTIONS.md。

## 验证范围

- QA_acc 使用 32 条留出问题的有效选项首 token，包括 20 张独立查询图。grid_AUROC 汇总这批问题的 16×16 网格，按题计权。两者均不能直接与论文全量 MMAD 或像素指标比较。
- removed_acc 和 changed 通过删除证据 token 测量，删除也改变后续位置。pair_acc 要求 8 对合成图中每对的正常、异常判断均正确才计该对得分。pair_gap 与 swapped_gap 是固定原图且交换证据前后的 Yes 减 No 分数差。简单合成图容易饱和，不能替代真实缺陷验证。
- 按文件内容哈希分配验证图并剔除跨集合共享的训练样本。另存的 data/mmad_clean.json 过滤全部源图和重叠模板，仅保留 random_templates。文件哈希无法消除重编码或同一实物的不同视角。
- 此轮只覆盖第一阶段，未启动 GRPO。预实验不用于选择最终超参或宣布优于原版。

## 复现

以下命令会生成数据清单并用新名称启动四个实验。先检查显卡负载，避免同卡重复启动。

```bash
conda activate judo
python -m predictive.prepare
OMP_NUM_THREADS=2 python -m unittest predictive.test_stage
bash predictive/pilot.sh repeat1
python -m predictive.status repeat1
```

单卡可用 `bash predictive/launch.sh 3 F short_F --steps 5 --every 5 --val-qa 4 --val-pairs 2`。启动脚本在剩余显存不足 48 GiB 或利用率达到 20% 时退出。每个名称只用一次。

## P0 完整留出集评估

固定原始 stage1_C 至 stage1_F 的第 200 步检查点。在 judo 环境从仓库根目录执行以下命令，输出目录需为新路径。

```bash
bash predictive/p0.sh predictive_runs/p0_repeat
python -m predictive.p0_summary predictive_runs/p0_repeat
```

四个 GPU 分别执行一组。每条记录的 original 和 ab 分别对应原顺序与交换 A/B 选项内容。raw 为所选字母，pred 已映射回原选项，logits 依照当次显示的字母保存。对 D/E/F 分别保留、置零、跨图交换、逐 token 等范数高斯随机替换或删除证据。采用固定种子 42，两个选项顺序共享同一组干预。原始记录在各组 JSONL 中，汇总文件为 summary.json。配对 bootstrap 按查询图抽样 10000 次，包含该图所有题，区间单位为百分点。

## P1 消融

实验定义和指标口径见 [实验记录](../EXPERIMENT_LOG.md)。依赖已有的训练划分、P0 记录和四组预实验第 200 步权重。新环境依次运行以下命令。已有同名日志时启动器将退出，以免覆盖现有训练。

```bash
conda activate judo
python -m predictive.p1_pairs
bash predictive/p1.sh
python -m predictive.status p1
```

可单独执行 `python -m predictive.p1_eval p1_direct` 复测指定模型。训练结束后相应会话依次评估本组模型及一个预实验模型。训练状态 done 仅表示训练结束，最终评估以 predictive_runs/p1_eval 的文件为准。

## P2

在已有 P1 训练与评估产物的环境中，依次执行 `python -m predictive.p2_pairs` 和 `bash predictive/p2.sh`。用 `python -m predictive.status p2` 查看训练、校准和测试进度。单模型重评入口为 `python -m predictive.p2_eval p2_mixed`，会重写该模型的 P2 评测输出。详细分组及指标见 [实验记录](../EXPERIMENT_LOG.md)。

## 四卡真实数据训练

在仓库根目录运行 `python -m predictive.status full`。批次和指标文件位于 predictive_runs/full_*/schedule.json 和 metrics.jsonl。训练结束后 tmux 会话自动运行最终评估。

本轮已启动。新环境完成上述 P1、P2 数据准备后用 `bash predictive/cache.sh` 建立共享缓存，等待 full_cache 下四个 done 标记后用 `bash predictive/full.sh` 启动。更改基座、数据或图像处理时须在新缓存目录重建。已有进程运行时避免重复启动。意外退出后，确认对应卡空闲，使用 `bash predictive/full.sh 3 --resume` 从最近完整检查点恢复 GPU 3 对应实验，其他组按 GPU 序号替换。
