# JUDO 第一阶段实验
基线提交 6d8872e1c280e4393a12c7d4217d72c0279f7bce。用仓库三份 JSONL、MMAD、Real-IAD 和本地 Qwen2.5-VL-7B-Instruct，实现冻结视觉编码器的反事实正常预测、异常定位、一致性、问答与配对排序。启动小规模联合训练和对照，检查梯度及留出样本。暂不做 GRPO 或全量基准结论。
在 judo 环境中执行 python -m predictive.prepare 和 python -m predictive.train --help。predictive_runs 下保存划分、配置、指标 JSONL、LoRA 和预测头。
