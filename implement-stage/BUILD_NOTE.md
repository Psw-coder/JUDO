# 实现记录
F0 数据入口与文件计数。F1 独立划分和配对数据。F2 预测及损失单测。F3 真实 GPU 训练及验证。F4 对照与复现说明。
## 运行
## 后续
GRPO 及全量评估待首轮验证。
## 阻塞

## 验证记录
- F0 运行 python -m predictive.prepare，counts.json 记录 1703、13143、1439 条原始记录。
- F1 完成全量 SHA256 核对，三份来源和两种划分的实际图像均已抽样读取。audit.json 显示 7272 个保留查询。复查后删除了导出中未过滤的 similar_templates。
- F2 运行 python -m unittest predictive.test_stage，两项通过，验证像素遮挡、分组覆盖、无直接观测复制和反向传播。
- F3 首次 pilot 启动因 CUDA_HOME 未设置而在导入时退出。launch.sh 改用 judo 的 nvcc。bash predictive/pilot.sh stage1 已启动四个会话，CUDA 见证值一致，四组均有真实更新。F 组第 9 步有非零排序损失。C 已完成第 50 步保存。
- F4 运行 python -m predictive.status stage1 核对进程与指标，复现入口见 predictive/README.md。
