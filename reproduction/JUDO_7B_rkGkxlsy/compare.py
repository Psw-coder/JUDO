import json
from pathlib import Path

from eval.score_7task import task_order, paper_official, paper_base
from statistics import mean

root=Path(__file__).resolve().parent
paper_table={"official":dict(zip(task_order,paper_official)), "base7b":dict(zip(task_order,paper_base))}
paper_table["official"]["Average"]=81.20
paper_table["base7b"]["Average"]=72.56
models=("base7b","official","reproduced")
subsets=("all","heldout")
scores = {}
for label in models:
    scores[label]={}
    for subset in subsets:
        path=root/"metrics"/label/f"full.{subset}.seven_tasks.json"
        scores[label][subset]=json.loads(path.read_text())

rows={}
for subset in subsets:
    rows[subset]={}
    for task in (*task_order,"Average"):
        values={m: scores[m][subset]["source_macro"][task] for m in models}
        rows[subset][task] = values | {
            "delta_vs_official": values["reproduced"]-values["official"],
            "gain_vs_measured_base":values["reproduced"]-values["base7b"],
        }
        if subset == "all":
            rows[subset][task]["delta_vs_paper_JUDO"] = values["reproduced"]-paper_table["official"][task]

for subset in subsets:
    for model in models:
        scores[model][subset]["four_defect_tasks_avg"] = mean(scores[model][subset]["source_macro"][task] for task in task_order[1:5])

report = {
    "manifest":json.loads((root/"data/eval_full_audit.json").read_text()),
    "paper_table_1":paper_table, "comparison":rows,
    "details":scores,
}
(root/"metrics/comparison.json").write_text(json.dumps(report,indent=2)+"\n")
title = {
    "all":"MMAD 全量（论文时期 Hugging Face 标注）",
    "heldout":"排除训练查询图的 MMAD 子集",
}
lines=["# JUDO 复现结果",""]
for subset in subsets:
    lines.extend([
        f"## {title[subset]}","",
        "| 任务 | 本地 7B 基座 | 官方 JUDO 权重 | 本次微调 | 相对官方权重 | 相对本地基座 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for task,r in rows[subset].items():
        lines.append(f"| {task} | {r['base7b']:.2f} | {r['official']:.2f} | {r['reproduced']:.2f} | {r['delta_vs_official']:+.2f} | {r['gain_vs_measured_base']:+.2f} |")
    defect = [scores[model][subset]["four_defect_tasks_avg"] for model in models]
    lines.append(f"| 四个缺陷任务平均 | {defect[0]:.2f} | {defect[1]:.2f} | {defect[2]:.2f} | {defect[2]-defect[1]:+.2f} | {defect[2]-defect[0]:+.2f} |")
    lines.append("")
lines.extend([
    "三列本地结果使用相同题目、选项顺序、正常参照图及 JUDO 推理提示。",
    "对四个来源求各任务的宏平均，对七个任务等权求总分。检测采用正常和异常的均衡准确率，无法解析的回答计错。",
    "论文 Table 1 的 81.20 来自作者的历史 MMAD 评测。本地全量评测使用 2025-08-06 的公开标注和固定种子，本地基座也使用 JUDO 的带理由提示。",
])
(root/"FINAL_COMPARISON.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines))

