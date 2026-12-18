import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

task_order = ["Anomaly Detection","Defect Classification","Defect Localization","Defect Description",
              "Defect Analysis","Object Classification","Object Analysis"]
paper_official = [65.04,74.74,73.01,84.56,89.41,94.04,87.58]
paper_base = [71.39,54.35,61.17,65.81,79.32,91.44,84.43]

def mean_task_scores(rows):
    counts = defaultdict(lambda:[0,0])
    for row in rows:
        source = row["image"].split("/")[0]
        if source == "DS-MVTec":
            source = "MVTec-AD"
        task = row["question_type"]
        if task in {"Object Structure","Object Details"}:
            task = "Object Analysis"
        assert task in task_order, task
        stratum = ("normal" if "good" in row["image"] else "abnormal") if task == "Anomaly Detection" else "all"
        cell = counts[source,task,stratum]
        correct = row["gpt_answer"] == row["correct_answer"]
        cell[0] += int(correct)
        cell[1] += 1

    def score_cell(source, task):
        values = [100*n/d for (s,t,_),(n,d) in counts.items() if s == source and t == task]
        return mean(values) if values else None

    by_source = {
       s:{t:score_cell(s,t) for t in task_order}
       for s in sorted({s for s,t,k in counts})
    }
    macro = {
       t:mean([v[t] for v in by_source.values() if v[t] is not None])
       for t in task_order
    }
    pooled = {}
    for task in task_order:
        stratum_stats = defaultdict(lambda:[0,0])
        for (s,t,k),(n,d) in counts.items():
            if t == task:
                stratum_stats[k][0] += n
                stratum_stats[k][1] += d
        pooled[task] = mean([100*n/d for n,d in stratum_stats.values()])
    return {
        "count":len(rows),
        "source_macro":macro | {"Average":mean(macro.values())},
        "question_pooled":pooled | {"Average":mean(pooled.values())},
        "by_source":by_source,
        "unparsed":sum(row["gpt_answer"] not in ("A","B","C","D","E") for row in rows),
    }

if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    args=cli.parse_args()
    rows=json.loads(args.input.read_text())
    result=mean_task_scores(rows)
    args.input.with_suffix(".seven_tasks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

