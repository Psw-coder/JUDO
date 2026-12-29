"""Audit the JUDO generation comparison and resample paired MMAD query images."""
import json
import sys
from pathlib import Path
import numpy as np

REPRO = Path("reproduction/JUDO_7B_rkGkxlsy")
OUT = Path("predictive_runs/judo_generate")
sys.path.insert(0, str((REPRO/"eval").resolve()))
from score_7task import mean_task_scores, task_order

MODELS = {"Qwen": REPRO/"metrics/base7b", "JUDO": REPRO/"metrics/official",
          "R3": OUT/"R3", "R2": OUT/"R2"}


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def audit(folder, manifest):
    rows = []
    for rank in range(4):
        for r,x in zip(lines(folder/f"full.rank{rank}.jsonl"),manifest[rank::4],strict=True):
            assert all(r[k]==x[k] for k in ("id","image","template","question_type","correct_answer","train_query"))
            assert r["question"]==x["qa"]["text"]
            rows.append(r)
    rows.sort(key=lambda x:x["id"])
    assert [r["id"] for r in rows]==list(range(39670))
    stats = mean_task_scores(rows)
    stats["heldout"] = mean_task_scores([r for r in rows if not r["train_query"]])
    stats["correct"] = sum(r["gpt_answer"]==r["correct_answer"] for r in rows)
    if 'answer_tag' in rows[0]:
        stats["tagged"]=sum(r["answer_tag"] for r in rows)
        stats["fallback"]=len(rows)-stats["tagged"]-stats["unparsed"]
    return stats, np.array([r["gpt_answer"]==r["correct_answer"] for r in rows],dtype=float)


def stratified(manifest, correct, repeats=10000):
    # Keep all questions belonging to a query image in the same bootstrap draw.
    # Per source, the first two cells are balanced within anomaly detection.
    groups = {}
    for i,r in enumerate(manifest):
        ds = r['image'].split('/')[0].replace('DS-MVTec','MVTec-AD')
        t = r['question_type']
        if t in ('Object Structure','Object Details'):
            t = 'Object Analysis'
        k = task_order.index(t)
        k = int('good' in r['image']) if k==0 else k+1
        cell = groups.setdefault(ds,{}).setdefault(r['image'],np.zeros((8,1+correct.shape[1])))
        cell[k,0]+=1
        cell[k,1:]+=correct[i]
    assert len(groups)==4 and sum(map(len,groups.values()))==8366
    rng = np.random.default_rng(42)
    all_scores = np.zeros((repeats+1,8,correct.shape[1]))
    for ds,g in sorted(groups.items()):
        counts=np.stack(list(g.values())).reshape(len(g),-1)
        summed=np.empty((repeats+1,counts.shape[1]))
        summed[0]=counts.sum(0)
        for start in range(1,repeats+1,250):
            chunk = summed[start:start+250]
            weights = rng.multinomial(len(g),np.full(len(g),1/len(g)),size=len(chunk))
            chunk[:] = weights@counts
        data=summed.reshape(repeats+1,8,-1)
        assert (data[:,:,0]>0).all()
        all_scores+=100/len(groups)*data[:,:,1:]/data[:,:,:1]
    tasks=np.concatenate((all_scores[:,:2].mean(1,keepdims=True),all_scores[:,2:]),axis=1)
    return np.concatenate([tasks,tasks.mean(1,keepdims=True)],axis=1)


def main():
    summary=json.loads((OUT/"summary.json").read_text())
    manifest=list(lines(REPRO/"data/mmad_full.jsonl"))
    models={}
    flags=[]
    for label,path in MODELS.items():
        stats,hits=audit(path,manifest)
        if label in summary:
            assert stats['source_macro']==summary[label]['source_macro']
        models[label]=stats
        flags.append(hits)
        print(label,stats['source_macro'],'heldout',stats['heldout']['source_macro']['Average'],
              'unparsed',stats['unparsed'],'tagged',stats.get('tagged'),'fallback',stats.get('fallback'))
    names=task_order+['Average']
    scores=stratified(manifest,np.stack(flags,axis=1))
    for i,label in enumerate(MODELS):
        np.testing.assert_allclose(scores[0,:,i],[models[label]['source_macro'][t] for t in names])
    paired={}
    for left,right in [('R2','R3'),('R2','JUDO'),('R3','JUDO')]:
        delta=scores[:,:,list(MODELS).index(left)]-scores[:,:,list(MODELS).index(right)]
        intervals=np.percentile(delta[1:],[2.5,97.5],axis=0)
        paired[left+'-'+right]={k:[delta[0,i],*intervals[:,i]] for i,k in enumerate(names)}
        print(left,right,{k:np.round(v,3).tolist() for k,v in paired[left+'-'+right].items()})
    (OUT/'comparison.json').write_text(json.dumps(dict(models=models,paired_delta_low_high_pp=paired,
        bootstrap=dict(seed=42,repeats=10000,unit='query image',strata='source')),indent=2))


if __name__=='__main__':
    main()
