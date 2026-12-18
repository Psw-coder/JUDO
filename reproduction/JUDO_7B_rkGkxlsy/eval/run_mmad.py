import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import random
from pathlib import Path
import time

from PIL import Image

root = Path(__file__).resolve().parents[1]
data = root/"data"
mmad = Path("/data/disk1/projects/datasets/MMAD")
from summary import caculate_accuracy_mmad

def read_lines(path):
    with path.open() as src:
        for line in src:
            if line.strip():
                yield json.loads(line)

def save_lines(path, rows):
    with path.open("w") as out:
        for r in rows:
            out.write(json.dumps(r,ensure_ascii=False)+"\n")

def parse_conversation(meta):
    for key, conversation in meta.items():
        if key.startswith("conversation"):
            questions, answers, types = [], [], []
            for idx, qa in enumerate(conversation):
                items = list(qa["Options"].items())
                random.shuffle(items)
                text, options, correct = "", {}, None
                for index, (option, value) in enumerate(items):
                    label = chr(65+index)
                    text += f"{label}. {value}\n"
                    options[label] = value
                    if option == qa["Answer"]:
                        correct = label
                questions.append({"text":qa["Question"],"opts_text":text,"options":options,"qid":idx})
                answers.append(correct)
                types.append(qa.get("type","unknown"))
            return questions, answers, types
    return [], [], []

def prepare(args):
    source = Path(args.annotations) if args.annotations else (mmad/"mmad.json")
    raw = json.loads(source.read_text())
    known_train = set(json.loads((data/"training_query_images.json").read_text()))
    random.seed(42)
    rng = random.Random(42)
    references = {}
    missing = []
    for name, meta in raw.items():
        candidates = meta.get("random_templates",[])
        available = [ref for ref in candidates if (mmad/ref).is_file()]
        if not (mmad/name).is_file() or not available:
            missing.append(name)
            continue
        references[name] = random.choice(available)
    if missing:
        raise RuntimeError(f"{len(missing)} MMAD images or their normal references missing: {missing[:12]}")
    rows = []
    groups = defaultdict(list)
    for name,meta in raw.items():
        query, labels, types = parse_conversation(meta)
        assert len(query) == len(labels) == len(types) and query, name
        for qa, correct, kind in zip(query,labels,types):
            assert correct in qa["options"], (name,qa)
            item = {"id":len(rows),"image":name,"template":references[name],"qa":qa,"correct_answer":correct,
                    "question_type":kind,"train_query":name in known_train}
            rows.append(item)
            groups[(name.split("/")[0],kind)].append(item)
    pilot = sorted((x for items in groups.values() for x in rng.sample(items,min(5,len(items)))), key=lambda x:x["id"])
    save_lines(data/"mmad_full.jsonl",rows)
    if not args.only_full:
        save_lines(data/"mmad_pilot.jsonl",pilot)
    record = {
        "source": str(source), "images": len(references), "questions": len(rows),
        "heldout_queries":sum(not x["train_query"] for x in rows),
        "heldout_images":len({x["image"] for x in rows if not x["train_query"]}),
        "questions_per_task":Counter(x["question_type"] for x in rows),
        "pilot_questions":len(pilot), "seed":42,
    }
    (data/("eval_full_audit.json" if args.only_full else "eval_audit.json")).write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record))

@lru_cache(maxsize=384)
def load_image(name):
    with Image.open(mmad/name) as source:
        return source.convert("RGB").resize((512,512),Image.LANCZOS)

def worker(args):
    import eval_seg_mult as original
    original.SYSTEM_PROMPT = original.make_system_prompt(16,16)
    prescribed = list(read_lines(data/f"mmad_{args.split}.jsonl"))[args.rank::args.world]
    folder = root/"metrics"/args.label
    folder.mkdir(parents=True,exist_ok=True)
    output = folder/f"{args.split}.rank{args.rank}.jsonl"
    previous = {r["id"] for r in read_lines(output)} if output.is_file() else set()
    pending = [r for r in prescribed if r["id"] not in previous]
    if not pending:
        print(f"{args.label} rank={args.rank}: {len(previous)} completed",flush=True)
        return
    engine = original.OptimizedMultiGPUEngine(args.model,num_gpus=1,enable_kv_cache=True)
    start = time.monotonic()
    with output.open("a") as out, ThreadPoolExecutor(max_workers=8) as readers:
        for ix in range(0,len(pending),args.batch):
            items = pending[ix:ix+args.batch]
            def load(item):
                return (load_image(item["image"]),load_image(item["template"]),item["qa"],
                        item["image"],item["correct_answer"],item["question_type"])
            data_rows = list(readers.map(load,items))
            result = engine._run_chunk(data_rows,0)
            if len(result) != len(items):
                raise RuntimeError((len(result),len(items)))
            batch = []
            for row,p in zip(result,items):
                assert row["image"] == p["image"] and row["question"] == p["qa"]["text"]
                row.update(id=p["id"], train_query=p["train_query"], template=p["template"])
                batch.append(json.dumps(row,ensure_ascii=False)+"\n")
            out.write("".join(batch))
            out.flush()
            progress = min(ix+args.batch,len(pending))
            print(f"PROGRESS {args.label}/{args.split} rank={args.rank} {len(previous)+progress}/{len(prescribed)} "
                  f"{progress/(time.monotonic()-start):.2f} questions/s",flush=True)

def score(args):
    folder = root/"metrics"/args.label
    actual = [x for path in sorted(folder.glob(f"{args.split}.rank*.jsonl")) for x in read_lines(path)]
    manifest = list(read_lines(data/f"mmad_{args.split}.jsonl"))
    actual.sort(key=lambda row:row["id"])
    assert [x["id"] for x in actual] == [x["id"] for x in manifest], (len(actual),len(manifest))
    report = {}
    for slice_name,result in (("all", actual),("heldout", [r for r in actual if not r["train_query"]])):
        f = folder/f"{args.split}.{slice_name}.json"
        f.write_text(json.dumps(result,ensure_ascii=False)+"\n")
        caculate_accuracy_mmad(str(f))
        valid = [r for r in result if r["gpt_answer"] in "ABCDE" and len(r["gpt_answer"]) == 1]
        summary = (folder/f"{args.split}.{slice_name}_accuracy.csv").read_text().splitlines()[-1]
        report[slice_name] = {"questions":len(result),"valid_option":len(valid),
                              "all_questions_micro_acc":100*sum(r["gpt_answer"]==r["correct_answer"] for r in result)/len(result),
                              "repo_macro_scores":summary}
    (folder/f"{args.split}.summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

cli = argparse.ArgumentParser()
cli.add_argument("action",choices=["prepare","work","score"])
cli.add_argument("--label")
cli.add_argument("--model")
cli.add_argument("--split",choices=["pilot","full"],default="pilot")
cli.add_argument("--rank",type=int,default=0)
cli.add_argument("--world",type=int,default=1)
cli.add_argument("--batch",type=int,default=16)
cli.add_argument("--annotations")
cli.add_argument("--only-full", action="store_true")
args=cli.parse_args()
{"prepare":prepare,"work":worker,"score":score}[args.action](args)

