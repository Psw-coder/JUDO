from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

root = Path(__file__).resolve().parent
upstream = root / "upstream"
data = root / "data"
datasets = Path("/data/disk1/projects/datasets")
mmad = datasets / "MMAD"
real_zips = datasets / "Real-IAD"
bad = []
audit = {}

def rows(name):
    return [json.loads(line) for line in (upstream / name).read_text().splitlines() if line.strip()]

def safe_parts(value):
    p = PurePosixPath(value)
    assert not p.is_absolute() and ".." not in p.parts and p.parts, value
    return p.parts

def write_stage(name, records):
    path = data / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    (data / f"{name}.yaml").write_text("datasets:\n  - json_path: " + str(path) + "\n")
    audit[name] = len(records)

seg = rows("realiad_samples_gt.jsonl")
domain = rows("domain_qa_goods.jsonl")
grpo = rows("grpo_gt.jsonl")
assert (len(seg), len(domain), len(grpo)) == (1703,13143,1439)
train_queries = {r["image"] for r in domain+grpo}
prefixes = Counter()
resolved = []
with ExitStack() as stack:
    zips = {}
    for r in seg:
        row = dict(r)
        key = safe_parts(r["image_path"])
        prefixes[key[0]] += 1
        if key[0].lower() == "mmad":
            train_queries.add("/".join(key[1:]))
        for key_name in ("image_path","normal_image_path","mask_path"):
            value = r.get(key_name)
            if value is None or str(value).lower() in {"", "none", "null"}:
                row[key_name] = None
                continue
            prefix, *parts = safe_parts(value)
            if prefix.lower() == "mmad":
                dest = mmad.joinpath(*parts)
            elif prefix.lower() == "realiad":
                dest = data.joinpath("REAL-IAD", *parts)
                class_name = parts[0]
                if class_name not in zips:
                    archive = stack.enter_context(ZipFile(real_zips / f"{class_name}.zip"))
                    zips[class_name] = archive, {name.lstrip("./"): name for name in archive.namelist() if not name.endswith("/")}
                zipf, names = zips[class_name]
                member = next((names[x] for x in ("/".join(parts),"/".join(parts[1:])) if x in names),None)
                if member is not None:
                    info = zipf.getinfo(member)
                    if not dest.is_file() or dest.stat().st_size != info.file_size:
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        staged = dest.with_suffix(dest.suffix+".part")
                        with zipf.open(info) as src, staged.open("wb") as out:
                            shutil.copyfileobj(src,out)
                        staged.replace(dest)
            else:
                raise ValueError(value)
            if not dest.is_file():
                bad.append((key_name,value))
            row[key_name] = str(dest)
        resolved.append(row)

for tag, records, fields in (
    ("domain", domain, ("image",)),
    ("grpo", grpo, ("image","template_image","mask_path")),
):
    for r in records:
        for field in fields:
            value = r.get(field)
            if field == "mask_path" and not value:
                continue
            if not value or not mmad.joinpath(*safe_parts(value)).is_file():
                bad.append((tag,field,value))

audit["seg_sources"] = dict(prefixes)
audit["realiad_categories_read"] = sorted(zips)
audit["missing_training_paths"] = bad
if not bad:
    for tag, records in (("seg",resolved),("domain",domain),("grpo",grpo)):
        write_stage(tag,records)
    (data/"training_query_images.json").write_text(json.dumps(sorted(train_queries))+"\n")
(data/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print(json.dumps(audit,indent=2))
if bad:
    raise SystemExit("Missing referenced training files")

