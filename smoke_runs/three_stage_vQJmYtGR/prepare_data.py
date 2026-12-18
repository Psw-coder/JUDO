import itertools
import json
from pathlib import Path
import shutil
from zipfile import BadZipFile, ZipFile

import yaml

work = Path.cwd()
source = Path("/data/disk1/projects/pzh/JUDO")
datasets = Path("/data/disk1/projects/datasets")
mmad = datasets / "MMAD"
realiad_archives = datasets / "Real-IAD"
data_dir = work / "data"
data_dir.mkdir(exist_ok=True)

def rows(name):
    return [json.loads(line) for line in (source / name).read_text().splitlines() if line.strip()]

def has_path(root, path):
    return bool(path) and (root / path).is_file()

grpo_full = rows("grpo_gt.jsonl")
grpo_ready = [r for r in grpo_full if all(has_path(mmad, r.get(key)) for key in ("image","template_image")) and (not r.get("mask_path") or has_path(mmad,r["mask_path"])) and bool(r.get("domain_gt"))]
qa_full = rows("domain_qa_goods.jsonl")
qa_ready = [r for r in qa_full if has_path(mmad,r.get("image"))]
seg_full = rows("realiad_samples_gt.jsonl")
archives = {}
for archive in realiad_archives.glob("*.zip"):
    try:
        f = ZipFile(archive)
        names = {name.lstrip("./"): name for name in f.namelist() if not name.endswith("/")}
        archives[archive.stem] = (f, names)
    except BadZipFile:
        continue

def real_entry(path):
    parts = Path(path).parts
    if parts[0].upper() == "REALIAD":
        parts = parts[1:]
    asset = archives.get(parts[0])
    if asset is None:
        return None
    f, names = asset
    name = next((names[k] for k in ("/".join(parts), "/".join(parts[1:])) if k in names), None)
    return (f, name) if name else None

seg_ready = [r for r in seg_full if all(real_entry(r[k]) for k in ("image_path", "normal_image_path")) and (not r.get("mask_path") or real_entry(r["mask_path"]))]
seg_smoke = []
keys = ("image_path", "normal_image_path", "mask_path")
for r in itertools.islice(seg_ready, 2):
    result = dict(r)
    for key in keys:
        if not r.get(key):
            continue
        f, member = real_entry(r[key])
        path = data_dir / r[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        with f.open(member) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        result[key] = str(path)
    seg_smoke.append(result)

smoke_seg_source = "REAL-IAD"
if not seg_smoke:
    smoke_seg_source = "MMAD mapped to segmentation SFT schema"
    for row in (r for r in grpo_ready if r.get("mask_path")):
        seg_smoke.append(dict(image_path=str(mmad/row["image"]),normal_image_path=str(mmad/row["template_image"]),mask_path=str(mmad/row["mask_path"]),gt=row["gt"]))
        if len(seg_smoke) == 2:
            break
grpo_smoke = [r for r in grpo_ready if r.get("mask_path")][:4]

for name, samples in (("seg",seg_smoke),("domain",qa_ready[:2]),("grpo",grpo_smoke)):
    if not samples:
        raise RuntimeError(f"No usable {name} samples")
    dest = data_dir / f"{name}.jsonl"
    dest.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in samples))
    (data_dir / f"{name}.yaml").write_text(yaml.safe_dump({"datasets":[{"json_path":str(dest)}]}))

audit = {
    "seg_realiad_archive_coverage": [len(seg_ready), len(seg_full)],
    "domain_image_coverage": [len(qa_ready), len(qa_full)],
    "grpo_image_mask_and_domain_coverage": [len(grpo_ready), len(grpo_full)],
    "realiad_archives_readable": sorted(archives),
    "smoke_seg_data": smoke_seg_source,
    "smoke_inputs": {"seg":len(seg_smoke),"domain":len(qa_ready[:2]),"grpo":len(grpo_smoke)},
}
(work/"data_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print(json.dumps(audit,indent=2))
