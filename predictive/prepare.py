"""Audit the source JSONL files and prepare image-disjoint splits."""
import json
from pathlib import Path

OUT = Path('predictive_runs/data')
SOURCES = dict(real='realiad_samples_gt', domain='domain_qa_goods', qa='grpo_gt')


def sources():
    return {k: list(map(json.loads, Path(v + '.jsonl').read_text().splitlines()))
            for k, v in SOURCES.items()}


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    data = sources()
    counts = {k: len(v) for k, v in data.items()}
    (OUT / 'counts.json').write_text(json.dumps(counts))
    print(counts)
    return data


def prepare():
    from hashlib import sha256
    from functools import lru_cache
    from collections import defaultdict
    from .data import ROOT, read

    @lru_cache(None)
    def digest(path):
        return sha256(read(path)).hexdigest()

    data = audit()
    rows = []
    for kind, entries in data.items():
        for i, e in enumerate(entries):
            q = e.get('image_path', e.get('image'))
            r = e.get('normal_image_path', e.get('template_image'))
            if e.get('mask_path'):
                digest(e['mask_path'])
            ids = {digest(q)}
            if r:
                ids.add(digest(r))
            rows.append((kind, i, int(digest(q), 16) % 10 == 0, ids))

    valid = set().union(*(ids for _, _, val, ids in rows if val))
    all_ids = set().union(*(row[-1] for row in rows))
    split = {'train': defaultdict(list), 'val': defaultdict(list)}
    for kind, i, val, ids in rows:
        if not val and ids & valid:
            continue
        split['val' if val else 'train'][kind].append(i)

    for subset in split.values():
        groups = defaultdict(dict)
        for i in subset['domain']:
            path = data['domain'][i]['image']
            groups['/'.join(path.split('/')[:2])][digest(path)] = path
        subset['normal_groups'] = [sorted(g.values()) for g in groups.values() if len(g) > 1]
        assert all(subset[k] for k in [*data, 'normal_groups'])
    (OUT / 'split.json').write_text(json.dumps(split))
    mm = json.loads((ROOT / 'MMAD/mmad.json').read_text())
    clean = {}
    overlap = 0
    for q, meta in mm.items():
        if digest(q) in all_ids:
            overlap += 1
            continue
        refs = [p for p in meta['random_templates'] if digest(p) not in all_ids]
        if refs:
            clean[q] = dict(meta, random_templates=refs)
            clean[q].pop("similar_templates", None)
    (OUT / 'mmad_clean.json').write_text(json.dumps(clean))
    stats = {name: {k: len(v) for k, v in sub.items()} for name, sub in split.items()}
    stats.update(mmad_total=len(mm), query_overlap=overlap, no_clean_reference=len(mm)-overlap-len(clean),
                 clean_queries=len(clean), split_sha256=sha256((OUT/'split.json').read_bytes()).hexdigest())
    print(stats)
    (OUT / 'audit.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    prepare()
