"""New image-disjoint calibration and test triples, excluding the P1 pool."""
from collections import defaultdict
import json
import random

from .p1_pairs import category, digest
from .prepare import OUT


def prepare():
    rng = random.Random(2026)
    clean = json.loads((OUT/'mmad_clean.json').read_text())
    p1 = json.loads((OUT/'p1_pairs.json').read_text())
    used = {digest(p) for group in p1.values() for triple in group for p in triple}
    groups = defaultdict(lambda: {'yes': [], 'no': []})
    for path, meta in clean.items():
        for q in meta['conversation']:
            if q['type'] == 'Anomaly Detection':
                label = q['Options'][q['Answer']].strip('. ').lower()
                if label in ('yes','no'):
                    groups[category(path)][label].append(path)
                break
    splits = {'cal': [], 'test': []}
    for cat, group in sorted(groups.items()):
        normals = group['no']
        rng.shuffle(normals)
        rng.shuffle(group['yes'])
        candidates = []
        for bad in group['yes']:
            if not normals or len(candidates) == 5:
                break
            if digest(bad) in used:
                continue
            refs = list(clean[bad]['random_templates'])
            rng.shuffle(refs)
            ref = next((r for r in refs if category(r)==cat and digest(r) not in used
                        and digest(r)!=digest(bad)), None)
            if ref is None:
                continue
            while normals:
                normal = normals.pop()
                if digest(normal) not in used and digest(normal) not in {digest(ref),digest(bad)}:
                    candidates.append([normal,bad,ref])
                    used.update(map(digest,candidates[-1]))
                    break
        if len(candidates)>=2:
            n = min(2,len(candidates)//2)
            splits['cal'].extend(candidates[:n])
            splits['test'].extend(candidates[n:])
    seen = set()
    for key, triples in splits.items():
        hashes = [digest(p) for t in triples for p in t]
        assert len(set(hashes))==len(hashes) and not seen.intersection(hashes)
        seen.update(hashes)
        print(key, len(triples),'pairs',len({category(t[1]) for t in triples}),'categories')
    assert all(splits.values())
    (OUT/'p2_pairs.json').write_text(json.dumps(splits, indent=2))


if __name__=='__main__':
    prepare()
