"""Build separate same-category triples (normal, anomalous, reference)."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import random

from .data import read
from .prepare import OUT, sources


def category(path):
    dataset, product, _ = path.split('/', 2)
    return (dataset.replace('DS-MVTec', 'MVTec-AD'), product)


@lru_cache(None)
def digest(path):
    return hashlib.sha256(read(path)).digest()


def prepare():
    rng = random.Random(42)
    split = json.loads((OUT/'split.json').read_text())['train']
    data = sources()
    qa = [data['qa'][i] for i in split['qa']]
    pool = defaultdict(set)
    for e in qa:
        pool[category(e['template_image'])].add(e['template_image'])
    train = []
    for e in qa:
        if not e['mask_path'] or e['type'] != 'Anomaly Detection':
            continue
        bad, ref = e['image'], e['template_image']
        options = sorted(pool[category(bad)])
        rng.shuffle(options)
        normal = next((p for p in options if digest(p) != digest(ref)), None)
        if normal:
            train.append([normal, bad, ref])

    clean = json.loads((OUT/'mmad_clean.json').read_text())
    groups = defaultdict(lambda: {'yes': [], 'no': []})
    for path, meta in clean.items():
        for q in meta['conversation']:
            if q['type'] == 'Anomaly Detection':
                key = q['Options'][q['Answer']].strip('. ').lower()
                if key in ('yes', 'no'):
                    groups[category(path)][key].append(path)
                break
    test = []
    used = set()
    for group in groups.values():
        rng.shuffle(group['yes'])
        rng.shuffle(group['no'])
        count = 0
        for normal, bad in zip(group['no'], group['yes']):
            pair = {digest(normal), digest(bad)}
            if len(pair)!=2 or pair & used:
                continue
            refs = list(clean[bad]['random_templates'])
            rng.shuffle(refs)
            ref = next((r for r in refs if category(r)==category(bad) and digest(r) not in pair), None)
            if ref:
                used.update(pair)
                test.append([normal, bad, ref])
                count += 1
                if count == 2:
                    break
    for group in (train, test):
        assert group
        for triple in group:
            assert len(set(map(digest, triple))) == 3, triple
            assert len(set(map(category, triple))) == 1, triple
    assert not ({digest(p) for t in train for p in t} & {digest(p) for t in test for p in t})
    print('train',len(train),'test',len(test),'categories',len({category(t[0]) for t in test}))
    (OUT/'p1_pairs.json').write_text(json.dumps(dict(train=train, test=test), indent=2))


if __name__ == '__main__':
    prepare()
