"""Train the final ensemble from the original course package, without checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from graph_experts import graph_predictions, route, support
from models import (SemanticRetrieval, blend, fit_mlp, fit_semantic, multi_hot,
                    neighbors, probabilities, ranks, record_f1, targets)

WEIGHTS = {'common_single': ('experts', .10), 'rare_single': ('experts', .65),
           'multiple': ('graph', .25)}
FOLDS = [(8103, 10805), (10805, 16207), (16207, 21609), (21609, 27012)]


def ensemble(x, y, query, vectors):
    mlp = np.zeros((len(query), y.shape[1]), dtype=np.float32)
    for seed in (2026, 2027, 2028):
        mlp += .25 * probabilities(fit_mlp(x, y, seed), query)
    mlp += .25 * neighbors(x, y, query, 1, (64,))[64]
    dense = .5 * mlp
    for half_life in (None, .4):
        average = np.zeros_like(dense)
        for seed in (2026, 2027):
            model = fit_semantic(x, y, vectors, seed, half_life)
            average += probabilities(model, query) / 2
        dense += .5 * average
    search = SemanticRetrieval(x, y).score(query, vectors[0].numpy(), .30, 128, False)
    baseline = .65 * dense + .35 * search
    branches = graph_predictions(x, y, query, vectors)
    groups = route(query, support(x))
    final = blend(baseline, branches, groups, WEIGHTS)
    return dict(v6=baseline, **branches, v10=final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course-dir', required=True, type=Path)
    parser.add_argument('--out', default=Path('output'), type=Path)
    parser.add_argument('--fold', type=int, choices=range(1, 5), help='Validate one forward split')
    args = parser.parse_args()
    root = args.course_dir.resolve()
    if not (root / 'data.py').is_file():
        parser.error('Point --course-dir to the unzipped course directory containing data.py')
    # Use the supplied reader and CSV writer directly. No course files in the repository.
    sys.path.insert(0, str(root))
    from data import load_data, load_name_vectors, write_submission
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    features, labels, test, herbs, symptoms = load_data(root / 'data')
    ids = sorted(labels)
    x = multi_hot(features, ids, len(symptoms))
    y = targets(ids, labels, len(herbs))
    vectors = (load_name_vectors(root / 'features/symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names'),
               load_name_vectors(root / 'features/herb_bge.npz', herbs, 'item_ids', 'herb_names'))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.fold:
        a, b = FOLDS[args.fold - 1]
        branches = ensemble(x[:a], y[:a], x[a:b], vectors)
        report = {k: float(record_f1(v, y[a:b]).mean()) for k, v in branches.items()}
        group = route(x[a:b], support(x[:a]))
        delta = record_f1(branches['v10'], y[a:b]) - record_f1(branches['v6'], y[a:b])
        report['groups'] = {name: {'n': int((group == i).sum()), 'gain': float(delta[group == i].mean())}
                            for i, name in enumerate(WEIGHTS)}
        print(report)
        (args.out / f'fold_{args.fold}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        return
    test_ids = sorted(test)
    query = multi_hot(features, test_ids, len(symptoms))
    top = ranks(ensemble(x, y, query, vectors)['v10'])
    if (top.shape != (len(test_ids), 5) or top.min() < 0 or top.max() >= len(herbs)
            or (np.diff(np.sort(top, axis=1), axis=1) == 0).any()):
        raise ValueError('Invalid recommendations')
    path = args.out / 'submission.csv'
    write_submission(path, dict(zip(test_ids, top.tolist())))
    print(path, len(top), 'rows, SHA-256', hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
