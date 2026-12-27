"""Rebuild Day 20 validation tables from saved logs. No inference or retraining."""
import csv
import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parents[1] / 'models_artifacts'


def read(name):
    """Locate exactly one matching log under an artifact directory."""
    paths = list(ROOT.rglob(name + '.csv'))
    if len(paths) != 1:
        raise ValueError(f'Expected one {name}.csv, found {len(paths)}')
    with paths[0].open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def export(name, rows, fields):
    """Write selected aggregate fields only."""
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fields.split(), extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify(condition, label):
    if not condition:
        raise ValueError(label)


def main():
    models = sorted(read('churn_model_comparison'),
                    key=lambda r: (-float(r['roc_auc']), -float(r['recall'])))
    classical = {r['experiment_id']: r for r in read('classification_comparison')}
    verify(len(models) == 7 and len(classical) == 6, 'Unexpected model inventory')
    verify({r['experiment_id'] for r in models if r['model_name'] != 'ann'} == set(classical),
           'Classical experiment IDs changed')
    for rank, r in enumerate(models, 1):
        tn, fp, fn, tp = [int(r[k]) for k in
                          ('true_negatives', 'false_positives', 'false_negatives', 'true_positives')]
        verify((tn + fp, fn + tp) == (335, 449) and float(r['threshold']) == 0.5, 'Cohort mismatch')
        scores = dict(accuracy=(tn + tp) / 784, recall=tp / (tp + fn), precision=tp / (tp + fp),
                      f1_score=2 * tp / (2 * tp + fp + fn))
        for k, value in scores.items():
            verify(math.isclose(value, float(r[k])), r['model_name'] + ' ' + k)
        if r['model_name'] != 'ann':
            for k in [*scores, 'roc_auc']:
                verify(math.isclose(float(classical[r['experiment_id']][k]), float(r[k])), k)
        r['auc_rank'] = rank
        r['recall_rank'] = 1 + sum(float(v['recall']) > float(r['recall']) for v in models)
    reg = read('regression_comparison')
    for r in reg:
        r['algorithm'] = json.loads(r['parameters']).get('algorithm', 'Unspecified')
    seg = read('segmentation_comparison')
    verify(len(seg) == 18 and sum(r['selected'] == 'True' for r in seg) == 1, 'Cluster inventory')
    for r in seg:
        verify(sum(json.loads(r['cluster_sizes']).values()) == 5224, 'Cluster size mismatch')
    curves = []
    for model, metric, best in [('ann', 'roc_auc', max), ('lstm', 'mae', min),
                                ('autoencoder', 'validation_loss', min)]:
        hist = read(model + '_training_history')
        epoch = int(hist[-1]['best_epoch'])
        verify(epoch == int(best(hist, key=lambda r: float(r[metric]))['epoch']), model)
        for row in hist:
            curves.append(dict(model=model, selected_epoch=epoch, **row))
    export('churn.csv', models, 'auc_rank recall_rank model_name accuracy precision recall f1_score '
           'roc_auc cv_roc_auc_mean cv_roc_auc_std threshold true_negatives false_positives '
           'false_negatives true_positives experiment_id')
    export('clv.csv', reg, 'rank algorithm mae rmse r2 cv_r2_mean cv_r2_std experiment_id')
    export('segments.csv', seg, 'rank algorithm n_clusters silhouette_score davies_bouldin_index '
           'min_cluster_size max_cluster_size selected')
    export('loss.csv', curves, 'model epoch training_loss validation_loss selected_epoch')
    print('Validation metrics reconciled. Epochs:', len(curves))


if __name__ == '__main__':
    main()
