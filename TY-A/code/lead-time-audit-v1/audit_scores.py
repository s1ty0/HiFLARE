"""Compare frozen activity scores by confirmed onset time and physical event ID."""

import argparse
from pathlib import Path

import numpy as np

from export_geometry import ALARM, ROOT, RUNS, digest, inside, read, write


PILOT = Path('TY-A/results/tau-forecast-pilot-v1/run-20261118-220848/final')
RATIO = Path('TY-A/results/tau-forecast-ratio-v1/run-20261119-122556-lLdcLB/final')
BANDS = ((1, 12), (13, 48), (49, 96), (97, 480))
SEED = 42133


def frozen_arms():
    control, ratio, old = read(PILOT / 'comparison.json'), read(RATIO / 'comparison.json'), read(ALARM / 'final/alarm-check.json')
    assert control['status'] == 'COMPLETE' and ratio['status'] == old['status'] == 'PASS'
    assert not ratio['test_opened'] and not old['test_opened']
    assert all(not arm['test_opened'] for arm in control['arms'].values())
    models = {'t2_129': (ALARM / 'final/alarm-scores.npz', old['scores']['t2']['calibration']['heads'])}
    models.update({name: (PILOT / name / 'selected_predictions.npz', arm['calibration_budget'])
                   for name, arm in control['arms'].items()})
    models['relative_tau'] = (RATIO / 'relative_tau/selected_predictions.npz',
                              ratio['scores']['relative_tau']['calibration_at_1_percent_cap'])
    return models


def event_ids(info, keep):
    return np.column_stack((info['source'][keep], (info['start'] + 511 + info['event'])[keep]))


def rate_interval(stars, hits_a, size_a, hits_b, size_b, seed=SEED):
    uniq, group = np.unique(stars, return_inverse=True)
    matrix = np.zeros((len(uniq), 4), dtype=np.int64)
    np.add.at(matrix, group, np.column_stack((hits_a, size_a, hits_b, size_b)))
    weights = np.random.default_rng(seed).multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=2000)
    sim = weights.astype(float) @ matrix
    good = (sim[:, [1, 3]] > 0).all(axis=1)
    values = sim[good, 2] / sim[good, 3] - sim[good, 0] / sim[good, 1]
    return np.quantile(values, (0.025, 0.975)).tolist()


def unique_events(info, use, alarm):
    keys, position = np.unique(event_ids(info, use), axis=0, return_inverse=True)
    success = np.bincount(position[alarm[use]], minlength=len(keys)) > 0
    return {'events': len(keys), 'hit_events': int(success.sum()), 'mean_windows_per_event': int(use.sum()) / len(keys)}


def one_window(info, use, lo, hi):
    """Choose the lead nearest the middle of the band, preferring the smaller lead."""
    rows = np.flatnonzero(use)
    ids = event_ids(info, use)
    lead = info['event'][rows]
    proximity = np.abs(2 * lead - lo - hi)
    order = np.lexsort((rows, lead, proximity))
    return {tuple(ids[i]): int(rows[i]) for i in order[::-1]}


def shared_event_comparison(info, alarm, near, later):
    early = one_window(info, near, 1, 12)
    late = one_window(info, later, 13, 48)
    both = sorted(early.keys() & late.keys())
    early_rows = np.array([early[k] for k in both], dtype=int)
    late_rows = np.array([late[k] for k in both], dtype=int)
    assert np.array_equal(info['star'][early_rows], info['star'][late_rows])
    a, b = alarm[early_rows], alarm[late_rows]
    every = np.ones(len(both), dtype=bool)
    result = {'events': len(both), 'early_hit': int(a.sum()), 'later_hit': int(b.sum())}
    if len(both):
        result['ci95_later_minus_early'] = rate_interval(info['star'][early_rows], a, every, b, every)
    return result


def head_summary(info, labels, eligible, score, horizon, frozen):
    assert np.isfinite(score).all()
    scope = (info['block'] == 1) & eligible
    positive = scope & (labels == 1)
    negative = scope & (labels == 0)
    assert np.array_equal(scope, positive | negative)
    alarm = score.astype(float) >= frozen['threshold']
    assert int((positive & alarm).sum()) == frozen['tp'] and int((negative & alarm).sum()) == frozen['fp']
    assert positive.sum() == frozen['positive'] and negative.sum() == frozen['negative']
    event, censor = info['event'], info['censor']
    confirmed = (event >= 1) & (event <= horizon)
    clear = (event > horizon) | (censor >= horizon)
    past_active = info['active_origin']
    quiet = info['quiet_origin']
    groups = {f'new_{lo}_{hi}': positive & quiet & (event >= lo) & (event <= hi)
              for lo, hi in BANDS if hi <= horizon}
    known_new = list(groups)
    groups.update({'active_and_new': positive & past_active & confirmed,
                   'only_continuing': positive & past_active & clear,
                   'active_unresolved': positive & past_active & ~confirmed & ~clear})
    claimed = np.stack(list(groups.values())).sum(axis=0)
    assert np.all(claimed <= 1)
    groups['other_unresolved'] = positive & (claimed == 0)
    tallies = {}
    for name, keep in groups.items():
        count, hits = int(keep.sum()), int((alarm & keep).sum())
        values = {'positive_windows': count, 'hit_windows': hits, 'recall': hits / count if count else None}
        if name in known_new and count:
            values['by_event'] = unique_events(info, keep, alarm)
        tallies[name] = values
    assert sum(g['positive_windows'] for g in tallies.values()) == frozen['positive']
    assert sum(g['hit_windows'] for g in tallies.values()) == frozen['tp']
    early, later = groups['new_1_12'], groups['new_13_48']
    comparable = early | later
    assert early.any() and later.any()
    later_diff = rate_interval(info['star'][comparable], alarm[comparable] & early[comparable], early[comparable],
                               alarm[comparable] & later[comparable], later[comparable])
    return {'frozen_budget': {k: frozen[k] for k in ('threshold', 'tp', 'fp', 'positive', 'negative', 'ap')},
            'positive_groups': tallies, 'negative_with_confirmed_no_new_through_horizon': int((negative & clear).sum()),
            'ci95_window_recall_later_minus_early': later_diff,
            'same_event_one_window_per_band': shared_event_comparison(info, alarm, early, later)}


def main(run):
    run = inside(run)
    run.relative_to(ROOT / RUNS)
    proof = read(run / 'export.json')
    assert proof['status'] == 'PASS' and proof['split'] == 'val' and not proof['test_opened']
    geometry = run / 'window-time.npz'
    assert digest(geometry) == proof['window_time_sha256']
    with np.load(geometry) as f:
        info = dict(f)
    assert proof['windows'] == len(info['rows'])
    reports = {'status': 'PASS', 'split': 'val', 'test_opened': False, 'bands': BANDS,
               'window_time_sha256': proof['window_time_sha256'], 'source_sha256': digest(Path(__file__)), 'models': {}}
    fixed = None
    fields = ('y48', 'y480', 'eligible48', 'eligible480')
    for name, (path, thresholds) in frozen_arms().items():
        measured = digest(path)
        with np.load(inside(path)) as data:
            np.testing.assert_array_equal(data['rows'], info['rows'])
            np.testing.assert_array_equal(data['blocks'], info['block'])
            if fixed is None:
                assert measured == proof['old_scores_sha256']
                fixed = {field: data[field] for field in fields}
            for field in fields:
                np.testing.assert_array_equal(data[field], fixed[field])
            reports['models'][name] = {'prediction_sha256': measured, 'heads': {
                str(h): head_summary(info, fixed[f'y{h}'], fixed[f'eligible{h}'], data[f'p{h}'], h, thresholds[str(h)])
                for h in (48, 480)
            }}
    old = reports['models']['t2_129']['heads']['48']['positive_groups']
    assert old['new_1_12']['positive_windows'] == 1704 and old['new_1_12']['hit_windows'] == 89
    write(run / 'lead-audit.json', reports)
    print('PASS: frozen scores, subgroup counts, and unique event IDs checked.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    main(parser.parse_args().run)
