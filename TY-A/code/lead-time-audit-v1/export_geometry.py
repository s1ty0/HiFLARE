"""Export time coordinates for the frozen TY-A validation windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path.cwd().resolve()
VAL = Path('TY-A/data/known-stars-quarter-v1/kepler/val')
TIME = Path('TY-A/results/first-event-model-v1/prepared/val')
PAIRS = Path('TY-A/results/same-star-onset-v1/run-20261119-134033-qSvAJD')
ALARM = Path('TY-A/results/recent-flux-onset-v1/run-20261119-145235-yuGUbf/alarm-check')
RUNS = Path('TY-A/results/lead-time-audit-v1')


def inside(path):
    resolved = path.resolve(strict=True)
    resolved.relative_to(ROOT)
    return resolved


def digest(path):
    h = hashlib.sha256()
    with inside(path).open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(inside(path).read_text(encoding='utf-8'))


def array(path):
    return np.load(inside(path), mmap_mode='r')


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main(run):
    assert Path(run).name == run and run.startswith('run-')
    base = inside(RUNS.parent) / RUNS.name
    assert base.resolve() == base
    out = base / run
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    report, frozen = read(PAIRS / 'pairs.json'), read(ALARM / 'alarm-check.json')
    assert report['status'] == frozen['status'] == 'PASS'
    assert not report['test_opened'] and not frozen['test_opened']
    checked = {}
    for path in (TIME / 'rows.npy', TIME / 'event.npy', TIME / 'censor.npy',
                 VAL / 'source_row.npy', VAL / 't_start.npy', VAL / 'y48.npy'):
        checked[path.as_posix()] = digest(path)
        assert checked[path.as_posix()] == report['input_sha256'][path.as_posix()]
    groups_path, score_path = PAIRS / 'validation_groups.npz', ALARM / 'alarm-scores.npz'
    group_sha, score_sha = digest(groups_path), digest(score_path)
    assert group_sha == report['pair_sidecar_sha256'][groups_path.name]
    assert score_sha == frozen['evidence_sha256']
    with np.load(inside(groups_path)) as groups, np.load(inside(score_path)) as scores:
        rows, block = scores['rows'], scores['blocks']
        np.testing.assert_array_equal(rows, groups['rows'])
        np.testing.assert_array_equal(block, groups['blocks'])
        star = groups['star']
        np.testing.assert_array_equal(star, scores['star'])
        np.testing.assert_array_equal(array(TIME / 'rows.npy')[rows], rows)
        event, censor = array(TIME / 'event.npy')[rows], array(TIME / 'censor.npy')[rows]
        assert np.all((event >= 0) & (censor >= 0) & ((event == 0) | (censor == 0)))
        seen = array(VAL / 'mask.npy')[rows, -1] == 0
        now = array(VAL / 'wlabel.npy')[rows, -1]
        quiet, active = seen & (now == 0), seen & (now == 1)
        source = array(VAL / 'source_row.npy')[rows]
        start = array(VAL / 't_start.npy')[rows]
        assert np.all(np.diff(rows) > 0) and np.array_equal(start, start.astype(np.int64))
        for horizon in (48, 480):
            label = scores[f'y{horizon}']
            eligible = scores[f'eligible{horizon}']
            assert np.all(eligible <= array(VAL / f'eval_eligible{horizon}.npy')[rows].astype(bool))
            np.testing.assert_array_equal(label[eligible], array(VAL / f'y{horizon}.npy')[rows][eligible])
        near = (event >= 1) & (event <= 48)
        clear_through48 = (event > 48) | (censor >= 48)
        good48 = scores['eligible48'] & (scores['y48'] == 1)
        np.testing.assert_array_equal(groups['quiet_new'], quiet & good48 & near)
        np.testing.assert_array_equal(groups['active_new'], active & good48 & near)
        np.testing.assert_array_equal(groups['continuing'], active & good48 & clear_through48)
    base.mkdir(exist_ok=True)
    out.mkdir()
    target = out / 'window-time.npz'
    with target.open('xb') as stream:
        np.savez_compressed(stream, rows=rows, block=block, star=star, source=source, start=start.astype(np.int64),
                            event=event, censor=censor, quiet_origin=quiet, active_origin=active)
    proof = {'status': 'PASS', 'split': 'val', 'test_opened': False, 'windows': len(rows),
             'source_hashes': checked, 'groups_sha256': group_sha, 'old_scores_sha256': score_sha,
             'window_time_sha256': digest(target)}
    write(out / 'export.json', proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    main(parser.parse_args().run)
