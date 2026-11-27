"""Locate the measurable rise relative to a catalogued TESS onset."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit_pre_rise_brightening import CONTROL_OFFSETS, quiet_control
from audit_tess_pre_rise_brightening import FAST_HALF, MINUTES, minute_curves, sparse_scores
from fit_continued_rise import DURATIONS, EVIDENCE, MODELS, templates, write
from replay_continued_rise_tess import SOURCES, TAIL, bank_scores, observed_bins
from verify_pair import digest, read


MATCHED = EVIDENCE / "tess-pre-rise-104-stars-20261125-v1"
OFFSETS = (-30, -10, 6)
ARMS = (*MODELS[1:], "five_minute_mean")


def measured_minute_shape(curve, origins, bank, common_brightness=False):
    time, flux, quality, cadence, _ = curve
    finite = np.isfinite(time)
    end, flux, quality, cadence = time[finite] + FAST_HALF, flux[finite], quality[finite], cadence[finite]
    assert len(end) and (np.diff(end) > 0).all() and (np.diff(cadence) > 0).all()
    point = np.searchsorted(end, origins, side="right") - 1
    last = point.clip(min=0)
    assert (end[last[point >= 0]] <= origins[point >= 0]).all()
    close = (point >= 0) & ((origins - end[last]) * MINUTES <= 1.1)
    expected = cadence[last, None] + np.arange(-191, 1)
    offset = np.searchsorted(cadence, expected).clip(max=len(cadence) - 1)
    observed = close[:, None] & (cadence[offset] == expected) & quality[offset] & np.isfinite(flux[offset])
    value = np.where(observed, flux[offset], np.nan)
    output = np.full((len(origins), len(MODELS) - 1 + int(common_brightness)), np.nan)
    for i, row in enumerate(value):
        earlier = row[:128]
        good = np.isfinite(earlier)
        if good.sum() < 64:
            continue
        level = np.median(earlier[good])
        noise = 1.4826 * np.median(np.abs(earlier[good] - level))
        if noise <= 1e-8:
            continue
        matched = []
        for n, basis in bank.items():
            actual = row[-2 * n:]
            use = np.isfinite(actual)
            needed = int(np.ceil(0.8 * n))
            if min(use[:n].sum(), use[n:].sum()) < needed:
                continue
            time_index = np.flatnonzero(use).astype(float)
            time_index -= time_index.mean()
            shape = basis[use] - basis[use].mean(axis=0)
            shape -= np.outer(time_index, (time_index @ shape) / (time_index @ time_index))
            shape /= np.linalg.norm(shape, axis=0)
            z = np.clip((actual[use] - level) / noise, -30.0, 30.0)
            matched.append(z @ shape)
        if matched:
            output[i, :len(MODELS) - 1] = np.max(matched, axis=0)
        if common_brightness and np.isfinite(row[-5:]).sum() >= 4:
            output[i, -1] = (np.nanmean(row[-5:]) - level) / noise
    return output


def summarize(values, stars):
    difference = values[:, :, :1] - values[:, :, 1:]
    binary = ((difference > 0.0) + 0.5 * (difference == 0.0)).mean(axis=2)
    group, ids = np.unique(stars, return_inverse=True)
    count = np.bincount(ids)
    sums = np.zeros((len(group), len(OFFSETS), len(ARMS)), dtype=float)
    np.add.at(sums, ids, binary)
    rng = np.random.default_rng(12267)
    draws = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=2000)
    sampled = np.einsum("ij,jkl->ikl", draws, sums) / (draws @ count)[:, None, None]
    summary = {}
    for i, offset in enumerate(OFFSETS):
        actual = binary[:, i].mean(axis=0)
        ref = sampled[:, i, ARMS.index("linear_rise")]
        physical = sampled[:, i, ARMS.index("heating_and_cooling")]
        summary[str(offset)] = {"case_beats_control": dict(zip(ARMS, actual.tolist())),
                                "ranking_ci95_by_star": dict(zip(ARMS, np.quantile(sampled[:, i], [0.025, 0.975], axis=0).T.tolist())),
                                "heating_minus_linear_ci95": np.quantile(physical - ref, [0.025, 0.975]).tolist()}
    return summary


def main(out, sparse, alternate_controls):
    original = MATCHED / "matched-scores.json"
    before = read(MATCHED / "protocol.json")
    proof = read(MATCHED / "report.json")
    tail = read(TAIL / "report.json")
    assert all(r["test_opened"] is False for r in (before, proof, tail))
    assert digest(original) == proof["scores_sha256"] and digest(MATCHED / "protocol.json") == proof["protocol_sha256"]
    tau = float(tail["fixed_tau_bins"])
    assert tau == 4.0
    duration = tuple(2 * n for n in DURATIONS) if sparse else DURATIONS
    bank = {n: templates(n, 2 * tau if sparse else tau)[1] for n in duration}
    source = read(original)
    grouped = defaultdict(list)
    for c in source["scores"]["SAP_FLUX"]:
        if c["split"] == "validation":
            grouped[c["star"], c["sector"]].append(c)
    assert sum(map(len, grouped.values())) == 88
    folder, manifest = SOURCES["evaluation"]
    folder = EVIDENCE / folder
    manifest = folder / manifest
    assert digest(manifest) == before["extended_manifest_sha256"]
    out.mkdir()
    protocol = out / "protocol.json"
    write(protocol, {"status": "LOCKED_BEFORE_COMPARISON", "test_opened": False, "source_sha256": digest(Path(__file__)),
                     "offsets_minutes_from_catalogue_start": OFFSETS, "template_durations_minutes": [2 * n for n in DURATIONS],
                     "matched_cases_sha256": digest(original), "product_manifest_sha256": digest(manifest),
                     "tau_minutes": 2 * tau, "role_order": ["event", "earlier_quiet", "later_quiet"],
                     "observation_mode": "Reproject each template using at least 80% observed minute groups in each half, with no interpolation."
                                         if sparse else "Require complete two-minute bins across each selected template.",
                     "control_choice": "Take the first original candidate distance with complete support at all three times. "
                                       "Use only the exposure mask and catalogue quiet checks. The comparison brightness uses the same background."
                                       if alternate_controls else "Use the originally selected symmetric quiet offsets.",
                     "scope": "Reuse the previously matched 88 external events. "
                              "Require coverage at all three stopping times and retain the same cases for all templates. "
                              "The positive offset is an after-onset detection control."})

    found, values, stars, sectors = [], [], [], []
    audit = {"quiet_exclusion": 0, "incomplete_photometry": 0}
    for product in read(manifest):
        star, sector = product["tic"], product["sector"]
        cases = grouped.get((star, sector), ())
        if not cases:
            continue
        path = (folder / "fits" / product["file"]).resolve(strict=True)
        path.relative_to(folder / "fits")
        curve = minute_curves(path, product)["SAP_FLUX"]
        events = np.asarray(product["events"], dtype=float)[:, (0, 2)]
        for c in cases:
            onset = c["catalogue_onset_tbjd"]
            hit = np.isclose(events[:, 0], onset, rtol=0.0, atol=1e-8)
            assert hit.sum() == 1 and abs((onset - c["case_cutoff_tbjd"]) * MINUTES - 10.0) < 1e-7
            lags = [0.0, *(control["offset_from_case_minutes"] for control in c["controls"])]
            assert lags[1] == -lags[2] < 0
            original_times = onset + (np.asarray(OFFSETS)[:, None] + np.asarray(lags)[None, :]) / MINUTES
            np.testing.assert_allclose(original_times[1, 1:], [control["cutoff_bkjd"] for control in c["controls"]], rtol=0, atol=1e-10)
            choices = [(0.0, -v, v) for v in CONTROL_OFFSETS] if alternate_controls else [lags]
            any_quiet = False
            for relative in choices:
                times = onset + (np.asarray(OFFSETS)[:, None] + np.asarray(relative)[None, :]) / MINUTES
                if not (all(quiet_control(t, events[~hit]) for t in times[:, 0])
                        and all(quiet_control(t, events) for t in times[:, 1:].ravel())):
                    continue
                any_quiet = True
                placed = times.ravel()
                if alternate_controls:
                    evidence = measured_minute_shape(curve, placed, bank, common_brightness=True)
                else:
                    part = measured_minute_shape(curve, placed, bank) if sparse else bank_scores(observed_bins(curve, placed), bank)
                    plain = [sparse_scores(curve, t, 0.8) for t in placed]
                    if any(v is None for v in plain):
                        continue
                    evidence = np.column_stack((part, [v["five_minutes"]["score"] for v in plain]))
                if np.isfinite(evidence).all():
                    break
            else:
                audit["incomplete_photometry" if any_quiet else "quiet_exclusion"] += 1
                continue
            values.append(evidence.reshape(len(OFFSETS), len(lags), len(ARMS)))
            stars.append(star)
            sectors.append(sector)
            found.append(times)
    assert len(values) + sum(audit.values()) == 88
    star_array = np.asarray(stars)
    numbers = np.asarray(values)
    archive = out / "matched-values.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f, stars=star_array, sectors=sectors, values=numbers, times=np.asarray(found))
    write(out / "result.json", {"status": "PASS" if len(values) else "NO_COMMON_COVERAGE", "test_opened": False,
                                "protocol_sha256": digest(protocol), "values_sha256": digest(archive),
                                "held_events": len(values), "held_stars": len(np.unique(star_array)), "excluded": audit,
                                "scores": summarize(numbers, star_array) if len(values) else {}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sparse-minutes", action="store_true")
    parser.add_argument("--alternate-controls", action="store_true")
    args = parser.parse_args()
    if args.alternate_controls and not args.sparse_minutes:
        parser.error("Alternate quiet controls require observed minute groups.")
    dest = args.output.resolve()
    dest.relative_to(EVIDENCE)
    with threadpool_limits(limits=2):
        main(dest, args.sparse_minutes, args.alternate_controls)
