"""Audit the Odisha CSVs and corrected comparison without rerunning the network."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from benchmark_eval import build_valid_ocean_mask, compute_elevation_metrics_cm, compute_sha256
from odisha_audit import ORIGINAL, WEIGHTS
from phase1_phase2_eval import analyze_tidal_phase_and_drift, fit_predict_causal_harmonic_tide


def audit(saved, out):
    file = saved / 'window_metrics_all_162.csv'
    rows = pd.read_csv(file)
    correction = pd.read_csv(out / 'paired_correction.csv')
    keys = ['start_t', 'lead_hr']
    df = rows.merge(correction, on=keys, validate='one_to_one', how='outer')
    assert len(df) == len(rows) == len(correction) == 162*24
    assert set(zip(df.start_t, df.lead_hr)) == {(i, j) for i in range(162) for j in range(1, 25)}
    assert (df.start_t + df.lead_hr == df.t_target).all()
    assert (df.harmonic_eligible == (df.start_t >= 36)).all()
    assert (df.valid_cells == df.valid_ocean_cells).all()
    np.testing.assert_allclose(df.old_rmse_cm, df.model_rmse_cm, atol=1e-10, rtol=0)
    assert np.isfinite(df.corrected_rmse_cm).all()
    manifest = json.loads((saved/'phase1_phase2_manifest.json').read_text())
    assert compute_sha256(WEIGHTS) == manifest['checkpoint_audit']['sha256']
    with xr.open_dataset(ORIGINAL, engine='h5netcdf') as ds:
        t, h, topo = ds.time.values, ds.surge_h.values, ds.topo.values
    assert len(t) == 186 and (np.diff(t)==np.timedelta64(1, 'h')).all()
    for col, idx in [('init_time_utc',df.start_t), ('valid_time_utc',df.t_target)]:
        np.testing.assert_array_equal(pd.to_datetime(df[col], utc=True).dt.tz_localize(None).values, t[idx])
    mask = np.isfinite(topo) & (topo < 0)
    dp, dh, cond = [], [], []
    for st, group in df.groupby('start_t'):
        fit = fit_predict_causal_harmonic_tide(t[:st+1], h[:st+1], t[st+1:st+25], mask)
        assert (group.harmonic_status == fit['status']).all()
        cond.append(fit['cond'])
        for row in group.itertuples():
            ref = h[row.t_target]
            wet, counts = build_valid_ocean_mask(topo, h[st], ref)
            assert counts['valid_ocean_cells'] == row.valid_cells
            assert counts['excluded_total_ocean_cells'] == row.excluded_ocean_cells
            def score(pred):
                return compute_elevation_metrics_cm(pred, ref, wet)['rmse_cm']
            dp.append(abs(score(h[st]) - row.persistence_rmse_cm))
            if fit['pred_h'] is not None:
                dh.append(abs(score(fit['pred_h'][row.lead_hr-1]) - row.harmonic_rmse_cm))
            else:
                assert np.isnan(row.harmonic_rmse_cm)
    assert max(dp) < 1e-7 and max(dh) < 1e-5
    _, analysis = analyze_tidal_phase_and_drift(rows.to_dict('records'))
    common, paired = analysis['common_targets'], analysis['common_paired_targets']
    assert common == list(range(24,163)) and paired == list(range(60,163))
    leads = []
    for lead, group in df.groupby('lead_hr'):
        fixed = group[group.t_target.isin(common)]
        harm = group[group.harmonic_eligible]
        triple = harm[harm.t_target.isin(paired)]
        record = dict(lead_hr=lead, origins=len(group), eligible=len(harm),
                      first_target=int(group.t_target.min()), last_target=int(group.t_target.max()),
                      saved_in_24_185=int(group.t_target.between(24,185).sum()),
                      saved_paired_in_60_185=int(harm.t_target.between(60,185).sum()),
                      fixed=len(fixed), fixed_paired=len(triple),
                      pde_loss_mean=f'{group.pde_residual_mean.mean():.6e}')
        for key, part in (('all',group),('paired',harm),('fixed',fixed),('fixed_paired',triple)):
            for name in ('model','corrected','persistence','harmonic'):
                if name == 'harmonic' and 'paired' not in key:
                    continue
                record[f'{key}_{name}_rmse_cm'] = part[f'{name}_rmse_cm'].mean()
        leads.append(record)
    curve = pd.DataFrame(leads)
    curve.to_csv(out/'coverage_and_rmse.csv', index=False, float_format='%.7f')
    detail = dict(saved_sha256=compute_sha256(file), rows=len(df), paired_rows=len(dh),
                  static_ocean_cells=int(mask.sum()), min_valid=int(df.valid_cells.min()),
                  max_valid=int(df.valid_cells.max()), max_persistence_diff_cm=max(dp),
                  max_refit_harmonic_diff_cm=max(dh), cond_35_hours=cond[35],
                  max_eligible_condition=max(cond[36:]), common_target_indices=[min(common),max(common)],
                  paired_common_target_indices=[min(paired),max(paired)],
                  decreases_at_leads=curve.loc[curve.fixed_model_rmse_cm.diff()<0, 'lead_hr'].tolist(),
                  fixed_model_fit=analysis['fixed_target_fit']['model_rmse'],
                  fixed_linear_only_cm_per_hour=np.polyfit(curve.lead_hr, curve.fixed_model_rmse_cm,1)[0],
                  pde_loss_range=[df.pde_residual_mean.min(),df.pde_residual_mean.max()])
    (out/'row_checks.json').write_text(json.dumps(detail, indent=2, allow_nan=False))
    print(detail)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    audit(args.saved, args.out)
