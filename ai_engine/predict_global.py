# predict_global.py


from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import argparse, logging, sys, torch


sys.path.insert(0, str(Path(__file__).resolve().parents[0]))


from config import (
    CHECKPOINTS_DIR, SUBSTEPS_PER_HOUR,
    DEFAULT_SPAN_DEG,
    FORECASTS_DIR,
    GRID_RES,
    IN_CHANNELS,
    MAX_SURGE,
    MAX_VEL,
    NC_COMP,
    STD_ATM_PA,
    DomainPatch,
)
from ingestion.global_catalog import find_event
from ingestion.live_forecast import (
    fetch_active_global_cyclones,
    fetch_live_or_historical_meteo,
    fetch_stofs_initial_ocean_state,
)
from models.surge_dataset import J2000_EPOCH, build_forcing_seq, build_static_geo_np
from models.surge_unet import RecurrentSurgeUNet, load_checkpoint_flexible, resolve_best_checkpoint
from processing.assimilation_pipeline import GribProcessor
from processing.mesh_interpolator import TensorInterpolator


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


def list_active_storms_cli():
    storms = fetch_active_global_cyclones()
    if not storms:
        logging.info("No active global tropical cyclones reported right now (or live network feeds unreachable).")

        return storms

    print(f"\n=== Active Global Tropical Cyclones ({len(storms)} detected) ===")
    print(f"{'ID':<18} {'NAME':<16} {'BASIN':<6} {'LAT':>8} {'LON':>9} {'WIND(kt)':>9} {'MSLP(hPa)':>10}  {'SOURCE'}")
    print("-"*92)
    for st in storms:
        w_str = f"{st.max_wind_kt:.0f}" if st.max_wind_kt is not None else "N/A"
        p_str = f"{st.min_pressure_hpa:.0f}" if st.min_pressure_hpa is not None else "N/A"
        print(f"{st.storm_id:<18} {st.name:<16} {st.basin:<6} {st.lat:>8.2f} {st.lon:>9.2f} {w_str:>9} {p_str:>10}  {st.source}")
    print()

    return storms


def run_global_forecast(
    patch: DomainPatch,
    forecast_hrs: int = 24,
    start_date: str | None = None,
    grib_path: str | Path | None = None,
    synthetic_vmax_ms: float | None = None,
    allow_synthetic_topo: bool = False,
    sub_steps_per_hr: int = SUBSTEPS_PER_HOUR,
    checkpoint_path: Path | None = None,
) -> tuple[Path, Path]:
    """
        Runs an end-to-end 19-channel PINN coastal storm-surge forecast for ANY DomainPatch on Earth & exports:
        1. Geo-referenced NetCDF forecast cube (forecasts/forecast_{patch_id}_{tag}.nc)
        2. 4-horizon surge, current & wind+MSLP diagnostic map (forecasts/forecast_{patch_id}_{tag}.png)
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if sub_steps_per_hr != SUBSTEPS_PER_HOUR:
        raise ValueError('Inference timestep mismatch')
    ckpt = Path(checkpoint_path) if checkpoint_path else resolve_best_checkpoint(CHECKPOINTS_DIR)

    model = RecurrentSurgeUNet(in_channels = IN_CHANNELS, out_channels = 3).to(device)
    ckpt_desc = load_checkpoint_flexible(model, ckpt, device)
    model.eval()

    logging.info(
        f"Global Forecast Target: {patch.patch_id} (center = [{patch.center_lat:.2f}, {patch.center_lon:.2f}], {patch.hemisphere}, "
        f"antimeridian = {patch.crosses_antimeridian}) | Weights: {ckpt_desc}"
    )

    # 1. Static global topo-bathymetry mesh
    interpolator = TensorInterpolator(resolution = patch.resolution, allow_synthetic_topo = allow_synthetic_topo)
    topo_grid = interpolator.get_patch_topo_grid(patch)
    ocean_mask = topo_grid < 0.0

    # 2. Meteorological forcing (wind_u, wind_v, msl)
    if grib_path is not None:
        proc = GribProcessor(grib_path)
        ds_regridded = proc.regrid_to_patch(proc.load_dataset(), patch)
        wu_all = np.nan_to_num(ds_regridded['wind_u'].values, nan = 0.0).astype(np.float32)
        wv_all = np.nan_to_num(ds_regridded['wind_v'].values, nan = 0.0).astype(np.float32)
        msl_all = np.nan_to_num(ds_regridded['msl'].values, nan = STD_ATM_PA).astype(np.float32)
        times_np = ds_regridded['time'].values
        forecast_hrs = min(forecast_hrs, len(times_np) - 1)
        wu_all, wv_all, msl_all, times_np = wu_all[:forecast_hrs + 1], wv_all[:forecast_hrs + 1], msl_all[:forecast_hrs + 1], times_np[:forecast_hrs + 1]
        meteo_src = f"GRIB/NetCDF({Path(grib_path).name})"
    else:
        wu_all, wv_all, msl_all, times_np, meteo_src = fetch_live_or_historical_meteo(
            patch = patch,
            forecast_hrs = forecast_hrs,
            start_date = start_date,
            synthetic_vmax_ms = synthetic_vmax_ms,
        )

    if (forecast_hrs < 1 or len(times_np) != forecast_hrs + 1
            or not np.all(np.diff(times_np) == np.timedelta64(1, 'h'))):
        raise ValueError('Forecast forcing must include contiguous hourly timestamps')

    # 3. Initial ocean state [h0, u0, v0]
    h0, u0, v0, init_src = fetch_stofs_initial_ocean_state(
        patch = patch,
        topo_grid = topo_grid,
        initial_msl_pa = msl_all[0],
        target_time = times_np[0],
        allow_s3_probe = (synthetic_vmax_ms is None),
    )

    logging.info(f"[{patch.patch_id}] Meteo source: {meteo_src} | Ocean init: {init_src} | Rolling out +{forecast_hrs}h...")

    # 4. Autoregressive PINN rollout
    static_geo_np = build_static_geo_np(topo_grid, patch)
    static_geo_t = torch.from_numpy(static_geo_np).unsqueeze(0).to(device)
    p_def_all = (STD_ATM_PA - msl_all).astype(np.float32)
    t_hrs = ((times_np - J2000_EPOCH)/np.timedelta64(1, 'h')).astype(np.float64)

    scale_fluid = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device = device).view(1, 3, 1, 1)
    curr_fluid = torch.from_numpy(np.stack([h0, u0, v0], axis = 0)).unsqueeze(0).float().to(device)
    curr_fluid_scaled = curr_fluid/scale_fluid

    pred_h_list = [h0]
    pred_u_list = [u0]
    pred_v_list = [v0]
    hidden_state = None

    with torch.no_grad():
        for step_h in range(1, forecast_hrs + 1):
            m_t0 = torch.from_numpy(np.stack([wu_all[step_h - 1], wv_all[step_h - 1], p_def_all[step_h - 1]], axis = 0)).unsqueeze(0).to(device)
            m_t1 = torch.from_numpy(np.stack([wu_all[step_h], wv_all[step_h], p_def_all[step_h]], axis = 0)).unsqueeze(0).to(device)

            forcing_seq = build_forcing_seq(static_geo_t, m_t0, m_t1, float(t_hrs[step_h - 1]), sub_steps_per_hr)
            pred_seq_scaled, hidden_state = model(forcing_seq, curr_fluid_scaled, hidden_state = hidden_state, return_hidden = True)
            curr_fluid_scaled = pred_seq_scaled[:, -1]

            fluid_phys = (curr_fluid_scaled*scale_fluid)[0].cpu().numpy()
            pred_h_list.append(fluid_phys[0])
            pred_u_list.append(fluid_phys[1])
            pred_v_list.append(fluid_phys[2])

    pred_h_arr = np.stack(pred_h_list, axis = 0)
    pred_u_arr = np.stack(pred_u_list, axis = 0)
    pred_v_arr = np.stack(pred_v_list, axis = 0)

    # 5. Export NetCDF forecast cube
    lat_1d, lon_1d = patch.grid_1d()
    time_tag = pd.Timestamp(times_np[0]).strftime('%Y%m%dT%H%MZ')
    out_nc = FORECASTS_DIR/f'forecast_{patch.patch_id}_{time_tag}.nc'
    out_png = FORECASTS_DIR/f'forecast_{patch.patch_id}_{time_tag}.png'

    attrs = patch.to_attrs()
    attrs.update({'meteo_source': meteo_src, 'ocean_init_source': init_src, 'checkpoint': ckpt.name})

    forecast_ds = xr.Dataset(
        {
            'topo': (['y', 'x'], topo_grid),
            'surge_h': (['time', 'y', 'x'], pred_h_arr),
            'surge_u': (['time', 'y', 'x'], pred_u_arr),
            'surge_v': (['time', 'y', 'x'], pred_v_arr),
            'wind_u': (['time', 'y', 'x'], wu_all),
            'wind_v': (['time', 'y', 'x'], wv_all),
            'msl': (['time', 'y', 'x'], msl_all),
        },
        coords = {'time': times_np, 'y': (['y'], lat_1d), 'x': (['x'], lon_1d)},
        attrs = attrs
    )
    forecast_ds.to_netcdf(out_nc, engine = 'h5netcdf', encoding = {v: NC_COMP for v in forecast_ds.data_vars})

    # 6. Render diagnostic multi-horizon plot
    horizons = sorted({min(1, forecast_hrs), max(1, forecast_hrs//4), max(1, forecast_hrs//2), forecast_hrs})
    fig, axes = plt.subplots(len(horizons), 3, figsize = (16, 4.0*len(horizons)), constrained_layout = True)
    if len(horizons) == 1:
        axes = axes[None, :]

    extent = [patch.lon_min, patch.lon_max, patch.lat_min, patch.lat_max]
    stride = max(patch.resolution//16, 1)
    qx, qy = np.meshgrid(lon_1d[::stride], lat_1d[::stride])

    for r_idx, h_step in enumerate(horizons):
        h_masked = np.ma.masked_where(~ocean_mask, pred_h_arr[h_step])
        cur_spd = np.ma.masked_where(~ocean_mask, np.hypot(pred_u_arr[h_step], pred_v_arr[h_step]))
        wnd_spd = np.hypot(wu_all[h_step], wv_all[h_step])
        msl_hpa = msl_all[h_step]/100.0

        im0 = axes[r_idx, 0].imshow(h_masked, origin = 'lower', extent = extent, cmap = 'RdYlBu_r')
        axes[r_idx, 0].contour(lon_1d, lat_1d, topo_grid, levels = [0.0], colors = 'black', linewidths = 1.0)
        axes[r_idx, 0].set_title(f"+{h_step}h Surge Height (m) | Peak: {float(np.max(pred_h_arr[h_step])):.2f}m")
        plt.colorbar(im0, ax = axes[r_idx, 0], fraction = 0.046)

        im1 = axes[r_idx, 1].imshow(cur_spd, origin = 'lower', extent = extent, cmap = 'viridis', vmin = 0.0)
        axes[r_idx, 1].quiver(qx, qy, pred_u_arr[h_step, ::stride, ::stride], pred_v_arr[h_step, ::stride, ::stride], color = 'white', alpha = 0.75)
        axes[r_idx, 1].contour(lon_1d, lat_1d, topo_grid, levels = [0.0], colors = 'black', linewidths = 1.0)
        axes[r_idx, 1].set_title(f"+{h_step}h Current Speed (m/s)")
        plt.colorbar(im1, ax = axes[r_idx, 1], fraction = 0.046)

        im2 = axes[r_idx, 2].imshow(wnd_spd, origin = 'lower', extent = extent, cmap = 'plasma', vmin = 0.0)
        axes[r_idx, 2].quiver(qx, qy, wu_all[h_step, ::stride, ::stride], wv_all[h_step, ::stride, ::stride], color = 'white', alpha = 0.7)
        axes[r_idx, 2].contour(lon_1d, lat_1d, topo_grid, levels = [0.0], colors = 'cyan', linewidths = 0.9)
        axes[r_idx, 2].set_title(f"+{h_step}h 10m Wind (m/s) | Min P: {float(np.min(msl_hpa)):.0f} hPa")
        plt.colorbar(im2, ax = axes[r_idx, 2], fraction = 0.046)

    fig.suptitle(f"Global PINN Surge Forecast: {patch.patch_id} ({patch.hemisphere}) | Start {time_tag} | {meteo_src}", fontsize = 13)
    plt.savefig(out_png, dpi = 180)
    plt.close(fig)

    peak_surge = float(np.max(pred_h_arr[:, ocean_mask])) if np.any(ocean_mask) else 0.0
    logging.info(f"Forecast complete -> Peak coastal water level: {peak_surge:.3f}m | NetCDF: {out_nc} | Plot: {out_png}")

    return out_nc, out_png


def main():
    parser = argparse.ArgumentParser(description = "Predict coastal cyclone storm surge anywhere on Earth (live active storms, coordinates, or historical replay).")
    parser.add_argument('--list-active', action = 'store_true', help = "List all currently active tropical cyclones worldwide & exit.")
    parser.add_argument('--storm', type = str, default = None, help = "Active storm name/ID or historical global catalog storm name/event_id.")
    parser.add_argument('--lat', type = float, default = None, help = "Target coastal center latitude (-80 to +80).")
    parser.add_argument('--lon', type = float, default = None, help = "Target coastal center longitude (-180 to +180).")
    parser.add_argument('--patch-id', type = str, default = None, help = "Optional human-readable identifier for custom coordinate patch.")
    parser.add_argument('--span-deg', type = float, default = DEFAULT_SPAN_DEG, help = "Patch angular width/height in degrees (default: 4.0).")
    parser.add_argument('--hours', type = int, default = 24, help = "Forecast horizon in hours (default: 24).")
    parser.add_argument('--date', type = str, default = None, help = "Optional YYYY-MM-DD historical replay start date.")
    parser.add_argument('--grib', type = str, default = None, help = "Optional local GRIB2/NetCDF meteorological forecast file.")
    parser.add_argument('--synthetic-vmax', type = float, default = None, help = "Optional Holland (1980) cyclone peak wind (m/s) for offline/scenario simulation.")
    parser.add_argument('--allow-synthetic-topo', action = 'store_true', help = "Allow analytical shelf bathymetry fallback when running offline without cached DEMs.")

    args = parser.parse_args()

    if args.list_active:
        list_active_storms_cli()

        return

    patch = None
    start_date = args.date

    if args.storm:
        # 1. Check live active cyclones worldwide first
        active_list = fetch_active_global_cyclones() if not start_date else []
        q = args.storm.strip().lower()
        live_hit = next((s for s in active_list if q in s.name.lower() or q == s.storm_id.lower()), None)

        if live_hit:
            patch = live_hit.to_patch(span_deg = args.span_deg)
            logging.info(f"Matched LIVE active cyclone: {live_hit.name} ({live_hit.basin}) at [{live_hit.lat:.2f}, {live_hit.lon:.2f}] via {live_hit.source}")
        else:
            # 2. Fall back to 6-basin historical catalog
            hist_hit = find_event(args.storm)
            if not hist_hit:
                raise ValueError(f"Storm '{args.storm}' not found in live active feeds or global catalog. Pass --lat and --lon directly.")

            patch = hist_hit.patch
            if not start_date:
                start_date = f"{hist_hit.date_str[:4]}-{hist_hit.date_str[4:6]}-{hist_hit.date_str[6:8]}"
            logging.info(f"Matched catalog storm: {hist_hit.event_id} ({hist_hit.basin}) on {start_date}")
    elif args.lat is not None and args.lon is not None:
        patch = DomainPatch.from_coords(lat = args.lat, lon = args.lon, patch_id = args.patch_id, span_deg = args.span_deg, resolution = GRID_RES)
    else:
        parser.error("Provide either --list-active, --storm <name_or_id>, or both --lat <lat> --lon <lon>.")

    run_global_forecast(
        patch = patch,
        forecast_hrs = args.hours,
        start_date = start_date,
        grib_path = args.grib,
        synthetic_vmax_ms = args.synthetic_vmax,
        allow_synthetic_topo = args.allow_synthetic_topo,
    )


if __name__ == '__main__':
    main()
