"""Offline regression tests for the retained Odisha and source-audit workflows."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_eval import CheckpointCompatibilityError, run_paired_window_rollout, verify_and_load_model, aggregate_storm_equal_summary
from config import DomainPatch, DT_SECONDS, MAX_SURGE, SUBSTEPS_PER_HOUR
from ingestion.batch_orchestrator import _select_stofs_field_files, _read_companions
from ingestion.verify_bob_pilot_sources import list_fields
from models.harmonics import fit_history, hourly_tide, origin_coefficients
from models.surge_dataset import HydroDataset, build_forcing_seq
from models.surge_unet import checkpoint_payload, RecurrentSurgeUNet
from phase1_phase2_eval import analyze_tidal_phase_and_drift, fit_predict_causal_harmonic_tide
from processing import mesh_interpolator as mesh
from storm_experiments import preflight
from train import AutoregressivePINNLoss
from test_eval_benchmark import _write_synthetic_storm_nc


class TestResidual(TestCase):
    def test_origin_fit_and_microsteps_never_use_future(self):
        hours = np.arange(65.)
        signal = lambda t: .31 + .6*np.sin(t*2*np.pi/12.4206012) - .2*np.cos(t*2*np.pi/25.8193417)
        h = signal(hours)[:,None,None]
        topo = -np.ones((1,1))
        with self.assertRaisesRegex(ValueError, 'INSUFFICIENT'):
            origin_coefficients(hours,h,topo,35)
        beta = origin_coefficients(hours,h,topo,36)
        h[37:] = 34
        torch.testing.assert_close(beta,origin_coefficients(hours,h,topo,36))
        for hour in [0, 11, 23]:
            tide = hourly_tide(beta[None],hour)
            expected = signal(36+hour+np.arange(1,13)/12)
            np.testing.assert_allclose(tide.flatten().numpy()*MAX_SURGE,expected,atol=2e-6)
        h[3] = np.nan
        self.assertEqual(fit_history(hours,h,topo<0)[0]['status'], 'SKIPPED_INVALID_HISTORY')
        times = pd.date_range('2024-01-01', periods=len(hours), freq='h')
        with self.assertRaisesRegex(ValueError, 'follow'):
            fit_predict_causal_harmonic_tide(times[:37],h[:37],times[36:],topo<0)
        with self.assertRaisesRegex(ValueError, 'hourly'):
            fit_history(hours*2,h,topo<0)

    @torch.no_grad()
    def test_zero_correction_feedback_and_velocity(self):
        model = RecurrentSurgeUNet(mode='residual').eval()
        model.final_conv.weight.zero_()
        model.final_conv.bias.zero_()
        forces = torch.zeros(1,12,16,16,16)
        forces[:,:,0] = -1
        forces[:,:,0,:2] = 1
        init = torch.full((1,3,16,16),.12)
        baseline = torch.linspace(-.1,.09,12).view(1,12,1,1,1).expand(1,12,1,16,16)
        inputs = []
        handle = model.down1.register_forward_pre_hook(lambda mod,args: inputs.append(args[0][:,-3:].clone()))
        out = model(forces,init,tide_scaled=baseline)
        handle.remove()
        torch.testing.assert_close(out[:,:,:1,2:], baseline[:,:,:,2:])
        torch.testing.assert_close(out[:,:,1:,2:],init[:,None,1:,2:].expand(-1,12,-1,-1,-1))
        self.assertEqual(out[:,:,:,:2].count_nonzero(), 0)
        torch.testing.assert_close(torch.stack(inputs[1:],1),out[:,:-1])
        with self.assertRaises(ValueError):
            model(forces,init)
        model.final_conv.bias[0] = torch.atanh(torch.tensor(.01))
        actual = model(forces,init,tide_scaled=baseline)
        torch.testing.assert_close(actual[:,:,:1,2:],baseline[:,:,:,2:]+.01)

    def test_checkpoint_mode_and_step(self):
        device = torch.device('cpu')
        residual = RecurrentSurgeUNet(mode='residual')
        direct = RecurrentSurgeUNet()
        self.assertEqual(DT_SECONDS, 300)
        self.assertEqual(DT_SECONDS*SUBSTEPS_PER_HOUR,3600)
        self.assertEqual(AutoregressivePINNLoss().dt, DT_SECONDS)
        with self.assertRaises(ValueError):
            hourly_tide(torch.zeros(1,9,2,2),0,90)
        for payload, model in ((checkpoint_payload(direct), residual),
                               (checkpoint_payload(residual),direct),
                               (direct.state_dict(),residual)):
            with mock.patch('torch.load',return_value=payload), self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(model, Path(__file__), device, True)
        for key in ['dt_seconds','substeps','scales']:
            payload = checkpoint_payload(residual)
            payload['spec'][key] = 40
            with mock.patch('torch.load',return_value=payload), self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(residual, Path(__file__), device)

    def test_adapted_first_layer_at_reference_longitude(self):
        torch.manual_seed(42)
        old = RecurrentSurgeUNet(in_channels=14)
        new = RecurrentSurgeUNet()
        with TemporaryDirectory() as d:
            path = Path(d)/'test.pt'
            torch.save(old.state_dict(),path)
            verify_and_load_model(new,path,torch.device('cpu'),True)
        weights = new.down1.conv[0].weight
        self.assertEqual(weights[:,3:8].count_nonzero(),0)
        self.assertEqual(weights[:,3:8].numel(),2880)
        torch.testing.assert_close(new.final_conv.weight[0],old.final_conv.weight[0]*10/12)
        torch.testing.assert_close(new.final_conv.weight[1:],old.final_conv.weight[1:])
        geo = torch.zeros(1,5,16,16)
        geo[:,0] = -120
        met = torch.ones(1,3,16,16)*10
        fluid = torch.rand(1,3,16,16)
        geo[:,4] = 1
        base = build_forcing_seq(geo,met,met,122.)[:,0]
        geo[:,3] = np.sin(np.deg2rad(86.))
        geo[:,4] = np.cos(np.deg2rad(86.))
        now = build_forcing_seq(geo,met,met,122.)[:,0]
        before = torch.cat([base[:,:1]*2,base[:,1:3]*1.7,base[:,8:],fluid[:,:1]*1.2,fluid[:,1:]],1)
        after = torch.cat([now,fluid],1)
        torch.testing.assert_close(old.down1.conv[0](before),new.down1.conv[0](after),atol=2e-6,rtol=1e-5)

    def test_matched_dataset_and_evaluation(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'structured_surge_NI_fake_20240401_box.nc'
            times = pd.date_range('2024-04-01',periods=50,freq='h')
            _write_synthetic_storm_nc(path,times,DomainPatch('box',18,86,resolution=16))
            direct = HydroDataset(d,matched_history=True)
            residual = HydroDataset(d,residual=True)
            self.assertEqual(direct.samples,residual.samples)
            self.assertEqual([i for _, i in direct.samples],[36,37])
            for a,b in zip(direct[0],residual[0]):
                torch.testing.assert_close(a,b)
            model = RecurrentSurgeUNet(mode='residual')
            with torch.no_grad():
                model.final_conv.weight.zero_()
                model.final_conv.bias.zero_()
            args = (path,model,torch.device('cpu'))
            with self.assertRaisesRegex(ValueError,'INSUFFICIENT'):
                run_paired_window_rollout(*args,start_t=35,requested_hrs=2)
            with self.assertRaisesRegex(ValueError,'timestep'):
                run_paired_window_rollout(*args,start_t=36,requested_hrs=2,sub_steps_per_hr=90)
            result = run_paired_window_rollout(*args,start_t=36,requested_hrs=2)
            self.assertLess(max(row['model_rmse_cm'] for row in result['lead_rows']),1e-4)
            rows = result['lead_rows']
            for row in rows:
                row['is_shortened_rollout'] = True
            partial = dict(rows[0],start_t=37)
            summaries, _ = aggregate_storm_equal_summary(rows+[partial],primary_horizon=2,summary_horizons=(1,2))
            self.assertEqual([r['n_windows'] for r in summaries], [1,1])
            plan = preflight(Path(d), Path(d)/'outputs')
            self.assertTrue(plan['blockers'])
            self.assertEqual(len(set(r['output'] for r in plan['runs'])),8)
            self.assertFalse(plan['warm_start'])

    def test_fixed_target_intersection(self):
        rows = [dict(start_t=i,lead_hr=j,t_target=i+j,model_rmse_cm=i+j,model_mae_cm=i+j,
                     persistence_rmse_cm=i,harmonic_rmse_cm=j,harmonic_eligible=i>=2,
                     model_bias_cm=0, origin_tidal_phase_deg=0,target_tidal_phase_deg=0,
                     origin_tidal_quadrant='Q',target_tidal_quadrant='Q',target_tidal_bin8=0)
                for i in range(8) for j in range(1,4)]
        _, analysis = analyze_tidal_phase_and_drift(rows)
        self.assertEqual(analysis['common_targets'],list(range(3,9)))
        self.assertEqual(analysis['common_paired_targets'],list(range(5,9)))
        self.assertEqual([r['model_rmse_cm'] for r in analysis['fixed_target_curve']], [5.5]*3)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            analyze_tidal_phase_and_drift(rows+[rows[0]])


class TestSources(TestCase):
    def test_mesh_affine_field_and_missing_nodes(self):
        patch = DomainPatch('analytic', 20, 86, span_deg=2., resolution=16)
        x, y = np.meshgrid(np.linspace(87.1, 84.9, 11), np.linspace(21.1, 18.9, 9))
        def affine(lon, lat):
            return .5*(lon-86) - .25*(lat-20) + np.arange(2)[:, None]
        h = affine(x.ravel(), y.ravel())
        raw = xr.Dataset({k: (('time', 'node'), a) for k, a in
                          [('zeta', h), ('u-vel', 2*h), ('v-vel', -h)]},
                         coords={'time': pd.date_range('2024-01-01', periods=2, freq='h'),
                                 'x': ('node', x.ravel()), 'y': ('node', y.ravel())},
                         attrs=patch.to_attrs())
        grid = mesh.TensorInterpolator(16)
        with TemporaryDirectory() as d, mock.patch.object(mesh, 'PROCESSED_DIR', Path(d)), \
                mock.patch.object(grid, 'get_patch_topo_grid', return_value=np.full((16, 16), -10.)):
            path, out = Path(d)/'mesh.nc', Path(d)/'cube.nc'
            def build():
                raw.to_netcdf(path, engine='h5netcdf')
                grid.interpolate_file(path, out, 'analytic')
            build()
            with xr.open_dataset(out, engine='h5netcdf') as ds:
                gx, gy = patch.meshgrid()
                expected = affine(gx.ravel(), gy.ravel()).reshape(2, 16, 16)
                for name, field in [('surge_h', expected), ('surge_u', 2*expected), ('surge_v', -expected)]:
                    np.testing.assert_allclose(ds[name], field, atol=1e-5)
                self.assertEqual(ds.attrs['nearest_ocean_cells'], 0)
                self.assertFalse(ds.attrs['velocity_is_synthetic_fallback'])
            raw.zeta.attrs['units'] = 'cm'
            with self.assertRaisesRegex(ValueError, 'units'):
                build()
            raw.zeta.attrs['units'] = 'm'
            raw.zeta.values[1, 44] = np.nan
            with self.assertRaisesRegex(ValueError, 'Missing/dry'):
                build()

    def test_velocity_causality(self):
        patch = DomainPatch('p',20,86,resolution=16)
        h = np.random.default_rng(1).normal(0,.05,(8,16,16))
        synth = lambda: mesh.synthesize_global_velocities(h, np.full((16,16),-20.), h*0,h*0,h*0+101325,patch)
        u,v = synth()
        h[4:] += 1
        for before, after in zip((u,v),synth()):
            np.testing.assert_array_equal(before[:4], after[:4])

    def test_reversed_axes_exact_time_hpa_missing_coverage(self):
        patch = DomainPatch('p',20,86,resolution=16)
        x,y = np.arange(89.,82.,-1),np.arange(23.,16.,-1)
        t = pd.date_range('2024-05-01',periods=4,freq='h').values
        f = 2*x[None,:,None]-3*y[None,None,:]+np.arange(4)[:,None,None]
        ds = xr.Dataset({k:(('time','lon','lat'),v) for k,v in
                         [('wind_u',f),('wind_v',-f),('msl',900+f)]},coords=dict(time=t,lon=x,lat=y))
        ds.msl.attrs['units']='hPa'
        with TemporaryDirectory() as d, mock.patch.object(mesh,'PROCESSED_DIR',Path(d)):
            path = Path(d)/'meteo_case.nc'
            ds.to_netcdf(path, engine='h5netcdf')
            load = mesh.TensorInterpolator(16)._load_meteo_forcing_with_provenance
            u,v,p,info = load('case',patch,2,t[1:3])
            gx,gy = patch.meshgrid()
            wanted = 2*gx-3*gy+1
            np.testing.assert_allclose(u[0], wanted,atol=2e-5)
            np.testing.assert_allclose(v[1], -wanted-1,atol=2e-5)
            np.testing.assert_allclose(p[0],(900+wanted)*100,atol=.02)
            self.assertFalse(info['msl_is_fallback_constant'])
            with self.assertRaisesRegex(ValueError,'timestamps'):
                load('case',patch,4,t+np.timedelta64(1,'h'))
            with self.assertRaisesRegex(ValueError,'outside'):
                load('case', DomainPatch('off',22,86,resolution=16),2,t[1:3])
            ds.wind_v.values[1,2,3] = np.nan
            ds.to_netcdf(path,engine='h5netcdf')
            with self.assertRaisesRegex(ValueError,'Nonfinite'):
                load('case',patch,2,t[1:3])
            _,_,p,info = load('absent',patch,4,t)
            self.assertTrue(info['msl_is_fallback_constant'] and info['wind_is_zero_fallback'])
            self.assertTrue((p==101325).all())

    def test_paged_inventory_and_cycle_selection(self):
        def page(last):
            response = mock.Mock(status_code=200)
            item = '<Contents><Key>test/abc.fields.cwl.nc</Key><Size>100</Size></Contents>'
            body = item if last else '<NextContinuationToken>next</NextContinuationToken>'
            response.content = ('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                                '<Prefix>test/</Prefix><IsTruncated>'+str(not last).lower()+
                                '</IsTruncated>'+' '*300+body+'</ListBucketResult>').encode()
            return response
        with mock.patch('ingestion.verify_bob_pilot_sources.requests.get',side_effect=[page(False),page(True)]):
            self.assertEqual(list_fields('test/',1)['fields'][0]['bytes'],100)
        keys = ['a.t00z.fields.cwl.nc','a.t06z.fields.cwl.vel.nc','a.t00z.fields.htp.nc',
                'a.t00z.fields.cwl.vel.nowcast.nc','a.t00z.fields.cwl.vel.forecast.nc']
        chosen = _select_stofs_field_files(keys)
        self.assertIsNone(chosen['vel'])
        self.assertEqual(chosen['htp'],keys[2])
        self.assertEqual(chosen['forecast'],keys[-1])

    def test_companion_times_and_nodes(self):
        patch = DomainPatch('p',20,86,resolution=16)
        t = pd.date_range('2024-01-01',periods=4,freq='h').values
        x,y = np.arange(84.,88.), np.arange(18.,22.)
        ds = xr.Dataset({'zeta':(('time','node'), np.ones((4,4)),{'units':'m'}),
                         'x':('node',x,{'units':'degrees_east'}),'y':('node',y,{'units':'degrees_north'})},
                        coords={'time':t})
        with TemporaryDirectory() as d:
            files = [Path(d)/f'{i}.nc' for i in [0,1]]
            for f,sl in zip(files,[slice(0,1),slice(1,None)]):
                ds.isel(time=sl).to_netcdf(f,engine='h5netcdf')
            fs = mock.Mock()
            fs.open = open
            args = (('zeta',), t, np.arange(4), patch, x, y)
            self.assertEqual(_read_companions(fs,files,*args)[0].shape,(4,4))
            with self.assertRaisesRegex(ValueError,'time mismatch'):
                _read_companions(fs,files[::-1],*args)
            with self.assertRaisesRegex(ValueError,'mesh mismatch'):
                _read_companions(fs,files,*args[:-1],y[::-1])

    def test_archive_extension_reuses_first_two_hours(self):
        from ingestion import bob_sample
        from contextlib import nullcontext
        times = pd.date_range('2024-01-01', periods=3, freq='h').values
        fields = ('zeta','u-vel','v-vel','wind_u','wind_v','msl')
        data = {k:(('time','node'), np.ones((2,3)), {'units':'m' if k == 'zeta' else 'm s-1'}) for k in fields}
        sample = xr.Dataset(data, coords={'node':[0,1,2], 'time':times[:2], 'x':('node',[84,85,86]),
                                         'y':('node',[18,19,20])},
                            attrs={'cycle_utc':'2024-01-01T00Z','date_str':'20240101','event_id':'x'})
        future = sample.isel(time=[0]*8).assign_coords(time=times[0]+np.arange(-5,3).astype('timedelta64[h]'))
        future.zeta.values[-1] = 3
        item = dict(file='x.nc', keys={k:k for k in bob_sample.FIELDS}, gfs=[{},{}])
        header = dict(cycle='20240101T00Z',event_id='x',fields={
            k:dict(hourly=True,count=8,variables=fields) for k in bob_sample.FIELDS})
        weather = {k:np.ones(3) for k in fields[3:]}
        with TemporaryDirectory() as d, mock.patch.object(bob_sample,'open_field',side_effect=lambda *_:nullcontext(future)), \
                mock.patch.object(bob_sample,'weather_ranges',return_value={}), \
                mock.patch.object(bob_sample,'weather',return_value=(weather,{})) as read:
            entry = bob_sample.extend(None,None,header,sample,item,Path(d),2)
            self.assertEqual(read.call_count,1)
            self.assertEqual(len(entry['gfs']),3)
            with xr.open_dataset(Path(d)/'x.nc',engine='h5netcdf') as ds:
                np.testing.assert_array_equal(ds.zeta[:,0].values,[1,1,3])
                np.testing.assert_array_equal(ds.time.values,times)
