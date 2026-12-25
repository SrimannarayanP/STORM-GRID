"""Two tiny, synthetic training/validation exercises. No persistent model files."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from test_eval_benchmark import _write_synthetic_storm_nc
from benchmark_eval import run_paired_window_rollout, verify_and_load_model
from config import DomainPatch
from models.surge_unet import RecurrentSurgeUNet
from train import train_checkpointed_surrogate


def smoke(device):
    if device != ('cuda' if torch.cuda.is_available() else 'cpu'):
        raise RuntimeError('Requested device unavailable or CPU run needs CUDA_VISIBLE_DEVICES=""')
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        times = pd.date_range('2024-01-01', periods=50, freq='h')
        for name in ('alpha','beta','gamma'):
            _write_synthetic_storm_nc(root/f'structured_surge_NI_{name}_20240101_box.nc',
                                      times, DomainPatch(name, 20, 86, resolution=16))
        report = dict(scope='synthetic 16x16 pipeline smoke only', torch=torch.__version__, device=device,
                      gpu=torch.cuda.get_device_name() if device == 'cuda' else None, results={})
        splits = []
        for mode in ('direct','residual'):
            run = root / mode
            train_checkpointed_surrogate(epochs=2, batch_size=1, warm_start=False, smoke_test=True,
                                         config_id='D_pinn_pushforward', seed=42, mode=mode,
                                         matched_history=True, tensor_dir=root, output_dir=run)
            manifest = json.loads((run/'train_manifest.json').read_text())
            splits.append(manifest['split_meta'])
            history = pd.read_csv(run/'training_history.csv')
            val = pd.read_csv(run/'validation_history.csv')
            assert (history.steps_ran == 2).all() and manifest['training_windows'] == manifest['validation_windows'] == 2
            assert np.isfinite(history.to_numpy()).all() and np.isfinite(val.to_numpy()).all()
            model = RecurrentSurgeUNet(mode=mode).to(device)
            verify_and_load_model(model, run/'global_surge_unet_smoke.pt', torch.device(device))
            sample = root/manifest['val_files'][0]
            result = run_paired_window_rollout(sample, model, torch.device(device), start_t=36, requested_hrs=2)
            assert len(result['lead_rows']) == 2
            report['results'][mode] = dict(optimizer_steps=int(history.steps_ran.sum()), validation_epochs=len(val),
                                          finite=True, strict_reload=True, inference_hours=len(result['lead_rows']),
                                          pde_loss_last=f'{history.avg_pde_loss.iloc[-1]:.5e}')
        assert splits[0] == splits[1]
        report['matched_splits'] = splits[0]
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=['cpu','cuda'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = smoke(args.device)
    args.out.write_text(json.dumps(result, indent=2))
    print(result)
