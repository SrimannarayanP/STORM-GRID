"""Preflight verifier and isolated-subprocess orchestrator for Phase 3/4 matched 2x2 GPU training."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import CHECKPOINTS_DIR, DT_SECONDS
from ingestion.global_catalog import split_by_canonical_storm_id
from models.harmonics import MIN_HISTORY_HOURS
from train import EXPERIMENT_CONFIGS, validate_strict_cyclone_training_files


logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")

ARM_ORDER = (
    'A_data_no_rollout',
    'B_pinn_no_rollout',
    'C_data_pushforward',
    'D_pinn_pushforward',
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build_preflight(
    tensor_dir: Path,
    ckpt_root: Path,
    epochs: int = 15,
    batch_size: int = 2,
    seed: int = 42,
    allow_existing: bool = False,
) -> dict:
    """Validates strict cyclone tensors, canonical split, and builds frozen 2x2 preflight manifest."""
    files = sorted(Path(tensor_dir).glob('structured_surge_*.nc'))
    blockers = validate_strict_cyclone_training_files(files)
    try:
        train_files, val_files, test_files, split_meta = split_by_canonical_storm_id(files)
        if not train_files or not val_files or not test_files:
            blockers.append('Require disjoint non-empty canonical train, val, and test splits')
    except ValueError as exc:
        split_meta = None
        blockers.append(str(exc))

    runs = []
    for arm in ARM_ORDER:
        leaf_dir = Path(ckpt_root) / arm
        if leaf_dir.exists() and not allow_existing:
            blockers.append(f"Arm output directory already exists: {leaf_dir}")
        runs.append({
            'arm_id': arm,
            'mode': 'direct',
            'pde_weight': EXPERIMENT_CONFIGS[arm]['pde_weight'],
            'enable_pushforward': EXPERIMENT_CONFIGS[arm]['enable_pushforward'],
            'output_dir': str(leaf_dir),
        })

    return {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'tensor_dir': str(tensor_dir),
        'ckpt_root': str(ckpt_root),
        'epochs': int(epochs),
        'batch_size': int(batch_size),
        'seed': int(seed),
        'dt_seconds': float(DT_SECONDS),
        'first_origin': int(MIN_HISTORY_HOURS),
        'horizon_hours': 12,
        'warm_start': False,
        'matched_history': True,
        'tensor_sha256': {p.name: _sha256_file(p) for p in files},
        'split_meta': split_meta,
        'blockers': blockers,
        'runs': runs,
    }


def _is_completed_arm(leaf_dir: Path, plan: dict, arm: str) -> bool:
    """Checks whether an existing arm directory finished cleanly with matching inputs and split."""
    req = (
        leaf_dir / 'train_manifest.json',
        leaf_dir / 'global_surge_unet_best.pt',
        leaf_dir / 'validation_history.csv',
        leaf_dir / 'training_history.csv',
    )
    if not all(p.is_file() for p in req):
        return False
    man = json.loads((leaf_dir / 'train_manifest.json').read_text())
    return (
        man.get('tensor_sha256') == plan['tensor_sha256']
        and man.get('split_meta') == plan['split_meta']
        and man.get('config', {}).get('config_id') == arm
        and man.get('epochs') == plan['epochs']
        and man.get('seed') == plan['seed']
        and man.get('checkpoint_sha256', {}).get('global_surge_unet_best.pt') == _sha256_file(leaf_dir / 'global_surge_unet_best.pt')
    )


def run_2x2_training(
    tensor_dir: Path,
    ckpt_root: Path,
    epochs: int = 15,
    batch_size: int = 2,
    seed: int = 42,
    resume: bool = True,
) -> dict:
    """Executes A, B, C, D training arms in isolated subprocesses with integrity checks and safe resume."""
    repo_root = Path(__file__).resolve().parents[1]
    train_script = repo_root / 'ai_engine' / 'train.py'
    ckpt_root = Path(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    plan = build_preflight(tensor_dir=tensor_dir, ckpt_root=ckpt_root, epochs=epochs, batch_size=batch_size, seed=seed, allow_existing=resume)
    preflight_path = ckpt_root / 'preflight_manifest.json'
    if preflight_path.exists() and resume:
        prev_plan = json.loads(preflight_path.read_text())
        for k in ('tensor_sha256', 'split_meta', 'epochs', 'batch_size', 'seed', 'dt_seconds', 'warm_start', 'matched_history'):
            if prev_plan.get(k) != plan.get(k):
                raise RuntimeError(f"Saved preflight_manifest.json field '{k}' does not match current inputs")
    else:
        preflight_path.write_text(json.dumps(plan, indent=2))
    if plan['blockers']:
        raise RuntimeError(f"Preflight blocked: {plan['blockers']}")

    ds_manifest_src = Path(tensor_dir) / 'dataset_manifest.json'
    if ds_manifest_src.exists():
        shutil.copy2(ds_manifest_src, ckpt_root / 'dataset_manifest.json')

    env = dict(os.environ)
    env.setdefault('MPLCONFIGDIR', '/tmp/stormplot')
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    arm_summaries = {}
    for run in plan['runs']:
        arm = run['arm_id']
        leaf_dir = Path(run['output_dir'])

        # Re-verify immutable input hashes & canonical split before every arm
        cur_files = sorted(Path(tensor_dir).glob('structured_surge_*.nc'))
        cur_hashes = {p.name: _sha256_file(p) for p in cur_files}
        if cur_hashes != plan['tensor_sha256']:
            raise RuntimeError(f"Input tensor hashes changed before {arm}")
        _, _, _, cur_split = split_by_canonical_storm_id(cur_files)
        if cur_split != plan['split_meta']:
            raise RuntimeError(f"Canonical split changed before {arm}")

        reused = False
        elapsed_s = 0.0
        if leaf_dir.exists():
            if resume and _is_completed_arm(leaf_dir, plan, arm):
                logging.info(f"[runner] Reusing verified completed arm {arm} -> {leaf_dir}")
                reused = True
            elif resume:
                logging.warning(f"[runner] Removing incomplete interrupted directory {leaf_dir} before retraining {arm}")
                shutil.rmtree(leaf_dir)

        if not reused:
            cmd = [
                sys.executable, str(train_script),
                '--mode', 'direct',
                '--config-id', arm,
                '--epochs', str(epochs),
                '--batch-size', str(batch_size),
                '--seed', str(seed),
                '--no-warm-start',
                '--matched-history',
                '--require-strict-cyclone-data',
                '--tensor-dir', str(tensor_dir),
                '--output-dir', str(leaf_dir),
            ]
            logging.info(f"[runner] Launching {arm} -> {leaf_dir}")
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(repo_root), env=env, text=True, capture_output=False, check=False)
            elapsed_s = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"Training arm {arm} failed with exit code {proc.returncode}")

        val_df = pd.read_csv(leaf_dir / 'validation_history.csv')
        best_row = val_df.loc[val_df['val_12h_rollout_data_loss'].idxmin()]
        best_pt = leaf_dir / 'global_surge_unet_best.pt'
        tr_csv = leaf_dir / 'training_history.csv'
        val_csv = leaf_dir / 'validation_history.csv'
        tr_man = leaf_dir / 'train_manifest.json'

        arm_summaries[arm] = {
            'arm_id': arm,
            'reused_completed': reused,
            'wall_time_s': round(float(elapsed_s), 2) if not reused else None,
            'best_epoch': int(best_row['epoch']),
            'best_val_12h_rollout_data_loss': float(best_row['val_12h_rollout_data_loss']),
            'sha256': {
                'global_surge_unet_best.pt': _sha256_file(best_pt),
                'training_history.csv': _sha256_file(tr_csv),
                'validation_history.csv': _sha256_file(val_csv),
                'train_manifest.json': _sha256_file(tr_man),
            },
        }
        logging.info(
            f"[runner] Completed {arm} ({'reused' if reused else f'{elapsed_s:.1f}s'}) | "
            f"best_epoch={arm_summaries[arm]['best_epoch']} | best_val={arm_summaries[arm]['best_val_12h_rollout_data_loss']:.6f}"
        )

    summary = {
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'tensor_dir': str(tensor_dir),
        'ckpt_root': str(ckpt_root),
        'epochs': int(epochs),
        'batch_size': int(batch_size),
        'seed': int(seed),
        'split_meta': plan['split_meta'],
        'arms': arm_summaries,
    }
    (ckpt_root / 'training_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tensor-dir', type=Path, required=True)
    parser.add_argument('--ckpt-root', type=Path, default=None)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-resume', action='store_true', help='Disallow reusing or replacing existing arm directories.')
    args = parser.parse_args()

    ckpt_root = args.ckpt_root or (CHECKPOINTS_DIR / f"phase3_phase4_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    run_2x2_training(
        tensor_dir=args.tensor_dir,
        ckpt_root=ckpt_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        resume=(not args.no_resume),
    )


if __name__ == '__main__':
    main()
