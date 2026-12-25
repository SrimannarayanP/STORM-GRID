"""Check and freeze a matched direct/residual × physics × rollout experiment."""
import argparse
import json
from pathlib import Path

from config import DT_SECONDS, TRAINING_TENSORS_DIR
from ingestion.global_catalog import split_by_canonical_storm_id
from models.harmonics import MIN_HISTORY_HOURS
from train import (EXPERIMENT_CONFIGS, _sha256_file, train_checkpointed_surrogate,
                   validate_strict_cyclone_training_files)


def preflight(source, output):
    files = sorted(source.glob('structured_surge_*.nc'))
    blockers = validate_strict_cyclone_training_files(files)
    try:
        train, val, test, split = split_by_canonical_storm_id(files)
        if not train or not val or not test:
            blockers.append('Need disjoint, nonempty canonical train, validation and test splits')
    except ValueError as e:
        split = None
        blockers.append(str(e))
    runs = []
    for mode in ('direct', 'residual'):
        for preset, cfg in EXPERIMENT_CONFIGS.items():
            path = output / mode / preset
            runs.append(dict(mode=mode, config_id=preset, **cfg, output=str(path)))
            if path.exists():
                blockers.append(f'Output exists: {path}')
    return dict(tensor_dir=str(source), tensor_sha256={p.name: _sha256_file(p) for p in files},
                split=split, blockers=blockers, seed=42, epochs=15, batch_size=2, dt_seconds=DT_SECONDS,
                first_origin=MIN_HISTORY_HOURS, horizon_hours=12, warm_start=False, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tensor-dir', type=Path, default=TRAINING_TENSORS_DIR)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--execute', action='store_true', help='Run only if the saved preflight still matches')
    args = parser.parse_args()
    plan = preflight(args.tensor_dir, args.output)
    manifest = args.output / 'experiments.json'
    if not args.execute:
        args.output.mkdir(parents=True, exist_ok=True)
        with manifest.open('x') as f:
            json.dump(plan, f, indent=2)
        print(f"Prepared {len(plan['runs'])} arms. Blockers = {plan['blockers']}")
        return
    if plan['blockers'] or not manifest.exists() or json.loads(manifest.read_text()) != plan:
        raise SystemExit('Missing, blocked or stale preflight. Inspect experiments.json and use a fresh output.')
    for run in plan['runs']:
        # Recheck the frozen inputs before every arm. Splitting precedes dataset construction.
        files = sorted(args.tensor_dir.glob('structured_surge_*.nc'))
        if ({p.name: _sha256_file(p) for p in files} != plan['tensor_sha256']
                or split_by_canonical_storm_id(files)[-1] != plan['split']):
            raise RuntimeError('Input set changed')
        train_checkpointed_surrogate(mode=run['mode'], config_id=run['config_id'], epochs=plan['epochs'],
                                    batch_size=plan['batch_size'], seed=plan['seed'], warm_start=False,
                                    matched_history=True, require_strict_cyclone_data=True,
                                    output_dir=Path(run['output']), tensor_dir=args.tensor_dir)


if __name__ == '__main__':
    main()
