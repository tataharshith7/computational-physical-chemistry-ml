"""Score the exact internal checkpoints on the shared external panel."""
import json
from . import run_fourier as runner
from models.panel_eval import run, read_external
from models.benchmark import digest
from src.config import TABLES


def checked_panel(folder, blocks):
    data = read_external(folder, blocks, TABLES/'splits_grouped.csv')
    if set(data[2]) != set(runner.compare_models.units):
        raise ValueError("External panel must cover all five targets")
    ref = runner.OUT.parent/'M05_pls/external/manifest.json'
    if ref.exists():
        manifest = json.loads(ref.read_text())
        if data[3] != manifest['eval_hash'] or len(data[0]) != manifest['count']:
            raise ValueError("Panel differs from M05")
        for name in ('features.npz', 'molecules.csv', 'structures.npz', 'audit.json'):
            if digest(folder/name) != manifest['inputs'][name]:
                raise ValueError("Panel differs from M05: " + name)
    return data


def main():
    cfg = json.loads((runner.OUT/'config.json').read_text())
    if cfg.get('omp_threads', runner.threads()) != runner.threads() or cfg['device'] != runner.device():
        raise ValueError("Use the same device and threads as internal training")
    run(runner, runner.PROCESSED/'external', reader=checked_panel)


if __name__ == '__main__':
    main()



