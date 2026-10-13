import gc
import json
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path


import torch

from .adversarial_corpus import generate_adversarial_corpus, run_pgd_sweep, verify_adversarial_corpus
from .adversarial_reports import freeze_pgd_evaluation
from ..configs import PGDCorpusConfig, PGDSweepConfig
from ..utils.data import artifact_sha256
from ..contracts import WorkflowStatus


def _write_status(path: Path, state: WorkflowStatus) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    print(f"Workflow: {state['stage']} ({state['status']})", flush=True)


def _release_memory(device: str) -> None:
    gc.collect()
    if torch.device(device).type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def run_pgd_evaluation_workflow(
    config_path: Path,
    device: str,
    run_name: str,
    tolerance: float = 0.005,
    resume: bool = False
) -> Path:
    """
    Validate on development scenes, freeze settings, generate, and verify replay.

    Parameters
    ----------
    config_path : Path
        Broader development sweep YAML. Its variants and selection tolerance
        are recorded before any evaluation observations are attacked.
    device : str
        One GPU or CPU device for sequential stage execution.
    run_name : str
        Workflow identifier; development and evaluation runs receive suffixes.
    tolerance : float
        Predeclared mAP tolerance for the fastest qualifying development setting.
    resume : bool
        Re-verify completed development trials and resume missing trials. Resume
        evaluation at scene boundaries after auditing frozen settings.

    Returns
    -------
    Path
        Independent evaluation replay report. Workflow status is complete only
        after every scene and all replay checks succeed. Exceptions stop the
        workflow and persist a failed stage without starting dependent stages.
    """
    import fcntl

    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Workflow name must be one directory name.")

    sweep = PGDSweepConfig.load(config_path)
    sweep = replace(sweep, evaluation=replace(sweep.evaluation, device=device))
    torch.set_num_threads(sweep.evaluation.cpu_threads)
    logs = Path(sweep.evaluation.logging_dir) / run_name
    frozen = Path('configs/adversarial/frozen') / run_name
    sweep_name, evaluation_name = run_name + '-development', run_name + '-evaluation'
    sweep_root = Path(sweep.artifact_dir) / sweep_name
    plan = {
        'sweep': asdict(sweep),
        'config_sha256': artifact_sha256(config_path),
        'partition_sha256': artifact_sha256(Path(sweep.evaluation.manifest_path)),
        'source_sha256': artifact_sha256(Path(sweep.evaluation.source_path)),
        'tolerance_mAP': tolerance,
        'evaluation_run': evaluation_name,
        'frozen_directory': str(frozen)
    }
    plan = json.loads(json.dumps(plan, allow_nan=False))
    if logs.exists() and not resume:
        raise FileExistsError("Workflow exists; use explicit resume or a new name.")
    if resume and not (logs / 'plan.json').is_file():
        raise ValueError("Resume requires a saved workflow plan.")

    logs.mkdir(parents=True, exist_ok=True)
    with (logs / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = logs / 'plan.json'
        if resume:
            if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
                raise ValueError("Workflow inputs or selection rule changed.")
        else:
            with plan_path.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(plan, indent=2, allow_nan=False) + '\n')

        state = WorkflowStatus(status='running', stage='development', evaluation_run=evaluation_name)
        status_path = logs / 'status.json'
        _write_status(status_path, state)
        try:
            if sweep_root.exists():
                manifest_path = sweep_root / 'manifest.json'
                manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
                if manifest['provenance']['config'] != json.loads(json.dumps(asdict(sweep))):
                    raise ValueError("Development evidence differs from the workflow plan.")
                if manifest.get('status') != 'complete':
                    run_pgd_sweep(sweep, sweep_name, resume=True)
            else:
                run_pgd_sweep(sweep, sweep_name)

            _release_memory(device)
            for path, key in (
                (config_path, 'config_sha256'),
                (Path(sweep.evaluation.manifest_path), 'partition_sha256'),
                (Path(sweep.evaluation.source_path), 'source_sha256')
            ):
                if artifact_sha256(path) != plan[key]:
                    raise ValueError("Workflow inputs changed during development validation.")

            state['stage'] = 'freeze'
            _write_status(status_path, state)
            if frozen.exists():
                audit_parent = Path(tempfile.mkdtemp(prefix='pgd-freeze-audit-'))
                try:
                    audited = freeze_pgd_evaluation(sweep_root, audit_parent / 'frozen', tolerance)
                    for name in ('decision.json', 'evaluation.yaml'):
                        if (audited.parent / name).read_bytes() != (frozen / name).read_bytes():
                            raise ValueError("Frozen settings differ from verified development evidence.")
                finally:
                    shutil.rmtree(audit_parent)

                config = frozen / 'evaluation.yaml'
            else:
                config = freeze_pgd_evaluation(sweep_root, frozen, tolerance)

            corpus = PGDCorpusConfig.load(config)
            state['frozen_config'] = str(config)
            state['stage'] = 'evaluation_generation'
            _write_status(status_path, state)
            root = Path(corpus.artifact_dir) / evaluation_name
            manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8')) if (root / 'manifest.json').exists() else {}
            if manifest.get('status') != 'complete':
                generate_adversarial_corpus(corpus, evaluation_name, resume=bool(manifest))

            _release_memory(device)
            state['stage'] = 'evaluation_replay'
            _write_status(status_path, state)
            report = verify_adversarial_corpus(corpus, evaluation_name)
            state.update(status='complete', stage='complete', replay_report=str(report))
            _write_status(status_path, state)
            return report
        except BaseException as error:
            state.update(status='failed', error=str(error))
            _write_status(status_path, state)
            raise
