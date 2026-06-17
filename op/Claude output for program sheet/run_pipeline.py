"""
run_pipeline.py
---------------
Consolidated runner for the full CNC CAPP pipeline.
Runs all steps in order, passing outputs between steps automatically.

Usage
-----
    python run_pipeline.py <step_file> [options]

    python run_pipeline.py "part.step" --material mild_steel
"""

import sys
import os
import subprocess
import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _setup_logging(log_dir: str) -> str:
    """Set up file + console logging. Returns log file path."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'pipeline_{ts}.log')

    fmt = '%(asctime)s  %(levelname)-8s  %(message)s'
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler(),
        ]
    )
    return log_path

def _run(cmd: list, label: str, dry_run: bool = False, script_dir: Path = None) -> bool:
    """Run a command, log progress and timing, return True on success."""
    log = logging.getLogger(__name__)

    log.info(f"Starting: {label}")
    log.info(f"  CMD: {' '.join(str(c) for c in cmd)}")

    if dry_run:
        print(f"  [DRY RUN] {label}")
        return True

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(script_dir),
            capture_output=False,
        )
    except Exception:
        import traceback
        log.error(f"Exception running {label}:\n{traceback.format_exc()}")
        return False

    elapsed = time.time() - t0

    if result.returncode != 0:
        log.error(f"FAILED: {label} — exit code {result.returncode} — {elapsed:.1f}s")
        return False

    log.info(f"Done in {elapsed:.1f}s: {label}")
    return True

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    SCRIPT_DIR = Path(__file__).parent.resolve()
    
    parser = argparse.ArgumentParser(
        description='Run the full CNC pipeline from STEP to PDF program sheet.'
    )
    parser.add_argument('step_file', help='Path to the STEP file')
    parser.add_argument('--material',   default='aluminium')
    parser.add_argument('--part-name',  default=None)
    parser.add_argument('--programmer', default='CNC-AI')
    parser.add_argument('--revision',   default='A')
    parser.add_argument('--max-rpm',    default='10000')
    parser.add_argument('--coolant',    default='through_spindle')
    parser.add_argument('--machine',    default='milling')
    parser.add_argument('--out-dir',    default=None)
    parser.add_argument('--from-step',  type=int, default=1)
    parser.add_argument('--dry-run',    action='store_true')
    parser.add_argument('--python',     default=sys.executable, help='Python interpreter to use')

    args = parser.parse_args()

    # Resolve STEP file path
    step_path = Path(args.step_file)
    if not step_path.is_absolute():
        step_path = (Path.cwd() / step_path).resolve()

    if not args.dry_run and not step_path.exists():
        print(f"ERROR: STEP file not found: {step_path}")
        sys.exit(1)

    base = step_path.stem
    out_dir = Path(args.out_dir) if args.out_dir else step_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    part_name = args.part_name or base
    py = args.python

    # Output file paths
    f_features  = out_dir / f'{base}_features.json'
    f_clustered = out_dir / f'{base}_clustered.json'
    f_classified= out_dir / f'{base}_classified.json'
    f_processes = out_dir / f'{base}_processes.json'
    f_setups    = out_dir / f'{base}_setups.json'
    f_tools     = out_dir / f'{base}_tools.json'
    f_params    = out_dir / f'{base}_params.json'
    f_pdf       = out_dir / f'{base}_program_sheet.pdf'
    d_views     = out_dir / f'{base}_setup_views'
    f_summary   = out_dir / f'{base}_quote_summary.json'

    # Step definitions: (step_number, label, command_list)
    steps = [
        (1, 'Feature Extraction', [
            py, str(SCRIPT_DIR / 'extract_features.py'),
            str(step_path), str(f_features),
        ]),
        (2, 'Feature Clustering', [
            py, str(SCRIPT_DIR / 'cluster_features.py'),
            str(f_features), str(f_clustered),
        ]),
        (3, 'Feature Classification', [
            py, str(SCRIPT_DIR / 'classify_features.py'),
            str(f_clustered), str(f_classified),
        ]),
        (4, 'Process Selection', [
            py, str(SCRIPT_DIR / 'process_selection.py'),
            str(f_classified), str(f_processes),
            '--machine', args.machine, '--material', args.material,
        ]),
        (5, 'Setup Planning', [
            py, str(SCRIPT_DIR / 'setup_planning.py'),
            str(f_processes), str(f_setups),
        ]),
        (6, 'Setup View Rendering', [
            py, str(SCRIPT_DIR / 'setup_view_renderer.py'),
            str(step_path), str(f_setups), str(d_views),
        ]),
        (7, 'Tool Selection', [
            py, str(SCRIPT_DIR / 'tool_selection.py'),
            str(f_setups), str(f_tools),
            '--material', args.material,
        ]),
        (8, 'Parameter Calculation', [
            py, str(SCRIPT_DIR / 'parameter_calculation.py'),
            str(f_tools), str(f_params),
            '--max-rpm', args.max_rpm, '--coolant', args.coolant,
        ]),
        (9, 'Program Sheet Generation', [
            py, str(SCRIPT_DIR / 'program_sheet.py'),
            str(f_params), str(f_pdf),
            '--part-name', part_name, '--programmer', args.programmer, '--revision', args.revision,
        ]),
        (10, 'Quote Summary Extraction', [
            py, str(SCRIPT_DIR / 'extract_quote_summary.py'),
            str(out_dir / base), # passes base path to the script
        ]),
    ]

    # Initialise logging
    log_dir = SCRIPT_DIR / 'logs'
    log_path = _setup_logging(str(log_dir))
    log = logging.getLogger(__name__)
    
    print(f"CNC Pipeline -- {base}")
    pipeline_t0 = time.time()

    for step_num, label, cmd in steps:
        if step_num < args.from_step:
            continue

        ok = _run(cmd, label, dry_run=args.dry_run, script_dir=SCRIPT_DIR)
        if not ok:
            print(f"Aborted at {label}")
            sys.exit(1)

    print(f"Pipeline Complete in {time.time()-pipeline_t0:.1f}s")

if __name__ == '__main__':
    main()
