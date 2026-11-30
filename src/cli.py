"""CasaCast Unified Command Line Interface (CLI)

Orchestrates all project phases, audits, tests, and training pipelines.
Usage:
    python -m src.cli <command> [--config <path>] [--profile smoke|full] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="CasaCast Unified CLI — Real Estate Valuation & Analysis Pipeline"
    )
    parser.add_argument(
        "command",
        choices=[
            "repo-audit",
            "smoke",
            "test",
            "verify-phase",
            "verify-all",
            "split",
            "validate-splits",
            "eda",
            "preprocess-study",
            "target-study",
            "baseline",
            "evaluate",
            "train",
            "tuning-study",
            "pca-study",
            "benchmark",
            "ensemble-study",
            "analysis-ablation",
            "analysis-viz",
            "analysis-errors",
            "analysis-efficiency",
            "learning-curve",
            "analysis-robustness",
            "analysis-interpret",
            "lock-models",
            "fit-final-development",
            "calibrate",
            "inference-smoke",
            "serve",
            "api-smoke",
            "ui-smoke",
            "batch-test",
        ],
        help="Command to execute",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ames_legacy.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "full"],
        default="smoke",
        help="Execution profile: 'smoke' for fast verification, 'full' for complete run",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="00",
        help="Target phase ID for verification (e.g. '00')",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and inputs without executing stateful changes",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Execution run identifier",
    )
    parser.add_argument("--cleaned", type=Path, default=ROOT / "data/processed/nyc/phase03/verified_v1")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data/splits/phase04/verified")
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--split-config", type=Path, default=ROOT / "configs/phase04_splits.json")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports/phase04")
    parser.add_argument("--all", action="store_true", help="Train every registered model")
    parser.add_argument("--partition", choices=["development"], default="development")
    parser.add_argument("--port", type=int, default=8000, help="Loopback port for serve")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    path = ROOT / config_path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    # Basic YAML parser without mandatory external dependency
    config = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and ":" in line:
                key, val = line.split(":", 1)
                config[key.strip()] = val.strip().strip('"').strip("'")
    return config


def cmd_repo_audit(args):
    print("=" * 60)
    print("CasaCast — Repository & Environment Audit")
    print("=" * 60)
    
    # Environment
    py_ver = sys.version.split()[0]
    os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_count = os.cpu_count() or 1
    
    print(f"OS: {os_name}")
    print(f"Python: {py_ver}")
    print(f"CPUs: {cpu_count}")
    print(f"Root: {ROOT}")
    
    # Check key files
    key_files = [
        "requirements.txt",
        ".gitignore",
        "docs/IMPLEMENTATION_MASTERPLAN.md",
        "Topic7_Real_Estate_Prices.pdf",
        "docs/ames_legacy/ONBOARDING_GUIDE.md",
        "docs/ames_legacy/PLAN.md",
        "README.md",
        "data/raw/AmesHousing.csv",
        "models/ames_legacy/metadata.json",
        "reports/benchmark.csv",
    ]
    print("\nKey Artifact Existence:")
    all_ok = True
    for kf in key_files:
        p = ROOT / kf
        exists = p.exists()
        size_str = f"({p.stat().st_size:,} bytes)" if exists else "[MISSING]"
        status = "OK" if exists else "FAIL"
        if not exists:
            all_ok = False
        print(f"  [{status}] {kf:42} {size_str}")
        
    # Check imports
    imports = [
        "numpy", "pandas", "scipy", "sklearn", "xgboost",
        "lightgbm", "catboost", "shap", "fastapi", "uvicorn", "streamlit", "plotly"
    ]
    print("\nDependency Import Health:")
    for mod in imports:
        try:
            m = __import__(mod)
            v = getattr(m, "__version__", "installed")
            print(f"  [OK] {mod:15} {v}")
        except ImportError as e:
            all_ok = False
            print(f"  [FAIL] {mod:15} {e}")
            
    print("=" * 60)
    if all_ok:
        print("Audit Result: PASS — All core dependencies and files present.")
        return 0
    else:
        print("Audit Result: WARNING — Some files or dependencies missing.")
        return 1


def cmd_smoke(args):
    print("=" * 60)
    print("CasaCast — Smoke Pipeline Execution")
    print(f"Profile: {args.profile} | Dry-run: {args.dry_run}")
    print("=" * 60)
    
    if args.dry_run:
        print("Dry run requested: Configuration validated. No execution.")
        return 0
        
    t0 = time.perf_counter()
    from src.data import get_data, split_columns
    from src.models import make_pipeline
    from src.metrics import regression_report
    
    print("1. Loading raw dataset and featurizing...")
    X_tr, X_te, y_tr, y_te, raw = get_data()
    print(f"   Train: {X_tr.shape}, Test: {X_te.shape}, Total Cleaned: {len(raw)}")
    
    num_cols, cat_cols = split_columns(X_tr)
    print(f"   Features: {len(num_cols)} numeric, {len(cat_cols)} categorical (Total: {len(num_cols) + len(cat_cols)})")
    
    # Train small fast model on small subset
    print("2. Fitting smoke Ridge model on 200 samples...")
    pipe = make_pipeline("Ridge (baseline)", num_cols, cat_cols, {"model__alpha": 10.0})
    pipe.fit(X_tr.iloc[:200], y_tr.iloc[:200])
    
    print("3. Evaluating on test subset...")
    preds = pipe.predict(X_te.iloc[:50])
    rep = regression_report(y_te.iloc[:50], preds)
    print(f"   Test subset RMSE: ${rep['RMSE']:,.2f}")
    print(f"   Test subset MAE:  ${rep['MAE']:,.2f}")
    print(f"   Test subset R^2:  {rep['R2']:.4f}")
    
    elapsed = time.perf_counter() - t0
    print(f"\nSmoke pipeline completed successfully in {elapsed:.2f}s")
    print("=" * 60)
    return 0


def cmd_test(args):
    import subprocess
    cmd = [sys.executable, "-m", "pytest", "-q"]
    print(f"Running test suite: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(ROOT))
    return res.returncode


def cmd_verify_phase(args):
    phase = args.phase
    state_file = ROOT / "docs" / "PROJECT_STATE.json"
    if not state_file.exists():
        print(f"Error: {state_file} does not exist.")
        return 1
        
    with open(state_file, "r", encoding="utf-8") as f:
        state = json.load(f)
        
    phase_info = state.get("phases", {}).get(phase)
    if not phase_info:
        print(f"Phase {phase} not found in state ledger.")
        return 1
        
    print(f"Verifying Phase {phase} ({phase_info['name']}): Status = {phase_info['status']}")
    print(f"Completed Tasks: {len(phase_info['completed_tasks'])}")
    for t in phase_info['completed_tasks']:
        print(f"  - {t}")
    return 0


def main():
    args = parse_args()
    if args.command == "repo-audit":
        sys.exit(cmd_repo_audit(args))
    elif args.command == "smoke":
        sys.exit(cmd_smoke(args))
    elif args.command == "test":
        sys.exit(cmd_test(args))
    elif args.command == "verify-phase":
        sys.exit(cmd_verify_phase(args))
    elif args.command == "verify-all":
        sys.exit(cmd_test(args))
    elif args.command == "serve":
        if not args.dry_run:
            import uvicorn

            uvicorn.run("webapp.server:app", host="127.0.0.1", port=args.port)
    elif args.command in {"api-smoke", "ui-smoke", "batch-test"}:
        if not args.dry_run:
            import pytest

            cases = {
                "api-smoke": "not batch_input_errors and not streamlit_renders",
                "ui-smoke": "real_routes or whatif or parity or streamlit_renders",
                "batch-test": "batch_input_errors or parity",
            }
            sys.exit(pytest.main([str(ROOT / "tests/test_phase13_ui.py"), "-q", "-k", cases[args.command]]))
    elif args.command in {"train", "tuning-study", "pca-study", "benchmark"}:
        if args.dry_run:
            return
        if args.command in {"train", "tuning-study"}:
            from src.phase07_execution import study
            study()
        elif args.command == "pca-study":
            from src.phase07_diagnostics import run
            run("pca")
        else:
            from src.phase07_benchmark import benchmark, load_data
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=2):
                benchmark(*load_data())
    elif args.command == "ensemble-study":
        if args.dry_run:
            from src.phase08_ensemble import dry_run
            dry_run()
            return
        from src.phase08_ensemble import run_ensemble_study
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            run_ensemble_study()
    elif args.command in {"analysis-ablation", "analysis-viz", "analysis-errors"}:
        if args.dry_run:
            print(json.dumps({"command": args.command, "profile": args.profile, "dry_run": True}, indent=2))
            return
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            if args.command == "analysis-ablation":
                from src.phase09_ablation import run_ablation_and_selection
                res = run_ablation_and_selection(args.profile)
            elif args.command == "analysis-viz":
                from src.phase09_viz_errors import run_visualization
                res = run_visualization(args.profile)
            else:
                from src.phase09_viz_errors import run_error_analysis
                res = run_error_analysis(args.profile)
        print(json.dumps(res, indent=2))
    elif args.command in {"analysis-efficiency", "learning-curve", "analysis-robustness", "analysis-interpret"}:
        if args.dry_run:
            print(json.dumps({"command": args.command, "profile": args.profile, "dry_run": True}, indent=2))
            return
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            if args.command == "analysis-efficiency":
                from src.phase10_efficiency import run_efficiency_analysis
                res = run_efficiency_analysis(args.profile)
            elif args.command == "learning-curve":
                from src.phase10_efficiency import run_learning_curve
                res = run_learning_curve(args.profile)
            elif args.command == "analysis-robustness":
                from src.phase10_robustness import run_robustness_and_ood
                res = run_robustness_and_ood(args.profile)
            else:
                from src.phase10_interpret import run_interpretability_analysis
                res = run_interpretability_analysis(args.profile)
        print(json.dumps(res, indent=2))
    elif args.command in {"lock-models", "fit-final-development", "calibrate", "inference-smoke"}:
        if args.dry_run:
            return
        from threadpoolctl import threadpool_limits
        from src.phase11_training import compare, fit_final
        from src.phase11_serving import smoke
        from src.phase11_calibrate import calibrate
        with threadpool_limits(limits=2):
            {"lock-models": compare, "fit-final-development": fit_final,
             "calibrate": calibrate, "inference-smoke": smoke}[args.command]()
    elif args.command in {"baseline", "evaluate"}:
        if not args.dry_run:
            from src.phase06_baseline import evaluate, run_baseline
            (run_baseline if args.command == "baseline" else evaluate)()
    elif args.command in {"preprocess-study", "target-study"}:
        if not args.dry_run:
            from src.phase05_study import run
            run("preprocess" if args.command == "preprocess-study" else "target")
    elif args.command in {"split", "validate-splits", "eda"}:
        if args.dry_run:
            print("Dry run. No Phase 04 artifacts written.")
            return
        if args.command == "split":
            from src.phase04_split import run
            run(args.cleaned, args.split_dir, args.split_config)
        elif args.command == "validate-splits":
            from src.phase04_verify import run
            print(json.dumps(run(args.split_dir,args.repeat),indent=2))
        else:
            from src.phase04_diagnostics import run
            run(args.split_dir,args.cleaned,args.reports)
    else:
        print(f"Unknown command: {args.command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
