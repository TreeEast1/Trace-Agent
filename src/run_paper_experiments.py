"""
Paper Experiment Orchestrator — TRACE-Agent
===========================================
Runs ablation, expert evaluation, and publication figure generation with
reproducible experiment records for paper writing.
"""

import argparse
import json
import os
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ablation_runner import AblationRunner
from src.expert_evaluator import ExpertEvaluator
from src.publish_plots import generate_all_figures, transform_ablation_results


def collect_trace_objects(trace_dir: Path):
    trace_objects = []
    for path in sorted(trace_dir.glob("trace_object_*.json")):
        try:
            trace_objects.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"[run_paper_experiments] Skip unreadable trace {path.name}: {exc}")
    return trace_objects


def build_manifest(run_dir: Path, args) -> dict:
    import torch
    import shap
    import matplotlib
    import seaborn
    import openai

    manifest = {
        "run_id": run_dir.name,
        "timestamp": datetime.now().isoformat(),
        "cwd": str(Path.cwd()),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "arguments": vars(args),
        "environment": {
            "AZURE_OPENAI_ENDPOINT": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            "AZURE_OPENAI_API_VERSION": os.getenv("AZURE_OPENAI_API_VERSION", ""),
            "AZURE_OPENAI_API_KEY_present": bool(os.getenv("AZURE_OPENAI_API_KEY")),
        },
        "packages": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "shap": shap.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
            "openai": openai.__version__,
        },
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def write_markdown_summary(run_dir: Path, manifest: dict, ablation_output: dict, evaluation_results: list, figure_paths: list):
    summary_lines = [
        "# TRACE-Agent Paper Experiment Record",
        "",
        f"- Run ID: `{manifest['run_id']}`",
        f"- Timestamp: `{manifest['timestamp']}`",
        f"- Python: `{manifest['python_executable']}`",
        f"- Torch: `{manifest['packages']['torch']}`",
        "",
        "## Ablation Summary",
    ]

    table1 = ablation_output.get("table1", {})
    for variant_key, row in table1.items():
        summary_lines.append(
            f"- {variant_key} / {row['variant_name']}: "
            f"RMSE={row['mean_rmse']}, S_t={row['mean_s_t']}, "
            f"FAR={row['false_advisory_rate']}, TIR={row['true_interception_rate']}, "
            f"FDR={row['fracture_detection_rate']}"
        )

    summary_lines.extend([
        "",
        "## Expert Evaluation",
        f"- Reports evaluated: `{len(evaluation_results)}`",
        f"- Live evaluations: `{sum(1 for r in evaluation_results if r.get('mode') == 'live')}`",
        f"- Safety flags: `{sum(1 for r in evaluation_results if r.get('safety_flag'))}`",
        "",
        "## Figures",
    ])
    for figure_path in figure_paths:
        summary_lines.append(f"- `{figure_path}`")

    (run_dir / "experiment_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="TRACE-Agent paper experiment runner")
    parser.add_argument("--n_samples", type=int, default=10, help="Validation samples for ablation matrix")
    parser.add_argument("--model_path", type=str, default="logs/best_model.pth", help="Model checkpoint path")
    parser.add_argument("--trace_dir", type=str, default="output/traces", help="Trace object directory for expert evaluation")
    parser.add_argument("--output_root", type=str, default="output/paper_runs", help="Root directory for experiment records")
    parser.add_argument("--skip_eval", action="store_true", help="Skip Azure expert evaluation stage")
    parser.add_argument("--figure_format", type=str, default="pdf", choices=["pdf", "png", "svg"], help="Figure format")
    parser.add_argument("--save_evidence_figures", action="store_true", help="Export per-experiment SHAP/Attention figures during ablation")
    parser.add_argument("--mc_samples", type=int, default=4, help="MC Dropout passes for ablation uncertainty")
    args = parser.parse_args()

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    build_manifest(run_dir, args)

    print("=" * 80)
    print(f"TRACE-Agent paper experiment run: {run_id}")
    print("=" * 80)

    ablation_dir = run_dir / "ablation"
    runner = AblationRunner(
        model_path=args.model_path,
        output_dir=str(ablation_dir),
        save_evidence_figures=args.save_evidence_figures,
        mc_samples=args.mc_samples
    )
    ablation_output = runner.run_full_matrix(n_samples=args.n_samples)
    ablation_json = ablation_dir / "ablation_results.json"

    evaluation_results = []
    if not args.skip_eval:
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        evaluator = ExpertEvaluator(
            api_key=api_key,
            api_base=endpoint,
            model="gpt-5.2",
            output_dir=str(run_dir / "evaluation")
        )
        trace_objects = collect_trace_objects(Path(args.trace_dir))
        if trace_objects:
            evaluation_results = evaluator.evaluate_batch(trace_objects)
        else:
            print("[run_paper_experiments] No trace objects found for expert evaluation.")

    figures_dir = run_dir / "figures"
    figure_data = transform_ablation_results(ablation_output)
    generate_all_figures(
        data=figure_data,
        output_dir=str(figures_dir),
        fmt=args.figure_format
    )

    figure_paths = [str(path) for path in sorted(figures_dir.glob(f"*.{args.figure_format}"))]

    # Promote key artifacts to stable output locations.
    stable_ablation = Path("output/ablation/latest_ablation_results.json")
    stable_ablation.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ablation_json, stable_ablation)
    for figure_path in figure_paths:
        dest = Path("output/figures") / Path(figure_path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(figure_path, dest)

    write_markdown_summary(run_dir, json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")), ablation_output, evaluation_results, figure_paths)
    print(f"[run_paper_experiments] Completed. Artifacts saved in {run_dir}")


if __name__ == "__main__":
    main()
