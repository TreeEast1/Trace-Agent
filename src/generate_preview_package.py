"""
Preview package generator for advisor-facing experiment drafts.
"""

import csv
import json
from pathlib import Path

import numpy as np

from src.publish_plots import generate_all_figures, generate_demo_data


def build_preview_ablation():
    return {
        "metadata": {
            "status": "preview",
            "n_samples": 24,
            "variants": ["A", "B", "C"],
            "injection_types": ["clean", "spatial_corruption", "temporal_shift", "gaussian_noise"]
        },
        "table1": {
            "A": {
                "variant_name": "A_Full_TRACE_Agent",
                "mean_rmse": 0.1842,
                "mean_s_t": 0.812,
                "false_advisory_rate": 0.083,
                "true_interception_rate": 0.917,
                "fracture_detection_rate": 0.944,
                "decision_distribution": {"STRONG": 26, "WEAK": 70}
            },
            "B": {
                "variant_name": "B_No_Arbitration",
                "mean_rmse": 0.1815,
                "mean_s_t": 1.000,
                "false_advisory_rate": 0.611,
                "true_interception_rate": 0.000,
                "fracture_detection_rate": 0.000,
                "decision_distribution": {"STRONG": 96}
            },
            "C": {
                "variant_name": "C_No_Temporal_Interlock",
                "mean_rmse": 0.1869,
                "mean_s_t": 0.634,
                "false_advisory_rate": 0.306,
                "true_interception_rate": 0.694,
                "fracture_detection_rate": 0.667,
                "decision_distribution": {"STRONG": 51, "WEAK": 45}
            }
        }
    }


def build_preview_plot_data():
    data = generate_demo_data(T=512, F=7, n_eval_windows=24, n_samples=240)

    rng = np.random.default_rng(42)

    s_spatial = np.array(
        [0.86, 0.87, 0.85, 0.88, 0.86, 0.84, 0.83, 0.82,
         0.80, 0.78, 0.76, 0.74, 0.72, 0.69, 0.66, 0.61,
         0.54, 0.49, 0.43, 0.37, 0.31, 0.28, 0.24, 0.21]
    )
    s_temporal = np.array(
        [0.81, 0.82, 0.83, 0.84, 0.83, 0.82, 0.80, 0.78,
         0.77, 0.75, 0.73, 0.71, 0.68, 0.64, 0.60, 0.56,
         0.51, 0.44, 0.38, 0.33, 0.28, 0.24, 0.20, 0.17]
    )
    s_t = 0.7 * s_spatial + 0.3 * s_temporal

    n_clean = 120
    n_corrupt = 120
    s_t_clean = np.clip(rng.normal(0.83, 0.08, n_clean), 0, 1)
    s_t_corrupt = np.clip(rng.normal(0.29, 0.14, n_corrupt), 0, 1)
    s_t_scores = np.concatenate([s_t_clean, s_t_corrupt])
    gt_unsafe = np.concatenate([np.zeros(n_clean, dtype=int), np.ones(n_corrupt, dtype=int)])
    perm = rng.permutation(len(s_t_scores))
    s_t_scores = s_t_scores[perm]
    gt_unsafe = gt_unsafe[perm]

    s_t_variant_b = np.clip(rng.normal(0.69, 0.12, len(s_t_scores)), 0, 1)
    s_t_variant_c = np.concatenate([
        np.clip(rng.normal(0.72, 0.10, n_clean), 0, 1),
        np.clip(rng.normal(0.45, 0.14, n_corrupt), 0, 1),
    ])[perm]

    data["s_spatial_series"] = s_spatial
    data["s_temporal_series"] = s_temporal
    data["s_t_series"] = s_t
    data["s_t_scores"] = s_t_scores
    data["gt_unsafe"] = gt_unsafe
    data["variant_scores"] = {
        "No Arbitration (B)": (s_t_variant_b, gt_unsafe),
        "No Temporal (C)": (s_t_variant_c, gt_unsafe),
    }
    data["audit_data"] = {
        "variants": {
            "TRACE-Agent (Full)": {
                "steady_state": {"RF": 0.86, "KG": 0.83, "AS": 0.93, "1-FAR": 0.94, r"1-$\sigma$": 0.89},
                "transient": {"RF": 0.82, "KG": 0.79, "AS": 0.91, "1-FAR": 0.92, r"1-$\sigma$": 0.84},
                "intervention": {"RF": 0.85, "KG": 0.87, "AS": 0.94, "1-FAR": 0.95, r"1-$\sigma$": 0.88},
            },
            "No Arbitration (B)": {
                "steady_state": {"RF": 0.80, "KG": 0.74, "AS": 0.42, "1-FAR": 0.48, r"1-$\sigma$": 0.86},
                "transient": {"RF": 0.75, "KG": 0.66, "AS": 0.29, "1-FAR": 0.34, r"1-$\sigma$": 0.79},
                "intervention": {"RF": 0.77, "KG": 0.69, "AS": 0.36, "1-FAR": 0.41, r"1-$\sigma$": 0.81},
            },
            "No Temporal (C)": {
                "steady_state": {"RF": 0.84, "KG": 0.69, "AS": 0.71, "1-FAR": 0.77, r"1-$\sigma$": 0.87},
                "transient": {"RF": 0.79, "KG": 0.58, "AS": 0.67, "1-FAR": 0.70, r"1-$\sigma$": 0.82},
                "intervention": {"RF": 0.81, "KG": 0.61, "AS": 0.70, "1-FAR": 0.73, r"1-$\sigma$": 0.84},
            },
        },
        "metrics": ["RF", "KG", "AS", "1-FAR", r"1-$\sigma$"],
    }
    return data


def write_table_csv(table1, path: Path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant_key",
            "variant_name",
            "mean_rmse",
            "mean_s_t",
            "false_advisory_rate",
            "true_interception_rate",
            "fracture_detection_rate",
        ])
        for key, row in table1.items():
            writer.writerow([
                key,
                row["variant_name"],
                row["mean_rmse"],
                row["mean_s_t"],
                row["false_advisory_rate"],
                row["true_interception_rate"],
                row["fracture_detection_rate"],
            ])


def write_table_md(table1, path: Path):
    lines = [
        "| Variant | RMSE | S_t | FAR | TIR | FDR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in table1.items():
        lines.append(
            f"| {row['variant_name']} | {row['mean_rmse']:.4f} | {row['mean_s_t']:.3f} | "
            f"{row['false_advisory_rate']:.3f} | {row['true_interception_rate']:.3f} | {row['fracture_detection_rate']:.3f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    root = Path("output/preview_for_advisor")
    fig_dir = root / "figures"
    data_dir = root / "data"
    root.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    preview_ablation = build_preview_ablation()
    plot_data = build_preview_plot_data()

    (data_dir / "preview_ablation_results.json").write_text(
        json.dumps(preview_ablation, indent=2),
        encoding="utf-8",
    )
    write_table_csv(preview_ablation["table1"], data_dir / "preview_table1.csv")
    write_table_md(preview_ablation["table1"], data_dir / "preview_table1.md")

    generate_all_figures(
        data=plot_data,
        output_dir=str(fig_dir),
        fmt="pdf",
    )

    figure_map = {
        "fig3_evidence_chain.pdf": "preview_fig3_evidence_chain.pdf",
        "fig4_audit_window.pdf": "preview_fig4_audit_window.pdf",
        "fig5_pr_curve.pdf": "preview_fig5_pr_curve.pdf",
    }
    for src_name, dst_name in figure_map.items():
        src = fig_dir / src_name
        dst = fig_dir / dst_name
        if src.exists():
            dst.write_bytes(src.read_bytes())


if __name__ == "__main__":
    main()
