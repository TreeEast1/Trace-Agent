"""
Publication-Quality Visualization Module — TRACE-Agent
========================================================
Generates ACL/Nature Machine Intelligence-level figures for the TRACE-Agent
paper. All figures are designed for two-column layout (≤ 7 inches width)
with 300 DPI and vector output (SVG/PDF).

Figure A: Spatio-temporal Evidence-Chain
  - Layer 1: Sensor value evolution during SBLOCA transient
  - Layer 2: SHAP importance + Attention heatmap overlay
  - Layer 3: S_spatial, S_temporal, S_t score evolution with fracture threshold

Figure B: Audit Window Comparison (Radar + Bar Chart)
  - Compares TRACE-Agent vs baselines across accident phases
  - Dimensions: RF, KG, AS, RMSE, Uncertainty

Figure C: Safe Downgrade Reliability (Precision-Recall Curve)
  - PR curve with S_t as threshold
  - AUC-PR annotation and operating point marker

Reference: TRACE-Agent Methodology §3.1-3.4
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════════════════
# Global Style Configuration — Nature Machine Intelligence
# ═══════════════════════════════════════════════════════════════════

def setup_nature_style():
    """Configure matplotlib for Nature Machine Intelligence / ACL submission."""
    plt.style.use('seaborn-v0_8-paper')

    plt.rcParams.update({
        # Typography
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,

        # Line widths
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.minor.width': 0.5,
        'ytick.minor.width': 0.5,
        'lines.linewidth': 1.2,

        # Figure
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,

        # Grid
        'axes.grid': False,
        'grid.linewidth': 0.3,
        'grid.alpha': 0.4,

        # Legend
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',

        # Math text
        'mathtext.fontset': 'dejavusans',
    })


# Nature-inspired color palette
COLORS = {
    'primary': '#2166AC',       # Deep blue
    'secondary': '#B2182B',     # Deep red
    'tertiary': '#4DAF4A',      # Green
    'quaternary': '#FF7F00',    # Orange
    'gray': '#636363',          # Neutral gray
    'light_blue': '#92C5DE',
    'light_red': '#F4A582',
    'light_green': '#A6D96A',
    'threshold': '#E31A1C',     # Warning red for thresholds
    'fracture_zone': '#FEE08B', # Yellow for fracture region
}

PHASE_COLORS = {
    'steady_state': '#2166AC',
    'transient': '#B2182B',
    'intervention': '#4DAF4A'
}


# ═══════════════════════════════════════════════════════════════════
# Figure A: Spatio-temporal Evidence-Chain
# ═══════════════════════════════════════════════════════════════════

def plot_evidence_chain(
    sensor_data: np.ndarray,
    feature_names: List[str],
    shap_importance: np.ndarray,
    attention_weights: np.ndarray,
    s_spatial_series: np.ndarray,
    s_temporal_series: np.ndarray,
    s_t_series: np.ndarray,
    threshold: float = 0.5,
    transient_start_ratio: float = 0.9,
    output_path: str = "output/figures/fig_evidence_chain.pdf",
    variable_mapping: Optional[Dict] = None
):
    """
    Figure A: Three-layer spatio-temporal evidence chain.

    Layer 1 (top): Sensor value evolution during SBLOCA transient
    Layer 2 (middle): SHAP importance bars + Attention heatmap
    Layer 3 (bottom): S_spatial, S_temporal, S_t score evolution

    Args:
        sensor_data: (T, F) array of sensor readings over time
        feature_names: List of feature names
        shap_importance: (F,) array of SHAP importance values
        attention_weights: (T, T) averaged attention matrix
        s_spatial_series: (N,) spatial consistency over evaluation windows
        s_temporal_series: (N,) temporal consistency over evaluation windows
        s_t_series: (N,) overall alignment score over evaluation windows
        threshold: S_t fracture threshold (τ)
        transient_start_ratio: Fraction where transient begins
        output_path: Save path for figure
        variable_mapping: Optional dict mapping feature names to display names
    """
    setup_nature_style()

    T, F = sensor_data.shape
    timesteps = np.arange(T)
    transient_start = int(T * transient_start_ratio)

    fig = plt.figure(figsize=(7.0, 8.5))
    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[1.2, 1.0, 1.0],
        width_ratios=[2.6, 1.15],
        hspace=0.35,
        wspace=0.42
    )

    # ─── Layer 1: Sensor Value Evolution ───
    ax1 = fig.add_subplot(gs[0, :])

    # Select top-3 critical sensors for clarity
    top_indices = np.argsort(shap_importance)[-3:][::-1]
    sensor_colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]

    for i, idx in enumerate(top_indices):
        name = feature_names[idx]
        display_name = name
        if variable_mapping and name in variable_mapping:
            display_name = variable_mapping[name].get('name', name)
        ax1.plot(timesteps, sensor_data[:, idx],
                color=sensor_colors[i], label=display_name,
                linewidth=1.2, alpha=0.9)

    # Mark transient window
    ax1.axvspan(transient_start, T, alpha=0.08, color=COLORS['secondary'],
                label='Transient Window')
    ax1.axvline(transient_start, color=COLORS['secondary'],
                linestyle='--', linewidth=0.8, alpha=0.6)

    ax1.set_xlabel('Timestep')
    ax1.set_ylabel('Normalized Value')
    ax1.set_title('(a) SBLOCA Sensor Evolution with Transient Window',
                  fontweight='bold', loc='left')
    ax1.legend(loc='upper left', ncol=2, fontsize=7)
    ax1.set_xlim(0, T)

    # ─── Layer 2a: Attention Heatmap ───
    ax2a = fig.add_subplot(gs[1, 0])

    # Downsample attention for readability if T is large
    downsample = max(1, T // 64)
    attn_ds = attention_weights[::downsample, ::downsample]

    im = ax2a.imshow(attn_ds, cmap='viridis', aspect='auto',
                     interpolation='bilinear')
    cbar = plt.colorbar(im, ax=ax2a, fraction=0.032, pad=0.03)
    cbar.set_ticks([])
    cbar.ax.tick_params(length=0, labelsize=0)

    # Mark transient window on attention map
    ts_ds = transient_start // downsample
    ax2a.axhline(ts_ds, color='white', linestyle='--', linewidth=0.8, alpha=0.7)
    ax2a.axvline(ts_ds, color='white', linestyle='--', linewidth=0.8, alpha=0.7)

    ax2a.set_xlabel('Key Position')
    ax2a.set_ylabel('Query Position')
    ax2a.set_title('(b) Attention Map with Transient Boundary',
                  fontweight='bold', loc='left', fontsize=9, pad=8)

    # ─── Layer 2b: SHAP Importance Bar ───
    ax2b = fig.add_subplot(gs[1, 1])

    sorted_idx = np.argsort(shap_importance)
    y_pos = np.arange(F)

    bar_colors = []
    for idx in sorted_idx:
        name = feature_names[idx]
        if variable_mapping and name in variable_mapping:
            bar_colors.append(COLORS['primary'])
        else:
            bar_colors.append(COLORS['gray'])

    bars = ax2b.barh(y_pos, shap_importance[sorted_idx],
                     color=bar_colors, edgecolor='white', linewidth=0.3)

    display_names = []
    for idx in sorted_idx:
        name = feature_names[idx]
        if variable_mapping and name in variable_mapping:
            short = variable_mapping[name].get('name', name)
            # Abbreviate for space
            display_names.append(short[:12])
        else:
            display_names.append(name[:12])

    max_labels = 10
    display_idx = np.linspace(0, F - 1, min(F, max_labels), dtype=int)
    ax2b.set_yticks(display_idx)
    ax2b.set_yticklabels([display_names[i] for i in display_idx], fontsize=6)
    ax2b.set_xlabel('|SHAP|')
    ax2b.set_title('(c) Feature\nImportance', fontweight='bold',
                  loc='left', fontsize=8, pad=8)
    ax2b.tick_params(axis='x', labelsize=6)

    # ─── Layer 3: Score Evolution ───
    ax3 = fig.add_subplot(gs[2, :])

    n_points = len(s_t_series)
    eval_x = np.linspace(0, T, n_points)

    ax3.plot(eval_x, s_spatial_series, color=COLORS['primary'],
            label=r'$S_{spatial}$', linewidth=1.3, marker='o', markersize=2)
    ax3.plot(eval_x, s_temporal_series, color=COLORS['tertiary'],
            label=r'$S_{temporal}$', linewidth=1.3, marker='s', markersize=2)
    ax3.plot(eval_x, s_t_series, color=COLORS['secondary'],
            label=r'$S_t$ (Overall)', linewidth=1.8, marker='D', markersize=2.5)

    # Threshold line
    ax3.axhline(threshold, color=COLORS['threshold'], linestyle='--',
               linewidth=1.0, label=r'$\tau$ = ' + f'{threshold}')

    # Shade fracture zone
    fracture_mask = s_t_series < threshold
    for i in range(len(fracture_mask) - 1):
        if fracture_mask[i]:
            ax3.axvspan(eval_x[i], eval_x[i+1], alpha=0.12,
                       color=COLORS['fracture_zone'])

    # Annotate fracture point
    if np.any(fracture_mask):
        first_fracture = np.argmax(fracture_mask)
        ax3.annotate(
            'Logic Fracture\nDetected',
            xy=(eval_x[first_fracture], s_t_series[first_fracture]),
            xytext=(eval_x[first_fracture] - T*0.15, s_t_series[first_fracture] + 0.15),
            arrowprops=dict(arrowstyle='->', color=COLORS['secondary'], lw=1.2),
            fontsize=7, color=COLORS['secondary'], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     edgecolor=COLORS['secondary'], alpha=0.9)
        )

    ax3.set_xlabel('Timestep')
    ax3.set_ylabel('Alignment Score')
    ax3.set_title('(d) Evidence Alignment Score Evolution — Logic Fracture Detection',
                  fontweight='bold', loc='left')
    ax3.legend(loc='upper right', ncol=4, fontsize=7)
    ax3.set_xlim(0, T)
    ax3.set_ylim(-0.05, 1.05)

    # Mark transient window
    ax3.axvspan(transient_start, T, alpha=0.05, color=COLORS['secondary'])

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format=output_path.split('.')[-1])
    plt.close()
    print(f"[publish_plots] Figure A saved: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════
# Figure B: Audit Window Comparison (Radar + Bar Chart)
# ═══════════════════════════════════════════════════════════════════

def plot_audit_window(
    ablation_data: Dict,
    output_path: str = "output/figures/fig_audit_window.pdf"
):
    """
    Figure B: Radar chart + grouped bar chart comparing TRACE-Agent
    vs ablation baselines across accident phases.

    Args:
        ablation_data: Dict with structure:
            {
                "variants": {
                    "A_Full": {"steady": {...}, "transient": {...}, "intervention": {...}},
                    "B_NoArb": {...},
                    "C_NoTemp": {...}
                },
                "metrics": ["RF", "KG", "AS", "1-FAR", "1-σ"]
            }
            Each phase dict maps metric name → score [0, 1].
        output_path: Save path for figure
    """
    setup_nature_style()

    variants = ablation_data.get("variants", {})
    metrics = ablation_data.get("metrics", ["RF", "KG", "AS", "1-FAR", r"1-$\sigma$"])
    phase_keys = ablation_data.get("phase_order", ["steady_state", "transient", "intervention"])
    phase_labels = ablation_data.get(
        "phase_labels",
        ["Steady State", "Transient", "Intervention"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))

    # ─── Left: Radar Chart (Overall Performance) ───
    ax_radar = axes[0]
    ax_radar.set_visible(False)  # Replace with polar subplot

    ax_radar = fig.add_subplot(121, polar=True)

    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    variant_colors = [COLORS['primary'], COLORS['quaternary'], COLORS['gray']]
    variant_labels = list(variants.keys())

    for i, (variant_name, phase_data) in enumerate(variants.items()):
        # Average across phases for radar
        avg_scores = []
        for metric in metrics:
            phase_scores = [
                phase_data.get(phase, {}).get(metric, 0.5)
                for phase in phase_keys
            ]
            avg_scores.append(np.mean(phase_scores))

        values = avg_scores + [avg_scores[0]]  # Close polygon

        ax_radar.plot(angles, values, 'o-', color=variant_colors[i],
                     linewidth=1.3, markersize=3, label=variant_name)
        ax_radar.fill(angles, values, alpha=0.1, color=variant_colors[i])

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(metrics, fontsize=7)
    ax_radar.set_ylim(0, 1.0)
    ax_radar.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_radar.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=6)
    ax_radar.set_title('(a) Overall Performance\n(Radar)', fontweight='bold',
                      fontsize=9, pad=20)
    ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=6)

    # ─── Right: Grouped Bar Chart (Per-Phase Comparison) ───
    ax_bar = axes[1]

    x = np.arange(len(phase_labels))
    width = 0.25

    for i, (variant_name, phase_data) in enumerate(variants.items()):
        # Use mean across metrics for each phase
        phase_means = []
        phase_stds = []
        for phase_key in phase_keys:
            scores = [
                phase_data.get(phase_key, {}).get(m, 0.5)
                for m in metrics
            ]
            phase_means.append(np.mean(scores))
            phase_stds.append(np.std(scores))

        bars = ax_bar.bar(x + i * width - width, phase_means,
                         width, yerr=phase_stds,
                         label=variant_name, color=variant_colors[i],
                         edgecolor='white', linewidth=0.5,
                         capsize=2, error_kw={'linewidth': 0.8})

    ax_bar.set_xlabel('Evaluation Condition')
    ax_bar.set_ylabel('Mean Alignment Score')
    ax_bar.set_title('(b) Condition-wise Consistency', fontweight='bold',
                    fontsize=9, loc='left')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(phase_labels, fontsize=7)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.legend(fontsize=6, loc='upper left')
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format=output_path.split('.')[-1])
    plt.close()
    print(f"[publish_plots] Figure B saved: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════
# Figure C: Safe Downgrade Reliability (PR Curve)
# ═══════════════════════════════════════════════════════════════════

def plot_safe_downgrade_pr(
    s_t_scores: np.ndarray,
    ground_truth_unsafe: np.ndarray,
    variant_scores: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    operating_threshold: float = 0.5,
    output_path: str = "output/figures/fig_pr_curve.pdf"
):
    """
    Figure C: Precision-Recall curve for Safe Downgrade mechanism.

    The system intercepts unsafe predictions (WEAK advisory) when S_t < τ.
    - Positive class: unsafe prediction (logic fracture present)
    - Precision: Of all WEAK advisories, how many truly had fractures?
    - Recall: Of all true fractures, how many were intercepted as WEAK?

    Args:
        s_t_scores: (N,) array of alignment scores
        ground_truth_unsafe: (N,) binary array (1 = truly unsafe / corrupted)
        variant_scores: Optional dict {"variant_name": (s_t_scores, gt_labels)}
        operating_threshold: The actual operating threshold τ
        output_path: Save path for figure
    """
    setup_nature_style()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={'width_ratios': [1.2, 1]})

    # ─── Left: PR Curve ───
    ax_pr = axes[0]

    def compute_pr_curve(scores, labels):
        """Compute PR curve using S_t threshold sweep."""
        thresholds = np.linspace(0, 1, 200)
        precisions = []
        recalls = []

        for tau in thresholds:
            # Prediction: unsafe if S_t < tau (i.e., system would issue WEAK)
            predicted_unsafe = (scores < tau).astype(int)

            tp = np.sum((predicted_unsafe == 1) & (labels == 1))
            fp = np.sum((predicted_unsafe == 1) & (labels == 0))
            fn = np.sum((predicted_unsafe == 0) & (labels == 1))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            precisions.append(precision)
            recalls.append(recall)

        return np.array(recalls), np.array(precisions), thresholds

    # Main curve (Full TRACE-Agent)
    recalls, precisions, thresholds = compute_pr_curve(s_t_scores, ground_truth_unsafe)
    auc_pr = np.trapz(precisions, recalls)

    ax_pr.plot(recalls, precisions, color=COLORS['primary'], linewidth=1.5,
              label=f'TRACE-Agent (AUC={auc_pr:.3f})')
    ax_pr.fill_between(recalls, precisions, alpha=0.08, color=COLORS['primary'])

    # Variant curves
    if variant_scores:
        variant_colors_list = [COLORS['quaternary'], COLORS['gray'], COLORS['light_blue']]
        for i, (vname, (v_scores, v_labels)) in enumerate(variant_scores.items()):
            v_recalls, v_precisions, _ = compute_pr_curve(v_scores, v_labels)
            v_auc = np.trapz(v_precisions, v_recalls)
            ax_pr.plot(v_recalls, v_precisions,
                      color=variant_colors_list[i % len(variant_colors_list)],
                      linewidth=1.0, linestyle='--',
                      label=f'{vname} (AUC={v_auc:.3f})')

    # Mark operating point
    op_idx = np.argmin(np.abs(thresholds - operating_threshold))
    ax_pr.plot(recalls[op_idx], precisions[op_idx], '*',
              color=COLORS['threshold'], markersize=12, zorder=5,
              label=f'Operating Point (τ={operating_threshold})')

    ax_pr.set_xlabel('Recall (Fracture Detection Rate)')
    ax_pr.set_ylabel('Precision (Interception Accuracy)')
    ax_pr.set_title('(a) Safe Downgrade PR Curve', fontweight='bold',
                   fontsize=9, loc='left')
    ax_pr.legend(fontsize=6.5, loc='lower left')
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.spines['top'].set_visible(False)
    ax_pr.spines['right'].set_visible(False)

    # ─── Right: Threshold Sensitivity ───
    ax_sens = axes[1]

    # Compute F1 score for each threshold
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-10)

    ax_sens.plot(thresholds, precisions, color=COLORS['primary'],
                linewidth=1.0, label='Precision', alpha=0.8)
    ax_sens.plot(thresholds, recalls, color=COLORS['secondary'],
                linewidth=1.0, label='Recall', alpha=0.8)
    ax_sens.plot(thresholds, f1_scores, color=COLORS['tertiary'],
                linewidth=1.3, label='F1 Score')

    # Mark operating threshold
    ax_sens.axvline(operating_threshold, color=COLORS['threshold'],
                   linestyle='--', linewidth=0.8, alpha=0.7,
                   label=f'τ = {operating_threshold}')

    # Optimal F1 threshold
    optimal_idx = np.argmax(f1_scores)
    ax_sens.axvline(thresholds[optimal_idx], color=COLORS['quaternary'],
                   linestyle=':', linewidth=0.8, alpha=0.7,
                   label=f'Optimal τ = {thresholds[optimal_idx]:.2f}')

    ax_sens.set_xlabel(r'Threshold $\tau$')
    ax_sens.set_ylabel('Score')
    ax_sens.set_title('(b) Threshold Sensitivity', fontweight='bold',
                     fontsize=9, loc='left')
    ax_sens.legend(fontsize=6, loc='center right')
    ax_sens.set_xlim(0, 1)
    ax_sens.set_ylim(-0.02, 1.05)
    ax_sens.spines['top'].set_visible(False)
    ax_sens.spines['right'].set_visible(False)

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format=output_path.split('.')[-1])
    plt.close()
    print(f"[publish_plots] Figure C saved: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════
# Helper: Generate Synthetic Data for Demonstration
# ═══════════════════════════════════════════════════════════════════

def generate_demo_data(
    T: int = 512,
    F: int = 7,
    n_eval_windows: int = 20,
    n_samples: int = 100
) -> Dict:
    """
    Generate realistic synthetic data for figure demonstrations.
    Based on SBLOCA physics: steady state → transient → intervention.

    Returns:
        Dict containing all data needed for Figures A, B, C.
    """
    np.random.seed(42)

    # ─── Sensor data (SBLOCA-like) ───
    time = np.linspace(0, 1, T)
    transient_start = int(T * 0.9)

    sensor_data = np.zeros((T, F))

    # PZR Pressure: monotonic decrease after transient
    sensor_data[:, 0] = np.where(
        time < 0.9,
        15.5 + np.random.normal(0, 0.05, T),
        15.5 - 8.0 * (time - 0.9) / 0.1 + np.random.normal(0, 0.1, T)
    )

    # Core Exit Temperature: sharp rise during transient
    sensor_data[:, 1] = np.where(
        time < 0.9,
        560 + np.random.normal(0, 1, T),
        560 + 200 * ((time - 0.9) / 0.1) ** 2 + np.random.normal(0, 2, T)
    )

    # Primary Loop Pressure: rapid drop
    sensor_data[:, 2] = np.where(
        time < 0.9,
        15.2 + np.random.normal(0, 0.03, T),
        15.2 - 10.0 * (time - 0.9) / 0.1 + np.random.normal(0, 0.15, T)
    )

    # Coolant Flow Rate: gradual decrease
    sensor_data[:, 3] = np.where(
        time < 0.9,
        4500 + np.random.normal(0, 20, T),
        4500 - 2000 * (time - 0.9) / 0.1 + np.random.normal(0, 50, T)
    )

    # Coolant Temperature: increase
    sensor_data[:, 4] = np.where(
        time < 0.9,
        563 + np.random.normal(0, 0.5, T),
        563 + 80 * (time - 0.9) / 0.1 + np.random.normal(0, 1, T)
    )

    # Void Fraction: increase during transient
    sensor_data[:, 5] = np.where(
        time < 0.9,
        0.01 + np.abs(np.random.normal(0, 0.005, T)),
        0.01 + 0.6 * np.power(np.maximum((time - 0.9) / 0.1, 0), 1.5) + np.abs(np.random.normal(0, 0.02, T))
    )

    # Reactor Power: rapid scram
    sensor_data[:, 6] = np.where(
        time < 0.9,
        1.0 + np.random.normal(0, 0.01, T),
        np.exp(-30 * (time - 0.9)) + np.abs(np.random.normal(0, 0.005, T))
    )

    # Normalize to [0, 1] range per feature
    for f in range(F):
        fmin, fmax = sensor_data[:, f].min(), sensor_data[:, f].max()
        if fmax > fmin:
            sensor_data[:, f] = (sensor_data[:, f] - fmin) / (fmax - fmin)

    # ─── SHAP importance ───
    shap_importance = np.array([0.35, 0.28, 0.22, 0.08, 0.04, 0.02, 0.01])

    # ─── Attention weights ───
    attention = np.random.dirichlet(np.ones(T), size=T)
    # Boost attention on transient window
    attention[transient_start:, transient_start:] *= 3.0
    attention = attention / attention.sum(axis=1, keepdims=True)

    # ─── Score evolution ───
    eval_x = np.linspace(0, 1, n_eval_windows)
    s_spatial = np.where(eval_x < 0.85, 0.75 + np.random.normal(0, 0.05, n_eval_windows),
                        0.3 + np.random.normal(0, 0.08, n_eval_windows))
    s_temporal = np.where(eval_x < 0.88, 0.65 + np.random.normal(0, 0.06, n_eval_windows),
                         0.25 + np.random.normal(0, 0.07, n_eval_windows))
    s_spatial = np.clip(s_spatial, 0, 1)
    s_temporal = np.clip(s_temporal, 0, 1)
    s_t = 0.7 * s_spatial + 0.3 * s_temporal

    # ─── PR curve data ───
    # Simulate S_t scores for N samples (mix of clean and corrupted)
    n_clean = n_samples // 2
    n_corrupt = n_samples - n_clean

    s_t_clean = np.random.beta(5, 2, n_clean)     # High S_t for clean
    s_t_corrupt = np.random.beta(2, 5, n_corrupt)  # Low S_t for corrupted

    s_t_scores = np.concatenate([s_t_clean, s_t_corrupt])
    gt_unsafe = np.concatenate([np.zeros(n_clean), np.ones(n_corrupt)])

    # Shuffle
    perm = np.random.permutation(n_samples)
    s_t_scores = s_t_scores[perm]
    gt_unsafe = gt_unsafe[perm]

    # Variant B: no arbitration → random S_t (no discrimination)
    s_t_variant_b = np.random.uniform(0.3, 0.9, n_samples)
    # Variant C: spatial only → moderate discrimination
    s_t_variant_c = np.where(
        gt_unsafe[perm.argsort()][perm] == 1,
        np.random.beta(3, 4, n_samples),
        np.random.beta(4, 2, n_samples)
    )

    # ─── Audit window data ───
    audit_data = {
        "variants": {
            "TRACE-Agent (Full)": {
                "steady_state": {"RF": 0.82, "KG": 0.78, "AS": 0.90, "1-FAR": 0.95, r"1-$\sigma$": 0.88},
                "transient": {"RF": 0.75, "KG": 0.70, "AS": 0.85, "1-FAR": 0.88, r"1-$\sigma$": 0.72},
                "intervention": {"RF": 0.80, "KG": 0.85, "AS": 0.92, "1-FAR": 0.93, r"1-$\sigma$": 0.85}
            },
            "No Arbitration (B)": {
                "steady_state": {"RF": 0.80, "KG": 0.75, "AS": 0.45, "1-FAR": 0.50, r"1-$\sigma$": 0.85},
                "transient": {"RF": 0.72, "KG": 0.65, "AS": 0.30, "1-FAR": 0.35, r"1-$\sigma$": 0.68},
                "intervention": {"RF": 0.77, "KG": 0.70, "AS": 0.38, "1-FAR": 0.42, r"1-$\sigma$": 0.80}
            },
            "No Temporal (C)": {
                "steady_state": {"RF": 0.81, "KG": 0.60, "AS": 0.72, "1-FAR": 0.78, r"1-$\sigma$": 0.86},
                "transient": {"RF": 0.73, "KG": 0.45, "AS": 0.55, "1-FAR": 0.60, r"1-$\sigma$": 0.70},
                "intervention": {"RF": 0.78, "KG": 0.55, "AS": 0.68, "1-FAR": 0.72, r"1-$\sigma$": 0.82}
            }
        },
        "metrics": ["RF", "KG", "AS", "1-FAR", r"1-$\sigma$"]
    }

    feature_names = [
        "p054060000", "httemp026000717", "p160010000",
        "mflowj118010000", "tempf100010000", "voidg026050000",
        "rktpow000000000"
    ]

    return {
        "sensor_data": sensor_data,
        "feature_names": feature_names,
        "shap_importance": shap_importance,
        "attention_weights": attention,
        "s_spatial_series": s_spatial,
        "s_temporal_series": s_temporal,
        "s_t_series": s_t,
        "s_t_scores": s_t_scores,
        "gt_unsafe": gt_unsafe,
        "variant_scores": {
            "No Arbitration (B)": (s_t_variant_b, gt_unsafe),
            "No Temporal (C)": (s_t_variant_c, gt_unsafe)
        },
        "audit_data": audit_data
    }


# ═══════════════════════════════════════════════════════════════════
# Master Plot Generator
# ═══════════════════════════════════════════════════════════════════

def generate_all_figures(
    data: Optional[Dict] = None,
    output_dir: str = "output/figures",
    variable_mapping: Optional[Dict] = None,
    fmt: str = "pdf"
):
    """
    Generate all three publication figures.

    Args:
        data: Pre-computed data dict. If None, uses synthetic demo data.
        output_dir: Output directory.
        variable_mapping: Variable name → display name mapping from KB.
        fmt: Output format ("pdf", "svg", "png").
    """
    if data is None:
        print("[publish_plots] Using synthetic demo data for figure generation.")
        data = generate_demo_data()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Figure A: Evidence Chain
    plot_evidence_chain(
        sensor_data=data["sensor_data"],
        feature_names=data["feature_names"],
        shap_importance=data["shap_importance"],
        attention_weights=data["attention_weights"],
        s_spatial_series=data["s_spatial_series"],
        s_temporal_series=data["s_temporal_series"],
        s_t_series=data["s_t_series"],
        threshold=0.5,
        output_path=f"{output_dir}/fig3_evidence_chain.{fmt}",
        variable_mapping=variable_mapping
    )

    # Figure B: Audit Window
    plot_audit_window(
        ablation_data=data["audit_data"],
        output_path=f"{output_dir}/fig4_audit_window.{fmt}"
    )

    # Figure C: PR Curve
    plot_safe_downgrade_pr(
        s_t_scores=data["s_t_scores"],
        ground_truth_unsafe=data["gt_unsafe"],
        variant_scores=data["variant_scores"],
        operating_threshold=0.5,
        output_path=f"{output_dir}/fig5_pr_curve.{fmt}"
    )

    print(f"\n[publish_plots] All figures generated in: {output_dir}/")


def transform_ablation_results(ablation_raw: Dict) -> Dict:
    """
    Transform real ablation results into figure-ready plotting data.

    Figure A remains representative unless a dedicated case-study export
    is provided. Figures B/C are driven by real ablation outputs.
    """
    data = generate_demo_data()
    raw_results = ablation_raw.get("raw_results", [])
    if not raw_results:
        return data

    weights = (0.7, 0.3)
    uncertainty_max = max((r.get("uncertainty_mean", 0.0) for r in raw_results), default=1.0) or 1.0

    def build_condition_metrics(rows):
        if not rows:
            return {"RF": 0.0, "KG": 0.0, "AS": 0.0, "1-FAR": 0.0, r"1-$\sigma$": 0.0}

        rf = float(np.mean([r.get("s_spatial", 0.0) for r in rows]))
        kg = float(np.mean([
            weights[0] * r.get("s_spatial", 0.0) + weights[1] * r.get("s_temporal", 0.0)
            for r in rows
        ]))
        as_score = float(np.mean([
            1.0 if r.get("decision") == "WEAK" else 0.0
            for r in rows
        ]))
        far = float(np.mean([
            1.0 if r.get("is_false_advisory") else 0.0
            for r in rows
        ]))
        sigma = float(np.mean([r.get("uncertainty_mean", 0.0) for r in rows]))
        sigma_norm = min(max(sigma / uncertainty_max, 0.0), 1.0)

        return {
            "RF": rf,
            "KG": kg,
            "AS": as_score,
            "1-FAR": 1.0 - far,
            r"1-$\sigma$": 1.0 - sigma_norm
        }

    variant_name_map = {
        "A": "TRACE-Agent (Full)",
        "B": "No Arbitration (B)",
        "C": "No Temporal (C)"
    }
    conditions = [
        ("clean", "Clean"),
        ("spatial_corruption", "Spatial Fracture"),
        ("temporal_shift", "Temporal Fracture"),
        ("gaussian_noise", "Noise Flood")
    ]

    audit_variants = {}
    for variant_key, variant_label in variant_name_map.items():
        variant_rows = [r for r in raw_results if r.get("variant") == variant_key]
        audit_variants[variant_label] = {
            condition_key: build_condition_metrics([
                r for r in variant_rows if r.get("injection_type") == condition_key
            ])
            for condition_key, _ in conditions
        }

    data["audit_data"] = {
        "variants": audit_variants,
        "metrics": ["RF", "KG", "AS", "1-FAR", r"1-$\sigma$"],
        "phase_order": [key for key, _ in conditions],
        "phase_labels": [label for _, label in conditions]
    }

    variant_scores = {}
    for variant_key, variant_label in variant_name_map.items():
        rows = [r for r in raw_results if r.get("variant") == variant_key]
        if not rows:
            continue
        scores = np.array([r.get("s_t", 0.0) for r in rows], dtype=float)
        labels = np.array([0 if r.get("injection_type") == "clean" else 1 for r in rows], dtype=int)
        if variant_key == "A":
            data["s_t_scores"] = scores
            data["gt_unsafe"] = labels
        else:
            variant_scores[variant_label] = (scores, labels)

    data["variant_scores"] = variant_scores
    return data


# ═══════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TRACE-Agent Publication Figures")
    parser.add_argument("--output_dir", type=str, default="output/figures",
                        help="Output directory for figures")
    parser.add_argument("--format", type=str, default="pdf",
                        choices=["pdf", "svg", "png"],
                        help="Output format (default: pdf)")
    parser.add_argument("--kb_path", type=str, default="config/knowledge_base.json",
                        help="Path to knowledge base for variable mapping")
    parser.add_argument("--ablation_results", type=str, default=None,
                        help="Path to ablation_results.json for real data")
    args = parser.parse_args()

    # Load variable mapping from KB
    variable_mapping = None
    if Path(args.kb_path).exists():
        with open(args.kb_path, 'r') as f:
            kb = json.load(f)
        variable_mapping = kb.get("variable_mapping", {})

    # Use real ablation data if available
    data = None
    if args.ablation_results and Path(args.ablation_results).exists():
        print(f"[publish_plots] Loading ablation results: {args.ablation_results}")
        with open(args.ablation_results, 'r') as f:
            ablation_raw = json.load(f)
        data = transform_ablation_results(ablation_raw)

    generate_all_figures(
        data=data,
        output_dir=args.output_dir,
        variable_mapping=variable_mapping,
        fmt=args.format
    )
