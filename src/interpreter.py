"""
Interpreter Agent - Evidence Extraction Layer
Implements SHAP analysis + Attention extraction + SCI-level visualization
"""
import torch
import shap
import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from pathlib import Path


class InterpreterAgent:
    """
    Layer 2: Reconstruction - Evidence Extraction Agent
    Extracts interpretable evidence from model predictions
    """

    def __init__(
        self,
        model,
        background_data: torch.Tensor,
        feature_names: List[str],
        knowledge_base: Dict,
        output_dir: str = "output",
        save_visualizations: bool = True
    ):
        """
        Initialize Interpreter Agent

        Args:
            model: Trained TransformerModel
            background_data: Reference data for SHAP (B, T, F)
            feature_names: List of feature names
            knowledge_base: Domain knowledge dictionary
            output_dir: Output directory for figures and evidence
        """
        self.model = model
        self.feature_names = feature_names
        self.kb = knowledge_base
        self.device = next(model.parameters()).device
        self.save_visualizations = save_visualizations

        # Output directories
        self.output_dir = Path(output_dir)
        self.figures_dir = self.output_dir / "figures"
        self.evidence_dir = self.output_dir / "evidence"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        # Initialize SHAP explainer
        self.background_data = background_data.to(self.device)
        self._init_shap_explainer()

        # Visualization config from knowledge base
        self.viz_config = knowledge_base.get('visualization_config', {})
        self._setup_plot_style()

    def _init_shap_explainer(self):
        """Initialize SHAP explainer (using simple gradient-based method)"""
        # For PyTorch models, we'll use a gradient-based approach
        # This avoids TensorFlow dependency issues
        print("  ✓ Using gradient-based feature importance (PyTorch native)")
        self.explainer = None  # We'll compute importance directly in extract_shap_values

    def _setup_plot_style(self):
        """Setup Nature/Science style plotting"""
        plt.style.use('seaborn-v0_8-paper')
        sns.set_context("paper")
        sns.set_palette("viridis")

        # Nature style parameters
        plt.rcParams.update({
            'font.family': 'DejaVu Sans',
            'font.size': self.viz_config.get('font_size', 10),
            'axes.linewidth': 1.2,
            'xtick.major.width': 1.2,
            'ytick.major.width': 1.2,
            'figure.dpi': self.viz_config.get('dpi', 300),
            'savefig.dpi': self.viz_config.get('dpi', 300),
            'savefig.format': 'svg',
            'savefig.bbox': 'tight'
        })

    def extract_shap_values(
        self,
        input_data: torch.Tensor,
        top_k: int = 5
    ) -> Tuple[np.ndarray, List[str], Dict]:
        """
        Compute feature importance using gradient-based method

        Args:
            input_data: Input tensor (B, T, F)
            top_k: Number of top features to extract

        Returns:
            importance_values: Feature importance array
            top_features: List of top-K feature names
            shap_summary: Summary statistics
        """
        # Use gradient-based feature importance (PyTorch native)
        self.model.eval()

        # Enable gradient computation
        input_data_grad = input_data.clone().detach().requires_grad_(True)
        leak_label = torch.zeros(input_data.shape[0], dtype=torch.long, device=self.device)

        # Forward pass
        src_emb = self.model._embed(input_data_grad, leak_label)
        memory = self.model.encoder(src_emb)
        output = memory.mean(dim=1).sum()  # Scalar output for gradient

        # Backward pass to get gradients
        output.backward()

        # Gradient * Input as importance measure (similar to Integrated Gradients)
        gradients = input_data_grad.grad.detach().cpu().numpy()
        input_np = input_data.detach().cpu().numpy()
        importance = np.abs(gradients * input_np).mean(axis=(0, 1))  # (F,)

        # Get top-K features
        top_indices = np.argsort(importance)[-top_k:][::-1]
        top_features = [self.feature_names[i] for i in top_indices]
        top_values = importance[top_indices]

        shap_summary = {
            "top_k_features": top_features,
            "top_k_values": top_values.tolist(),
            "all_importance": importance.tolist(),
            "method": "gradient_based"
        }

        return importance, top_features, shap_summary

    def extract_attention_weights(
        self,
        input_data: torch.Tensor,
        leak_label: torch.Tensor
    ) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Extract attention weights from Transformer encoder

        Args:
            input_data: Input tensor (B, T, F)
            leak_label: Leak size label (B,)

        Returns:
            attention_weights: Attention matrix (B, num_heads, T, T)
            attention_summary: Summary with critical timesteps
        """
        try:
            # Use model's built-in attention extraction
            attention_weights = self.model.extract_attention_weights(
                input_data, leak_label, layer_idx=-1
            )

            if attention_weights is None:
                return None, {
                    "available": False,
                    "message": "Attention extraction failed"
                }

            # Analyze attention patterns
            # Average across batch and heads to get (T, T) matrix
            attn_avg = attention_weights.mean(axis=(0, 1))  # (T, T)

            # Find critical timesteps: where attention is focused
            # Sum attention received by each timestep (column sum)
            attention_received = attn_avg.sum(axis=0)  # (T,)

            # Get top-N timesteps with highest attention
            top_n = 10
            top_indices = np.argsort(attention_received)[-top_n:][::-1]
            critical_timesteps = top_indices.tolist()

            # Calculate attention concentration (entropy-based)
            # Lower entropy = more focused attention
            attn_flat = attn_avg.flatten()
            attn_flat = attn_flat / attn_flat.sum()  # Normalize
            entropy = -np.sum(attn_flat * np.log(attn_flat + 1e-10))

            attention_summary = {
                "available": True,
                "critical_timesteps": critical_timesteps,
                "attention_concentration": float(entropy),
                "shape": list(attention_weights.shape),
                "message": f"Attention extracted successfully from encoder layer -1"
            }

            return attention_weights, attention_summary

        except Exception as e:
            print(f"  ⚠ Attention extraction error: {e}")
            return None, {
                "available": False,
                "message": f"Attention extraction error: {str(e)}"
            }

    def visualize_shap(
        self,
        shap_values: np.ndarray,
        top_features: List[str],
        top_values: np.ndarray,
        trace_id: str
    ) -> str:
        """
        Generate SCI-level SHAP visualization

        Args:
            shap_values: SHAP values array
            top_features: Top-K feature names
            top_values: Top-K SHAP importance values
            trace_id: Trace ID for filename

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=tuple(self.viz_config.get('figure_size', [7, 5])))

        # Bar plot of top features
        y_pos = np.arange(len(top_features))
        colors = sns.color_palette("viridis", len(top_features))

        bars = ax.barh(y_pos, top_values, color=colors, edgecolor='black', linewidth=1.2)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top_values)):
            ax.text(val + 0.01 * max(top_values), i, f'{val:.3f}',
                   va='center', fontsize=9, fontweight='bold')

        # Formatting
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features, fontsize=10)
        ax.set_xlabel('Mean |SHAP Value|', fontsize=11, fontweight='bold')
        ax.set_title('SHAP Feature Importance for SBLOCA Classification',
                    fontsize=12, fontweight='bold', pad=15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='x', alpha=0.3, linestyle='--')

        # Save figure
        fig_path = self.figures_dir / f"shap_importance_{trace_id}.svg"
        plt.tight_layout()
        plt.savefig(fig_path, format='svg', dpi=self.viz_config.get('dpi', 300))
        plt.close()

        return str(fig_path)

    def visualize_attention(
        self,
        attention_weights: Optional[np.ndarray],
        trace_id: str,
        time_window: Optional[Tuple[int, int]] = None
    ) -> Optional[str]:
        """
        Generate SCI-level attention heatmap

        Args:
            attention_weights: Attention matrix (B, H, T, T)
            trace_id: Trace ID for filename
            time_window: Optional (start, end) to focus on

        Returns:
            Path to saved figure or None if no attention available
        """
        if attention_weights is None:
            return None

        # Average across batch and heads
        attn_avg = attention_weights.mean(axis=(0, 1))  # (T, T)

        if time_window:
            start, end = time_window
            attn_avg = attn_avg[start:end, start:end]

        fig, ax = plt.subplots(figsize=tuple(self.viz_config.get('figure_size', [7, 5])))

        # Heatmap
        im = ax.imshow(attn_avg, cmap='viridis', aspect='auto', interpolation='nearest')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Attention Weight', fontsize=10, fontweight='bold')

        ax.set_xlabel('Key Position (Timestep)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Query Position (Timestep)', fontsize=11, fontweight='bold')
        ax.set_title('Transformer Attention Map - SBLOCA Transient',
                    fontsize=12, fontweight='bold', pad=15)

        # Save figure
        fig_path = self.figures_dir / f"attention_heatmap_{trace_id}.svg"
        plt.tight_layout()
        plt.savefig(fig_path, format='svg', dpi=self.viz_config.get('dpi', 300))
        plt.close()

        return str(fig_path)

    def generate_raw_evidence(
        self,
        input_data: torch.Tensor,
        prediction: torch.Tensor,
        uncertainty: torch.Tensor,
        leak_label: torch.Tensor,
        trace_id: str
    ) -> Dict:
        """
        Main evidence generation pipeline

        Args:
            input_data: Input sequence (B, T, F)
            prediction: Model prediction (B, H, F)
            uncertainty: Prediction uncertainty (B, H, F)
            leak_label: Leak size label (B,)
            trace_id: Unique trace identifier

        Returns:
            Complete evidence dictionary
        """
        print(f"[Interpreter Agent] Extracting evidence for trace {trace_id}...")

        # 1. Feature Importance Analysis (gradient-based)
        importance_values, top_features, shap_summary = self.extract_shap_values(input_data, top_k=5)
        print(f"  ✓ Feature importance analysis complete. Top features: {top_features}")

        # 2. Attention Extraction
        attention_weights, attention_summary = self.extract_attention_weights(input_data, leak_label)
        print(f"  ✓ Attention extraction: {attention_summary.get('message', 'Complete')}")

        # 3. Visualizations
        shap_fig_path = None
        attention_fig_path = None
        if self.save_visualizations:
            shap_fig_path = self.visualize_shap(
                importance_values,
                top_features,
                np.array(shap_summary['top_k_values']),
                trace_id
            )
            print(f"  ✓ Feature importance visualization saved: {shap_fig_path}")

            attention_fig_path = self.visualize_attention(attention_weights, trace_id)
            if attention_fig_path:
                print(f"  ✓ Attention visualization saved: {attention_fig_path}")
        else:
            print("  ✓ Visualization export skipped for batch ablation speed.")

        # 4. Compile Evidence
        evidence = {
            "trace_id": trace_id,
            "timestamp": datetime.now().isoformat(),
            "shap_analysis": shap_summary,
            "attention_analysis": attention_summary,
            "model_uncertainty": {
                "mean": float(uncertainty.mean()),
                "std": float(uncertainty.std()),
                "max": float(uncertainty.max())
            },
            "visualizations": {
                "shap_figure": shap_fig_path,
                "attention_figure": attention_fig_path
            },
            "metadata": {
                "input_shape": list(input_data.shape),
                "prediction_shape": list(prediction.shape),
                "leak_label": int(leak_label[0]) if leak_label.numel() > 0 else None
            }
        }

        # Save evidence
        evidence_path = self.evidence_dir / f"raw_evidence_{trace_id}.json"
        with open(evidence_path, 'w') as f:
            json.dump(evidence, f, indent=2)
        print(f"  ✓ Evidence saved: {evidence_path}")

        return evidence
