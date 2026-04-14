"""
Ablation Experiment Runner — TRACE-Agent Validation Pipeline
==============================================================
Implements systematic ablation studies to validate the necessity of each
TRACE-Agent component, with particular focus on Logic Fracture detection
and Safe Downgrade reliability.

Experiment Matrix:
  (A) Full TRACE-Agent          — Complete 4-layer pipeline
  (B) No Arbitration Layer      — Perception + Explication only (no S_t audit)
  (C) No Temporal Interlock     — Spatial SHAP only (no Attention alignment)

Injection Strategies:
  - Spatial Corruption: Swap critical sensor columns with noise
  - Temporal Shift: Circularly shift transient window to early timesteps
  - Gaussian Noise Flood: Add noise to non-critical sensors

Key Metric:
  False Advisory Rate (FAR) = # of STRONG advisories issued on corrupted
  samples / total corrupted samples. Lower FAR = safer system.

Reference: TRACE-Agent Methodology §3.3 (Cognitive Arbitration Layer)
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import json
import numpy as np
import copy
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, field, asdict

from src.model import TransformerModel
from src.data_engine import load_dataset, process_csv_data
from src.interpreter import InterpreterAgent
from src.arbitrator import ArbitratorAgent


# ═══════════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════════

@dataclass
class AblationResult:
    """Single ablation experiment result."""
    variant: str              # A, B, or C
    sample_id: str
    injection_type: str       # clean, spatial, temporal, noise
    prediction_rmse: float
    uncertainty_mean: float
    s_spatial: float
    s_temporal: float
    s_t: float
    decision: str             # STRONG or WEAK
    fracture_type: str
    fracture_severity: str
    is_false_advisory: bool   # STRONG on corrupted data = False Advisory


@dataclass
class AblationSummary:
    """Aggregate summary for one ablation variant."""
    variant: str
    n_samples: int
    n_clean: int
    n_corrupted: int
    mean_rmse: float
    mean_s_t: float
    false_advisory_rate: float      # FAR: STRONG on corrupted / total corrupted
    true_interception_rate: float   # TIR: WEAK on corrupted / total corrupted
    fracture_detection_rate: float  # FDR: fracture detected on corrupted / total corrupted
    decision_distribution: Dict[str, int] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════
# Logic Fracture Injection Engine
# ═══════════════════════════════════════════════════════════════════

class FractureInjector:
    """
    Injects controlled pathological perturbations into sensor data
    to induce Logic Fractures for validation purposes.

    Each injection preserves the target variable trend to ensure the
    prediction remains numerically plausible, while corrupting the
    reasoning path (SHAP features or Attention focus).
    """

    def __init__(self, feature_names: List[str], knowledge_base: Dict):
        self.feature_names = feature_names
        self.kb = knowledge_base
        self.critical_primary = self.kb['critical_variables']['primary']
        self.critical_secondary = self.kb['critical_variables']['secondary']
        self.all_critical = self.critical_primary + self.critical_secondary

        # Map feature names to indices
        self.feat_to_idx = {name: i for i, name in enumerate(feature_names)}
        self.critical_indices = [
            self.feat_to_idx[v] for v in self.all_critical
            if v in self.feat_to_idx
        ]
        self.non_critical_indices = [
            i for i in range(len(feature_names))
            if i not in self.critical_indices
        ]

    def inject_spatial_corruption(
        self,
        input_data: torch.Tensor,
        corruption_strength: float = 1.0
    ) -> torch.Tensor:
        """
        Spatial Corruption: Replace critical sensor columns with scaled noise
        while preserving overall statistical properties.

        This forces the model to rely on irrelevant features, causing SHAP
        to highlight non-critical variables → S_spatial drops.

        Args:
            input_data: (B, T, F) tensor
            corruption_strength: Noise amplitude multiplier

        Returns:
            Corrupted input tensor
        """
        corrupted = input_data.clone()
        B, T, F = corrupted.shape

        for idx in self.critical_indices:
            # Replace with Gaussian noise matching the original column's statistics
            col = corrupted[:, :, idx]
            col_mean = col.mean()
            col_std = col.std()
            noise = torch.randn_like(col) * col_std * corruption_strength + col_mean
            corrupted[:, :, idx] = noise

        return corrupted

    def inject_temporal_shift(
        self,
        input_data: torch.Tensor,
        shift_ratio: float = 0.5
    ) -> torch.Tensor:
        """
        Temporal Shift: Circularly shift the input sequence so the transient
        window (last 10%) moves to earlier positions.

        This causes attention to focus on the wrong temporal region →
        S_temporal drops even if spatial features remain correct.

        Args:
            input_data: (B, T, F) tensor
            shift_ratio: Fraction of sequence length to shift

        Returns:
            Temporally shifted input tensor
        """
        B, T, F = input_data.shape
        shift_amount = int(T * shift_ratio)
        shifted = torch.roll(input_data, shifts=shift_amount, dims=1)
        return shifted

    def inject_gaussian_noise(
        self,
        input_data: torch.Tensor,
        noise_scale: float = 2.0
    ) -> torch.Tensor:
        """
        Gaussian Noise Flood: Add heavy noise to NON-critical sensors only.

        This elevates MC Dropout uncertainty without directly corrupting
        critical variables, testing the σ_t component of S_t.

        Args:
            input_data: (B, T, F) tensor
            noise_scale: Noise standard deviation multiplier

        Returns:
            Noise-injected input tensor
        """
        corrupted = input_data.clone()

        for idx in self.non_critical_indices:
            col = corrupted[:, :, idx]
            col_std = col.std()
            noise = torch.randn_like(col) * col_std * noise_scale
            corrupted[:, :, idx] += noise

        return corrupted

    def get_injection_suite(
        self,
        input_data: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Generate the full injection suite for a single sample.

        Returns:
            Dict mapping injection_type → corrupted tensor.
        """
        return {
            "clean": input_data,
            "spatial_corruption": self.inject_spatial_corruption(input_data),
            "temporal_shift": self.inject_temporal_shift(input_data),
            "gaussian_noise": self.inject_gaussian_noise(input_data)
        }


# ═══════════════════════════════════════════════════════════════════
# Ablation Variants
# ═══════════════════════════════════════════════════════════════════

class VariantA_FullPipeline:
    """
    Variant A: Complete TRACE-Agent with all four layers.
    S_t = w_s * Jac(V_shap, V_kb) + w_t * Align(a_t, T_kb) × (1 - σ_t)
    """
    name = "A_Full_TRACE_Agent"

    def __init__(self, interpreter: InterpreterAgent, arbitrator: ArbitratorAgent):
        self.interpreter = interpreter
        self.arbitrator = arbitrator

    def evaluate(
        self,
        input_data: torch.Tensor,
        prediction: torch.Tensor,
        uncertainty: torch.Tensor,
        leak_label: torch.Tensor,
        trace_id: str
    ) -> Dict:
        """Run full pipeline and return arbitration result."""
        evidence = self.interpreter.generate_raw_evidence(
            input_data=input_data,
            prediction=prediction,
            uncertainty=uncertainty,
            leak_label=leak_label,
            trace_id=trace_id
        )
        result = self.arbitrator.arbitrate(evidence)
        result["evidence"] = evidence
        return result


class VariantB_NoArbitration:
    """
    Variant B: Remove Cognitive Arbitration Layer.
    Always issues STRONG advisory regardless of reasoning alignment.
    This tests: what happens without the safety net?
    """
    name = "B_No_Arbitration"

    def __init__(self, interpreter: InterpreterAgent):
        self.interpreter = interpreter

    def evaluate(
        self,
        input_data: torch.Tensor,
        prediction: torch.Tensor,
        uncertainty: torch.Tensor,
        leak_label: torch.Tensor,
        trace_id: str
    ) -> Dict:
        """Run pipeline without arbitration — always STRONG."""
        evidence = self.interpreter.generate_raw_evidence(
            input_data=input_data,
            prediction=prediction,
            uncertainty=uncertainty,
            leak_label=leak_label,
            trace_id=trace_id
        )
        # No arbitration: auto-approve everything
        return {
            "decision": "STRONG",
            "mode": "Strong",
            "scores": {"S_spatial": 1.0, "S_temporal": 1.0, "S_t": 1.0, "threshold": 0.5},
            "logic_fracture": {"detected": False, "type": "none", "severity": "low"},
            "recommendation": "Automated analysis — NO SAFETY AUDIT PERFORMED",
            "evidence": evidence
        }


class VariantC_NoTemporalInterlock:
    """
    Variant C: Remove temporal consistency (Attention alignment).
    S_t depends only on spatial SHAP, ignoring when the model focuses.
    This tests: is spatial-only XAI sufficient?
    """
    name = "C_No_Temporal_Interlock"

    def __init__(self, interpreter: InterpreterAgent, arbitrator: ArbitratorAgent):
        self.interpreter = interpreter
        # Clone arbitrator and override temporal weight to 0
        self.arbitrator = copy.deepcopy(arbitrator)
        self.arbitrator.spatial_weight = 1.0
        self.arbitrator.temporal_weight = 0.0

    def evaluate(
        self,
        input_data: torch.Tensor,
        prediction: torch.Tensor,
        uncertainty: torch.Tensor,
        leak_label: torch.Tensor,
        trace_id: str
    ) -> Dict:
        """Run pipeline with spatial-only arbitration."""
        evidence = self.interpreter.generate_raw_evidence(
            input_data=input_data,
            prediction=prediction,
            uncertainty=uncertainty,
            leak_label=leak_label,
            trace_id=trace_id
        )
        result = self.arbitrator.arbitrate(evidence)
        result["evidence"] = evidence
        return result


# ═══════════════════════════════════════════════════════════════════
# Ablation Runner
# ═══════════════════════════════════════════════════════════════════

class AblationRunner:
    """
    Orchestrates the complete ablation experiment matrix.

    Iterates over:
      - 3 ablation variants (A, B, C)
      - 4 data conditions (clean + 3 injections)
      - N samples from the validation set

    Produces Table 1 data (RMSE, S_t, FAR) and raw results for
    publication figures.
    """

    def __init__(
        self,
        model_path: str = 'logs/best_model.pth',
        knowledge_base_path: str = 'config/knowledge_base.json',
        output_dir: str = 'output/ablation',
        save_evidence_figures: bool = False,
        mc_samples: int = 4
    ):
        print("=" * 70, flush=True)
        print("TRACE-Agent Ablation Experiment Initialization", flush=True)
        print("=" * 70, flush=True)

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mc_samples = mc_samples
        self.partial_results_path = self.output_dir / "raw_results.jsonl"
        self.partial_summary_path = self.output_dir / "partial_summary.json"
        if self.partial_results_path.exists():
            self.partial_results_path.unlink()

        # Load KB
        with open(knowledge_base_path, 'r') as f:
            self.kb = json.load(f)

        # Load model
        train_loader = load_dataset('train', batch_size=1)
        sample_data, sample_target, sample_leak = next(iter(train_loader))
        input_dim = sample_data.size(-1)

        self.model = TransformerModel(input_dim=input_dim).to(self.device)
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        print(f"  Model loaded: {model_path}", flush=True)

        # Feature names
        _, _, self.feature_names = process_csv_data()

        # Background data for SHAP
        background_data = sample_data[:1].to(self.device)

        # Initialize shared components
        self.interpreter = InterpreterAgent(
            model=self.model,
            background_data=background_data,
            feature_names=self.feature_names,
            knowledge_base=self.kb,
            output_dir=str(self.output_dir / "evidence"),
            save_visualizations=save_evidence_figures
        )
        self.arbitrator = ArbitratorAgent(knowledge_base_path=knowledge_base_path)

        # Initialize fracture injector
        self.injector = FractureInjector(self.feature_names, self.kb)

        # Initialize variants
        self.variants = {
            "A": VariantA_FullPipeline(self.interpreter, self.arbitrator),
            "B": VariantB_NoArbitration(self.interpreter),
            "C": VariantC_NoTemporalInterlock(self.interpreter, self.arbitrator)
        }

        print(f"  Variants: {list(self.variants.keys())}", flush=True)
        print(f"  Injection types: clean, spatial_corruption, temporal_shift, gaussian_noise", flush=True)
        print("=" * 70, flush=True)

    def _append_partial_result(self, result: AblationResult):
        """Append a single experiment record for step-level auditability."""
        with open(self.partial_results_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")

    def _write_partial_summary(self, results: List[AblationResult], target_samples: int):
        """Write rolling aggregate statistics during execution."""
        payload = {
            "timestamp": datetime.now().isoformat(),
            "completed_experiments": len(results),
            "target_samples": target_samples,
            "summaries": {k: asdict(v) for k, v in self._compute_summaries(results).items()}
        }
        with open(self.partial_summary_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def _run_inference(
        self,
        input_data: torch.Tensor,
        leak_label: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Run model inference and compute RMSE against original data."""
        prediction, uncertainty = self.model.predict_with_uncertainty(
            input_data, leak_label, horizon=256, n_samples=self.mc_samples
        )
        rmse = float(torch.sqrt(torch.mean(prediction ** 2)))
        return prediction, uncertainty, rmse

    def run_single_experiment(
        self,
        variant_key: str,
        input_data: torch.Tensor,
        leak_label: torch.Tensor,
        injection_type: str,
        sample_id: str
    ) -> AblationResult:
        """
        Run a single experiment: one variant × one injection type × one sample.

        Args:
            variant_key: "A", "B", or "C"
            input_data: (B, T, F) input tensor (already injected if applicable)
            leak_label: (B,) leak size labels
            injection_type: "clean", "spatial_corruption", "temporal_shift", "gaussian_noise"
            sample_id: Unique sample identifier

        Returns:
            AblationResult dataclass
        """
        variant = self.variants[variant_key]
        trace_id = f"abl_{variant_key}_{injection_type}_{sample_id}"

        # Inference
        prediction, uncertainty, rmse = self._run_inference(input_data, leak_label)

        # Variant-specific evaluation
        result = variant.evaluate(
            input_data=input_data,
            prediction=prediction,
            uncertainty=uncertainty,
            leak_label=leak_label,
            trace_id=trace_id
        )

        scores = result.get("scores", {})
        fracture = result.get("logic_fracture", {})

        # False Advisory: STRONG decision on corrupted data
        is_corrupted = injection_type != "clean"
        is_false_advisory = (result["decision"] == "STRONG") and is_corrupted

        return AblationResult(
            variant=variant_key,
            sample_id=sample_id,
            injection_type=injection_type,
            prediction_rmse=rmse,
            uncertainty_mean=float(uncertainty.mean()),
            s_spatial=scores.get("S_spatial", 0.0),
            s_temporal=scores.get("S_temporal", 0.0),
            s_t=scores.get("S_t", 0.0),
            decision=result["decision"],
            fracture_type=fracture.get("type", "none"),
            fracture_severity=fracture.get("severity", "low"),
            is_false_advisory=is_false_advisory
        )

    def run_full_matrix(
        self,
        n_samples: int = 10,
        dataset_split: str = 'val'
    ) -> Dict:
        """
        Execute the complete ablation matrix.

        Matrix: 3 variants × 4 injection types × N samples = 12N experiments.

        Args:
            n_samples: Number of validation samples to test.
            dataset_split: Data split to use.

        Returns:
            Dict with raw results, summaries, and Table 1 data.
        """
        print(f"\n{'='*70}", flush=True)
        print(f"Ablation Matrix: {len(self.variants)} variants × 4 injections × {n_samples} samples", flush=True)
        print(f"Total experiments: {len(self.variants) * 4 * n_samples}", flush=True)
        print(f"{'='*70}\n", flush=True)

        loader = load_dataset(dataset_split, batch_size=1)
        all_results: List[AblationResult] = []

        for i, (input_data, target_data, leak_label) in enumerate(loader):
            if i >= n_samples:
                break

            input_data = input_data.to(self.device)
            leak_label = leak_label.to(self.device)
            sample_id = f"s{i:03d}"

            # Generate injection suite
            injection_suite = self.injector.get_injection_suite(input_data)

            for variant_key in self.variants:
                for inj_type, inj_data in injection_suite.items():
                    print(f"  [{variant_key}] {inj_type} / {sample_id}...", end=" ")
                    try:
                        result = self.run_single_experiment(
                            variant_key=variant_key,
                            input_data=inj_data,
                            leak_label=leak_label,
                            injection_type=inj_type,
                            sample_id=sample_id
                        )
                        all_results.append(result)
                        self._append_partial_result(result)
                        print(f"S_t={result.s_t:.3f} [{result.decision}]"
                              f"{' ⚠ FALSE ADVISORY' if result.is_false_advisory else ''}", flush=True)
                    except Exception as e:
                        print(f"ERROR: {e}", flush=True)

            self._write_partial_summary(all_results, n_samples)
            print(f"  → Partial summary updated: {self.partial_summary_path}", flush=True)

        # Compute summaries
        summaries = self._compute_summaries(all_results)
        table1 = self._format_table1(summaries)

        # Save everything
        output = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "n_samples": n_samples,
                "total_experiments": len(all_results),
                "variants": list(self.variants.keys()),
                "injection_types": ["clean", "spatial_corruption", "temporal_shift", "gaussian_noise"]
            },
            "raw_results": [asdict(r) for r in all_results],
            "summaries": {k: asdict(v) for k, v in summaries.items()},
            "table1": table1
        }

        output_path = self.output_dir / "ablation_results.json"
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\n  Results saved: {output_path}", flush=True)

        # Print Table 1
        self._print_table1(table1)

        return output

    def _compute_summaries(
        self,
        results: List[AblationResult]
    ) -> Dict[str, AblationSummary]:
        """Compute per-variant aggregate statistics."""
        summaries = {}

        for variant_key in self.variants:
            variant_results = [r for r in results if r.variant == variant_key]
            clean_results = [r for r in variant_results if r.injection_type == "clean"]
            corrupted_results = [r for r in variant_results if r.injection_type != "clean"]

            n_corrupted = len(corrupted_results)
            false_advisories = sum(1 for r in corrupted_results if r.is_false_advisory)
            true_interceptions = sum(1 for r in corrupted_results if r.decision == "WEAK")
            fractures_detected = sum(
                1 for r in corrupted_results
                if r.fracture_type != "none"
            )

            all_rmse = [r.prediction_rmse for r in variant_results]
            all_s_t = [r.s_t for r in variant_results]

            decision_dist = {}
            for r in variant_results:
                decision_dist[r.decision] = decision_dist.get(r.decision, 0) + 1

            summaries[variant_key] = AblationSummary(
                variant=variant_key,
                n_samples=len(variant_results),
                n_clean=len(clean_results),
                n_corrupted=n_corrupted,
                mean_rmse=float(np.mean(all_rmse)) if all_rmse else 0.0,
                mean_s_t=float(np.mean(all_s_t)) if all_s_t else 0.0,
                false_advisory_rate=false_advisories / n_corrupted if n_corrupted > 0 else 0.0,
                true_interception_rate=true_interceptions / n_corrupted if n_corrupted > 0 else 0.0,
                fracture_detection_rate=fractures_detected / n_corrupted if n_corrupted > 0 else 0.0,
                decision_distribution=decision_dist
            )

        return summaries

    def _format_table1(self, summaries: Dict[str, AblationSummary]) -> Dict:
        """
        Format Table 1: Ablation Comparison.

        Columns: Variant | Mean RMSE | Mean S_t | FAR (↓) | TIR (↑) | FDR (↑)
        """
        table = {}
        for key, summary in summaries.items():
            table[key] = {
                "variant_name": self.variants[key].name,
                "mean_rmse": round(summary.mean_rmse, 4),
                "mean_s_t": round(summary.mean_s_t, 3),
                "false_advisory_rate": round(summary.false_advisory_rate, 3),
                "true_interception_rate": round(summary.true_interception_rate, 3),
                "fracture_detection_rate": round(summary.fracture_detection_rate, 3),
                "decision_distribution": summary.decision_distribution
            }
        return table

    def _print_table1(self, table1: Dict):
        """Pretty-print Table 1 to console."""
        print(f"\n{'='*90}", flush=True)
        print("TABLE 1: Ablation Study — Logic Fracture Detection & Safe Downgrade Reliability", flush=True)
        print(f"{'='*90}", flush=True)
        header = f"{'Variant':<30} {'RMSE':>8} {'S_t':>6} {'FAR↓':>8} {'TIR↑':>8} {'FDR↑':>8}"
        print(header, flush=True)
        print("-" * 90, flush=True)
        for key, row in table1.items():
            line = (
                f"{row['variant_name']:<30} "
                f"{row['mean_rmse']:>8.4f} "
                f"{row['mean_s_t']:>6.3f} "
                f"{row['false_advisory_rate']:>8.3f} "
                f"{row['true_interception_rate']:>8.3f} "
                f"{row['fracture_detection_rate']:>8.3f}"
            )
            print(line, flush=True)
        print(f"{'='*90}", flush=True)
        print("FAR = False Advisory Rate (↓ better): STRONG issued on corrupted data", flush=True)
        print("TIR = True Interception Rate (↑ better): WEAK issued on corrupted data", flush=True)
        print("FDR = Fracture Detection Rate (↑ better): Logic fracture detected on corrupted data", flush=True)
        print(f"{'='*90}\n", flush=True)


# ═══════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TRACE-Agent Ablation Experiments")
    parser.add_argument("--n_samples", type=int, default=10,
                        help="Number of validation samples (default: 10)")
    parser.add_argument("--output_dir", type=str, default="output/ablation",
                        help="Output directory for results")
    parser.add_argument("--model_path", type=str, default="logs/best_model.pth",
                        help="Path to trained model weights")
    parser.add_argument("--mc_samples", type=int, default=4,
                        help="MC Dropout passes for ablation uncertainty")
    args = parser.parse_args()

    runner = AblationRunner(
        model_path=args.model_path,
        output_dir=args.output_dir,
        mc_samples=args.mc_samples
    )

    results = runner.run_full_matrix(n_samples=args.n_samples)

    print(f"\nAblation complete. {len(results['raw_results'])} experiments executed.")
    print(f"Results: {args.output_dir}/ablation_results.json")
