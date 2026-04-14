"""
Orchestrator Agent - Multi-Agent Coordination Layer
Coordinates all agents and generates complete interpretability reports
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from src.model import TransformerModel
from src.interpreter import InterpreterAgent
from src.arbitrator import ArbitratorAgent
from src.agents.vis_agents import SHAPVisAgent, AttentionVisAgent
from src.report_generator import ReportGenerator
from src.data_engine import load_dataset, process_csv_data


class OrchestratorAgent:
    """
    Layer 4: Synthesis - Multi-Agent Orchestrator
    Coordinates the complete TRACE-Agent pipeline
    """

    def __init__(
        self,
        model_path: str = 'logs/best_model.pth',
        knowledge_base_path: str = 'config/knowledge_base.json',
        output_dir: str = 'output'
    ):
        """
        Initialize Orchestrator Agent

        Args:
            model_path: Path to trained model
            knowledge_base_path: Path to knowledge base JSON
            output_dir: Output directory for all artifacts
        """
        print("="*70)
        print("TRACE-Agent System Initialization")
        print("="*70)

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")

        # Load knowledge base
        with open(knowledge_base_path, 'r') as f:
            self.kb = json.load(f)
        print(f"✓ Knowledge base loaded: {knowledge_base_path}")

        # Load model
        train_loader = load_dataset('train', batch_size=1)
        sample_data, sample_target, sample_leak = next(iter(train_loader))
        input_dim = sample_data.size(-1)

        self.model = TransformerModel(input_dim=input_dim).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        print(f"✓ Model loaded: {model_path}")

        # Get feature names
        _, _, self.feature_names = process_csv_data()
        print(f"✓ Feature names loaded: {len(self.feature_names)} features")

        # Initialize agents
        background_data = sample_data[:1].to(self.device)  # Use first sample as background

        self.interpreter = InterpreterAgent(
            model=self.model,
            background_data=background_data,
            feature_names=self.feature_names,
            knowledge_base=self.kb,
            output_dir=output_dir
        )
        print("✓ Interpreter Agent initialized")

        self.arbitrator = ArbitratorAgent(knowledge_base_path=knowledge_base_path)
        print("✓ Arbitrator Agent initialized")

        self.shap_vis_agent = SHAPVisAgent(knowledge_base=self.kb)
        print("✓ SHAP Visualization Agent initialized")

        self.attention_vis_agent = AttentionVisAgent(knowledge_base=self.kb)
        print("✓ Attention Visualization Agent initialized")

        self.report_generator = ReportGenerator(
            knowledge_base=self.kb,
            output_dir=os.path.join(output_dir, 'report')
        )
        print("✓ Report Generator initialized")

        # Output directories
        self.output_dir = Path(output_dir)
        self.trace_dir = self.output_dir / "traces"
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        print("="*70)
        print("TRACE-Agent System Ready")
        print("="*70)

    def run_complete_pipeline(
        self,
        input_data: torch.Tensor,
        leak_label: torch.Tensor,
        trace_id: Optional[str] = None
    ) -> Dict:
        """
        Execute complete TRACE-Agent pipeline

        Args:
            input_data: Input sequence (B, T, F)
            leak_label: Leak size label (B,)
            trace_id: Optional trace identifier

        Returns:
            Complete trace object with all results
        """
        if trace_id is None:
            trace_id = str(uuid.uuid4())[:8]

        print("\n" + "="*70)
        print(f"TRACE-Agent Pipeline Execution - Trace ID: {trace_id}")
        print("="*70)

        trace_object = {
            "trace_id": trace_id,
            "timestamp": datetime.now().isoformat(),
            "pipeline_stages": {}
        }

        # ===== LAYER 1: PERCEPTION =====
        print("\n[Layer 1: PERCEPTION] Running model inference...")
        stage_start = datetime.now()

        with torch.no_grad():
            prediction, uncertainty = self.model.predict_with_uncertainty(
                input_data,
                leak_label,
                horizon=256,
                n_samples=20
            )

        perception_result = {
            "prediction_shape": list(prediction.shape),
            "uncertainty_mean": float(uncertainty.mean()),
            "uncertainty_std": float(uncertainty.std()),
            "uncertainty_max": float(uncertainty.max()),
            "duration_seconds": (datetime.now() - stage_start).total_seconds()
        }
        trace_object["pipeline_stages"]["perception"] = perception_result
        print(f"  ✓ Prediction complete. Uncertainty: {perception_result['uncertainty_mean']:.4f}")

        # ===== LAYER 2: RECONSTRUCTION (Evidence Extraction) =====
        print("\n[Layer 2: RECONSTRUCTION] Extracting evidence...")
        stage_start = datetime.now()

        evidence = self.interpreter.generate_raw_evidence(
            input_data=input_data,
            prediction=prediction,
            uncertainty=uncertainty,
            leak_label=leak_label,
            trace_id=trace_id
        )

        evidence["duration_seconds"] = (datetime.now() - stage_start).total_seconds()
        trace_object["pipeline_stages"]["reconstruction"] = evidence
        print(f"  ✓ Evidence extraction complete ({evidence['duration_seconds']:.2f}s)")

        # ===== LAYER 3: ARBITRATION (Cognitive Validation) =====
        print("\n[Layer 3: ARBITRATION] Validating evidence consistency...")
        stage_start = datetime.now()

        arbitration_result = self.arbitrator.arbitrate(evidence)

        arbitration_result["duration_seconds"] = (datetime.now() - stage_start).total_seconds()
        trace_object["pipeline_stages"]["arbitration"] = arbitration_result
        print(f"  ✓ Arbitration complete ({arbitration_result['duration_seconds']:.2f}s)")
        print(f"  → Decision: {arbitration_result['decision']} ({arbitration_result['mode']} mode)")
        print(f"  → S_t = {arbitration_result['scores']['S_t']:.3f}")

        # ===== LAYER 4: SYNTHESIS (Visualization Interpretation) =====
        print("\n[Layer 4: SYNTHESIS] Generating interpretations...")
        stage_start = datetime.now()

        # SHAP Visualization Interpretation
        shap_interpretation = self.shap_vis_agent.interpret_shap_figure(
            figure_path=evidence['visualizations']['shap_figure'],
            evidence=evidence,
            trace_id=trace_id
        )

        # Attention Visualization Interpretation
        attention_interpretation = self.attention_vis_agent.interpret_attention_figure(
            figure_path=evidence['visualizations']['attention_figure'],
            evidence=evidence,
            arbitration_result=arbitration_result,
            trace_id=trace_id
        )

        synthesis_result = {
            "shap_interpretation": shap_interpretation,
            "attention_interpretation": attention_interpretation,
            "duration_seconds": (datetime.now() - stage_start).total_seconds()
        }
        trace_object["pipeline_stages"]["synthesis"] = synthesis_result
        print(f"  ✓ Interpretation generation complete ({synthesis_result['duration_seconds']:.2f}s)")

        # ===== REPORT GENERATION =====
        print("\n[REPORT GENERATION] Creating comprehensive report...")
        stage_start = datetime.now()

        report_paths = self.report_generator.generate_complete_report(
            trace_id=trace_id,
            evidence=evidence,
            arbitration_result=arbitration_result,
            shap_interpretation=shap_interpretation,
            attention_interpretation=attention_interpretation,
            trace_object=trace_object
        )

        trace_object["report_paths"] = report_paths
        trace_object["total_duration_seconds"] = sum(
            stage.get("duration_seconds", 0)
            for stage in trace_object["pipeline_stages"].values()
            if isinstance(stage, dict)
        )

        print(f"  ✓ Report generation complete")
        print(f"  → Markdown: {report_paths.get('markdown', 'N/A')}")
        print(f"  → LaTeX: {report_paths.get('latex', 'N/A')}")

        # Save complete trace object
        trace_path = self.trace_dir / f"trace_object_{trace_id}.json"
        with open(trace_path, 'w') as f:
            json.dump(trace_object, f, indent=2)
        print(f"  ✓ Trace object saved: {trace_path}")

        print("\n" + "="*70)
        print(f"Pipeline Complete - Total Duration: {trace_object['total_duration_seconds']:.2f}s")
        print("="*70)

        return trace_object

    def run_batch_analysis(
        self,
        dataset_split: str = 'val',
        num_samples: int = 5
    ) -> list:
        """
        Run pipeline on multiple samples

        Args:
            dataset_split: 'train' or 'val'
            num_samples: Number of samples to process

        Returns:
            List of trace objects
        """
        print(f"\n{'='*70}")
        print(f"Batch Analysis: {num_samples} samples from {dataset_split} set")
        print(f"{'='*70}")

        loader = load_dataset(dataset_split, batch_size=1)
        results = []

        for i, (input_data, _, leak_label) in enumerate(loader):
            if i >= num_samples:
                break

            input_data = input_data.to(self.device)
            leak_label = leak_label.to(self.device)

            trace_object = self.run_complete_pipeline(
                input_data=input_data,
                leak_label=leak_label,
                trace_id=f"batch_{i+1:03d}"
            )

            results.append(trace_object)

        print(f"\n{'='*70}")
        print(f"Batch Analysis Complete: {len(results)} samples processed")
        print(f"{'='*70}")

        return results


def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("TRACE-Agent: Evidence-Driven Interpretability for Nuclear Safety")
    print("="*70)

    # Initialize orchestrator
    orchestrator = OrchestratorAgent(
        model_path='logs/best_model.pth',
        knowledge_base_path='config/knowledge_base.json',
        output_dir='output'
    )

    # Load test data
    test_loader = load_dataset('val', batch_size=1)
    sample_input, _, sample_leak = next(iter(test_loader))
    sample_input = sample_input.to(orchestrator.device)
    sample_leak = sample_leak.to(orchestrator.device)

    # Run complete pipeline
    result = orchestrator.run_complete_pipeline(
        input_data=sample_input,
        leak_label=sample_leak
    )

    print("\n" + "="*70)
    print("EXECUTION SUMMARY")
    print("="*70)
    print(f"Trace ID: {result['trace_id']}")
    print(f"Decision: {result['pipeline_stages']['arbitration']['decision']}")
    print(f"Mode: {result['pipeline_stages']['arbitration']['mode']}")
    print(f"S_t Score: {result['pipeline_stages']['arbitration']['scores']['S_t']:.3f}")
    print(f"Total Duration: {result['total_duration_seconds']:.2f}s")
    print(f"\nReports Generated:")
    for fmt, path in result['report_paths'].items():
        print(f"  - {fmt.upper()}: {path}")
    print("="*70)


if __name__ == "__main__":
    main()
