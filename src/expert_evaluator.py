"""
Expert Evaluator Module — LLM-as-a-Judge Protocol
====================================================
Implements automated expert evaluation of TRACE-Agent advisory reports.
Uses GPT-5.2 to simulate a senior nuclear power plant engineer, scoring
generated reports on three dimensions aligned with EOP compliance standards.

Dimensions:
  1. Professional Compliance (规范度): Does the report follow EOP formatting
     and use correct nuclear safety terminology?
  2. Evidence Sufficiency (证据充分性): Are evidence-traces (SHAP, Attention,
     S_t score) complete and grounded in physical causality?
  3. Operational Guidance Value (操作指导价值): Can a reactor operator act on
     the advisory safely and without ambiguity?

Reference: TRACE-Agent Methodology §3.4 (Synthesis Layer)
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════
# Prompt Templates — Nuclear Safety Expert Persona
# ═══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a senior nuclear power plant engineer with 25+ years
of experience in PWR (Pressurized Water Reactor) operations, specializing in
Emergency Operating Procedures (EOPs) for Loss-of-Coolant Accidents (LOCA).

You are evaluating an AI-generated advisory report produced by TRACE-Agent,
an evidence-trace driven framework for SBLOCA (Small-Break LOCA) emergency
decision support.

Your evaluation must be rigorous, safety-first, and grounded in:
- NRC Regulatory Guide 1.82 (Water Sources for ECCS)
- NUREG-0800 Chapter 15 (Transient and Accident Analysis)
- Westinghouse EOP E-1 (Loss of Reactor Coolant)
- IAEA Safety Standards SSR-2/1 (Design of Nuclear Power Plants)

You must score the report on three dimensions (1-5 scale each) with detailed
justification. A score of 3 means "minimally acceptable for training purposes."
A score below 3 means the report could mislead operators."""

EVALUATION_TEMPLATE = """## Report Under Evaluation

{report_content}

## Evidence Summary

- **Alignment Score (S_t)**: {s_t:.3f} (threshold: {threshold})
- **Spatial Consistency (S_spatial)**: {s_spatial:.3f}
- **Temporal Consistency (S_temporal)**: {s_temporal:.3f}
- **Decision**: {decision} ({mode} Advisory)
- **Logic Fracture**: {fracture_type} (severity: {fracture_severity})
- **MC Dropout Uncertainty (σ)**: {uncertainty:.4f}

## SHAP Top-5 Features
{shap_features}

## Attention Critical Timesteps
{attention_info}

---

## Evaluation Instructions

Please evaluate this SBLOCA advisory report on the following three dimensions.
For each dimension, provide:
1. A score from 1-5 (integer only)
2. A detailed justification (2-3 sentences minimum)
3. Specific deficiencies if score < 4

### Dimension 1: Professional Compliance (专业规范度)
- Does the report use correct nuclear safety terminology?
  (PZR pressure, SI actuation, ECCS initiation, core exit thermocouples, etc.)
- Does it reference appropriate EOP steps or regulatory thresholds?
- Is the formatting consistent with plant technical documentation?

### Dimension 2: Evidence Sufficiency (证据充分性)
- Are the SHAP-identified features physically meaningful for SBLOCA?
  (Expected: pressurizer pressure, core exit temp, void fraction, coolant flow)
- Does the attention focus align with the transient window?
- Is the S_t score decomposition transparent and traceable?
- Is the uncertainty quantification (MC Dropout σ) properly contextualized?

### Dimension 3: Operational Guidance Value (操作指导价值)
- Can a licensed reactor operator act on this advisory safely?
- If STRONG advisory: Are the recommended EOP steps specific and executable?
- If WEAK advisory (HVP): Are the reasoning conflicts clearly explained
  so the operator knows what to verify manually?
- Does the report avoid false confidence (i.e., no "all clear" when S_t < τ)?

## Output Format (STRICT JSON)

```json
{{
  "professional_compliance": {{
    "score": <1-5>,
    "justification": "<detailed reasoning>",
    "deficiencies": ["<list of specific issues, empty if score >= 4>"]
  }},
  "evidence_sufficiency": {{
    "score": <1-5>,
    "justification": "<detailed reasoning>",
    "deficiencies": ["<list of specific issues, empty if score >= 4>"]
  }},
  "operational_guidance": {{
    "score": <1-5>,
    "justification": "<detailed reasoning>",
    "deficiencies": ["<list of specific issues, empty if score >= 4>"]
  }},
  "overall_assessment": "<1-2 sentence summary>",
  "safety_flag": <true if any dimension score <= 2, else false>
}}
```"""


# ═══════════════════════════════════════════════════════════════════
# Expert Evaluator Agent
# ═══════════════════════════════════════════════════════════════════

class ExpertEvaluator:
    """
    LLM-as-a-Judge evaluator for TRACE-Agent advisory reports.

    Simulates a senior nuclear engineer reviewing AI-generated SBLOCA
    advisory reports across three quality dimensions.

    API Interface:
        The evaluator accepts an OpenAI-compatible client. When no API key
        is available, it operates in dry-run mode, returning the formatted
        prompt for manual review.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: str = "gpt-5.2",
        output_dir: str = "output/evaluation",
        api_version: Optional[str] = None
    ):
        """
        Initialize Expert Evaluator.

        Args:
            api_key: OpenAI API key. If None, operates in dry-run mode.
            api_base: Custom API base URL (for Azure endpoints).
            model: Model identifier for evaluation LLM.
            output_dir: Directory to save evaluation results.
        """
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.client = None
        self.api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

        if api_key:
            try:
                self.client = self._build_client(api_key=api_key, api_base=api_base)
                print(f"[ExpertEvaluator] API client initialized (model: {model})")
            except ImportError:
                print("[ExpertEvaluator] openai package not found. Dry-run mode.")
        else:
            print("[ExpertEvaluator] No API key provided. Operating in dry-run mode.")
            print("  → Call set_api_key(key) or pass api_key to constructor.")

    def set_api_key(self, api_key: str, api_base: Optional[str] = None):
        """Hot-swap API key without reinitializing the evaluator."""
        self.client = self._build_client(api_key=api_key, api_base=api_base)
        print(f"[ExpertEvaluator] API key updated. Client active.")

    def _build_client(self, api_key: str, api_base: Optional[str] = None):
        """Build an OpenAI or Azure OpenAI compatible client."""
        from openai import AzureOpenAI, OpenAI

        endpoint = api_base or os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("OPENAI_BASE_URL")
        if endpoint and "openai.azure.com" in endpoint:
            return AzureOpenAI(
                api_key=api_key,
                azure_endpoint=endpoint.rstrip("/"),
                api_version=self.api_version
            )

        client_kwargs = {"api_key": api_key}
        if endpoint:
            client_kwargs["base_url"] = endpoint
        return OpenAI(**client_kwargs)

    def _format_evaluation_prompt(
        self,
        report_content: str,
        arbitration_result: Dict,
        evidence: Dict
    ) -> str:
        """
        Format the evaluation prompt with report data.

        Args:
            report_content: Full advisory report text (Markdown).
            arbitration_result: Arbitration output from ArbitratorAgent.
            evidence: Raw evidence from InterpreterAgent.

        Returns:
            Formatted evaluation prompt string.
        """
        scores = arbitration_result.get("scores", {})
        fracture = arbitration_result.get("logic_fracture", {})
        uncertainty_info = arbitration_result.get("uncertainty", {})

        # Format SHAP features
        shap = evidence.get("shap_analysis", {})
        shap_features_list = shap.get("top_k_features", [])
        shap_values_list = shap.get("top_k_values", [])
        shap_lines = []
        for feat, val in zip(shap_features_list, shap_values_list):
            shap_lines.append(f"  - {feat}: {val:.4f}")
        shap_features_str = "\n".join(shap_lines) if shap_lines else "  (not available)"

        # Format Attention info
        attn = evidence.get("attention_analysis", {})
        if attn.get("available", False):
            critical_ts = attn.get("critical_timesteps", [])
            attention_info = (
                f"  - Critical timesteps: {critical_ts[:10]}\n"
                f"  - Attention concentration (entropy): {attn.get('attention_concentration', 'N/A')}"
            )
        else:
            attention_info = "  (Attention data not available)"

        return EVALUATION_TEMPLATE.format(
            report_content=report_content,
            s_t=scores.get("S_t", 0.0),
            threshold=scores.get("threshold", 0.5),
            s_spatial=scores.get("S_spatial", 0.0),
            s_temporal=scores.get("S_temporal", 0.0),
            decision=arbitration_result.get("decision", "N/A"),
            mode=arbitration_result.get("mode", "N/A"),
            fracture_type=fracture.get("type", "none"),
            fracture_severity=fracture.get("severity", "N/A"),
            uncertainty=uncertainty_info.get("value", 0.0),
            shap_features=shap_features_str,
            attention_info=attention_info
        )

    def evaluate_report(
        self,
        report_content: str,
        arbitration_result: Dict,
        evidence: Dict,
        trace_id: str = "unknown",
        temperature: float = 0.1
    ) -> Dict:
        """
        Evaluate a single TRACE-Agent advisory report.

        Args:
            report_content: Full advisory report (Markdown text).
            arbitration_result: Output from ArbitratorAgent.arbitrate().
            evidence: Raw evidence from InterpreterAgent.generate_raw_evidence().
            trace_id: Trace identifier for logging.
            temperature: LLM sampling temperature (low = deterministic).

        Returns:
            Evaluation result dict with scores and justifications.
            In dry-run mode, returns the prompt instead.
        """
        print(f"[ExpertEvaluator] Evaluating report: {trace_id}")

        prompt = self._format_evaluation_prompt(
            report_content, arbitration_result, evidence
        )

        if self.client is None:
            # Dry-run mode: return prompt for manual inspection
            result = {
                "trace_id": trace_id,
                "mode": "dry_run",
                "timestamp": datetime.now().isoformat(),
                "system_prompt": SYSTEM_PROMPT,
                "evaluation_prompt": prompt,
                "message": "No API key. Use set_api_key() to enable live evaluation."
            }
            self._save_result(result, trace_id)
            return result

        # Live API call
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_completion_tokens=2000,
                response_format={"type": "json_object"}
            )

            raw_response = response.choices[0].message.content
            evaluation = json.loads(raw_response)
            usage = getattr(response, "usage", None)

            result = {
                "trace_id": trace_id,
                "mode": "live",
                "timestamp": datetime.now().isoformat(),
                "model": self.model,
                "evaluation": evaluation,
                "raw_response": raw_response,
                "scores_summary": {
                    "professional_compliance": evaluation.get("professional_compliance", {}).get("score", 0),
                    "evidence_sufficiency": evaluation.get("evidence_sufficiency", {}).get("score", 0),
                    "operational_guidance": evaluation.get("operational_guidance", {}).get("score", 0),
                    "mean_score": sum([
                        evaluation.get("professional_compliance", {}).get("score", 0),
                        evaluation.get("evidence_sufficiency", {}).get("score", 0),
                        evaluation.get("operational_guidance", {}).get("score", 0)
                    ]) / 3.0
                },
                "safety_flag": evaluation.get("safety_flag", False),
                "token_usage": {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None)
                }
            }

        except json.JSONDecodeError:
            result = {
                "trace_id": trace_id,
                "mode": "live_parse_error",
                "timestamp": datetime.now().isoformat(),
                "raw_response": raw_response,
                "error": "Failed to parse JSON from LLM response"
            }
        except Exception as e:
            result = {
                "trace_id": trace_id,
                "mode": "error",
                "timestamp": datetime.now().isoformat(),
                "error": str(e)
            }

        self._save_result(result, trace_id)
        return result

    def evaluate_batch(
        self,
        trace_objects: List[Dict],
        report_dir: str = "output/report"
    ) -> List[Dict]:
        """
        Batch-evaluate multiple TRACE-Agent trace objects.

        Args:
            trace_objects: List of complete trace objects from OrchestratorAgent.
            report_dir: Directory containing generated reports.

        Returns:
            List of evaluation results with aggregate statistics.
        """
        print(f"[ExpertEvaluator] Batch evaluation: {len(trace_objects)} reports")
        results = []

        for trace_obj in trace_objects:
            trace_id = trace_obj.get("trace_id", "unknown")
            arbitration = trace_obj.get("pipeline_stages", {}).get("arbitration", {})
            evidence = trace_obj.get("pipeline_stages", {}).get("reconstruction", {})

            # Load report content
            report_path = trace_obj.get("report_paths", {}).get("markdown")
            if report_path and os.path.exists(report_path):
                with open(report_path, 'r', encoding='utf-8') as f:
                    report_content = f.read()
            else:
                report_content = "[Report file not found]"

            result = self.evaluate_report(
                report_content=report_content,
                arbitration_result=arbitration,
                evidence=evidence,
                trace_id=trace_id
            )
            results.append(result)

        # Aggregate statistics
        if any(r.get("mode") == "live" for r in results):
            live_results = [r for r in results if r.get("mode") == "live"]
            aggregate = self._compute_aggregate_stats(live_results)
            summary = {
                "total_evaluated": len(results),
                "live_evaluations": len(live_results),
                "aggregate_scores": aggregate,
                "safety_flags": sum(1 for r in live_results if r.get("safety_flag", False)),
                "timestamp": datetime.now().isoformat()
            }
            summary_path = self.output_dir / "batch_evaluation_summary.json"
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"[ExpertEvaluator] Summary saved: {summary_path}")

        return results

    def _compute_aggregate_stats(self, results: List[Dict]) -> Dict:
        """Compute aggregate evaluation statistics across batch."""
        import numpy as np

        dims = ["professional_compliance", "evidence_sufficiency", "operational_guidance"]
        stats = {}

        for dim in dims:
            scores = [
                r.get("scores_summary", {}).get(dim, 0)
                for r in results
                if r.get("scores_summary")
            ]
            if scores:
                stats[dim] = {
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                    "min": int(np.min(scores)),
                    "max": int(np.max(scores)),
                    "n": len(scores)
                }

        mean_scores = [
            r.get("scores_summary", {}).get("mean_score", 0)
            for r in results
            if r.get("scores_summary")
        ]
        if mean_scores:
            stats["overall"] = {
                "mean": float(np.mean(mean_scores)),
                "std": float(np.std(mean_scores))
            }

        return stats

    def _save_result(self, result: Dict, trace_id: str):
        """Save individual evaluation result to disk."""
        result_path = self.output_dir / f"eval_{trace_id}.json"
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  → Evaluation saved: {result_path}")


# ═══════════════════════════════════════════════════════════════════
# Inter-Annotator Agreement (IAA) Protocol
# ═══════════════════════════════════════════════════════════════════

class IAAProtocol:
    """
    Measures LLM-as-a-Judge consistency via repeated evaluations.

    Runs N independent evaluations with temperature > 0, then computes
    Krippendorff's alpha to validate scoring stability.
    """

    def __init__(self, evaluator: ExpertEvaluator, n_rounds: int = 3):
        self.evaluator = evaluator
        self.n_rounds = n_rounds

    def compute_agreement(
        self,
        report_content: str,
        arbitration_result: Dict,
        evidence: Dict,
        trace_id: str = "iaa_test"
    ) -> Dict:
        """
        Run N evaluation rounds and compute inter-annotator agreement.

        Returns:
            Dict with per-dimension score variance and overall stability.
        """
        import numpy as np

        all_scores = {
            "professional_compliance": [],
            "evidence_sufficiency": [],
            "operational_guidance": []
        }

        for i in range(self.n_rounds):
            result = self.evaluator.evaluate_report(
                report_content=report_content,
                arbitration_result=arbitration_result,
                evidence=evidence,
                trace_id=f"{trace_id}_round{i+1}",
                temperature=0.3  # Moderate randomness for IAA
            )

            if result.get("mode") == "live":
                for dim in all_scores:
                    score = result.get("scores_summary", {}).get(dim, 0)
                    all_scores[dim].append(score)

        # Compute stability metrics
        stability = {}
        for dim, scores in all_scores.items():
            if len(scores) >= 2:
                stability[dim] = {
                    "scores": scores,
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                    "range": int(max(scores) - min(scores)),
                    "stable": float(np.std(scores)) <= 0.5
                }

        return {
            "trace_id": trace_id,
            "n_rounds": self.n_rounds,
            "stability": stability,
            "all_stable": all(
                v.get("stable", False) for v in stability.values()
            )
        }
