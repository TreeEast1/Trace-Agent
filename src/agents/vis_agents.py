"""
SHAP Visualization Agent
Generates academic-quality interpretations of SHAP figures using vision LLM
"""
import json
from typing import Dict
from pathlib import Path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.llm_client import get_llm_client


class SHAPVisAgent:
    """
    Specialized agent for SHAP figure interpretation
    Uses Zhipu GLM-4.1V-Thinking-Flash for visual reasoning
    """

    def __init__(self, knowledge_base: Dict):
        """
        Initialize SHAP Visualization Agent

        Args:
            knowledge_base: Domain knowledge dictionary
        """
        self.kb = knowledge_base
        self.llm_client = get_llm_client()

    def interpret_shap_figure(
        self,
        figure_path: str,
        evidence: Dict,
        trace_id: str
    ) -> Dict[str, str]:
        """
        Generate academic interpretation of SHAP figure

        Args:
            figure_path: Path to SHAP figure
            evidence: Raw evidence containing SHAP analysis
            trace_id: Trace identifier

        Returns:
            Dictionary with caption, analysis, and safety implications
        """
        print(f"[SHAP Vis Agent] Interpreting SHAP figure for trace {trace_id}...")

        # Prepare context
        shap_analysis = evidence.get('shap_analysis', {})
        top_features = shap_analysis.get('top_k_features', [])
        top_values = shap_analysis.get('top_k_values', [])
        uncertainty = evidence.get('model_uncertainty', {}).get('mean', 'N/A')

        # Map features to physical meanings
        feature_meanings = []
        for feat in top_features:
            var_info = self.kb.get('variable_mapping', {}).get(feat, {})
            name = var_info.get('name', feat)
            meaning = var_info.get('physical_meaning', 'Unknown')
            feature_meanings.append(f"{name} ({feat}): {meaning}")

        context = {
            'top_features': top_features,
            'top_values': top_values,
            'feature_meanings': feature_meanings,
            'uncertainty': uncertainty,
            'scenario': self.kb.get('scenario', 'SBLOCA')
        }

        # Generate interpretation using vision LLM
        interpretation = self.llm_client.generate_figure_interpretation(
            figure_path=figure_path,
            figure_type='shap',
            context=context
        )

        print(f"  ✓ SHAP interpretation generated")

        # Enhance with domain-specific analysis
        interpretation['domain_analysis'] = self._domain_specific_analysis(
            top_features, top_values
        )

        return interpretation

    def _domain_specific_analysis(
        self,
        top_features: list,
        top_values: list
    ) -> str:
        """
        Generate domain-specific SBLOCA analysis

        Args:
            top_features: Top-K feature names
            top_values: Corresponding SHAP values

        Returns:
            Domain analysis text
        """
        critical_vars = self.kb.get('critical_variables', {})
        primary_critical = critical_vars.get('primary', [])

        # Check if primary critical variables are present
        primary_present = [f for f in top_features if f in primary_critical]

        if len(primary_present) >= 2:
            analysis = f"The model correctly prioritizes primary SBLOCA indicators: {', '.join(primary_present)}. "
            analysis += "This alignment with nuclear safety protocols suggests reliable feature attribution."
        elif len(primary_present) == 1:
            analysis = f"The model identifies {primary_present[0]} as critical, which is correct. "
            analysis += f"However, other primary indicators ({', '.join([v for v in primary_critical if v not in primary_present])}) are not in top features, indicating potential blind spots."
        else:
            analysis = "Warning: Model does not prioritize any primary SBLOCA indicators. "
            analysis += f"Expected critical variables ({', '.join(primary_critical)}) are absent from top features. "
            analysis += "This suggests the model may rely on spurious correlations rather than physical causality."

        return analysis


class AttentionVisAgent:
    """
    Specialized agent for Attention heatmap interpretation
    Uses Zhipu GLM-4.1V-Thinking-Flash for visual reasoning
    """

    def __init__(self, knowledge_base: Dict):
        """
        Initialize Attention Visualization Agent

        Args:
            knowledge_base: Domain knowledge dictionary
        """
        self.kb = knowledge_base
        self.llm_client = get_llm_client()

    def interpret_attention_figure(
        self,
        figure_path: str,
        evidence: Dict,
        arbitration_result: Dict,
        trace_id: str
    ) -> Dict[str, str]:
        """
        Generate academic interpretation of attention heatmap

        Args:
            figure_path: Path to attention figure
            evidence: Raw evidence containing attention analysis
            arbitration_result: Arbitration result with temporal analysis
            trace_id: Trace identifier

        Returns:
            Dictionary with caption, analysis, and safety implications
        """
        if figure_path is None:
            return {
                "caption": "Attention visualization not available",
                "analysis": "Attention weights were not extracted from the model. This requires model architecture modification to expose attention matrices.",
                "safety_implications": "Without attention analysis, temporal reasoning validation is limited. Recommend implementing attention extraction for full interpretability.",
                "domain_analysis": "N/A"
            }

        print(f"[Attention Vis Agent] Interpreting attention figure for trace {trace_id}...")

        # Prepare context
        attention_analysis = evidence.get('attention_analysis', {})
        temporal_analysis = arbitration_result.get('temporal_analysis', {})

        critical_window = temporal_analysis.get('critical_window', (0, 0))
        attention_peaks = temporal_analysis.get('attention_peaks', [])
        S_temporal = arbitration_result.get('scores', {}).get('S_temporal', 'N/A')

        context = {
            'time_window': f"Critical transient: timesteps {critical_window[0]}-{critical_window[1]}",
            'critical_timesteps': attention_peaks,
            'temporal_score': S_temporal,
            'scenario': self.kb.get('scenario', 'SBLOCA')
        }

        # Generate interpretation using vision LLM
        interpretation = self.llm_client.generate_figure_interpretation(
            figure_path=figure_path,
            figure_type='attention',
            context=context
        )

        print(f"  ✓ Attention interpretation generated")

        # Enhance with domain-specific analysis
        interpretation['domain_analysis'] = self._domain_specific_analysis(
            temporal_analysis
        )

        return interpretation

    def _domain_specific_analysis(
        self,
        temporal_analysis: Dict
    ) -> str:
        """
        Generate domain-specific temporal reasoning analysis

        Args:
            temporal_analysis: Temporal consistency analysis from Arbitrator

        Returns:
            Domain analysis text
        """
        interpretation = temporal_analysis.get('interpretation', '')
        overlap_ratio = temporal_analysis.get('overlap_ratio', 0)
        recency_score = temporal_analysis.get('recency_score', 0)

        if overlap_ratio >= 0.7:
            analysis = "Excellent temporal reasoning. The model's attention mechanism correctly focuses on the SBLOCA transient window, "
            analysis += "demonstrating understanding of event timing. This is critical for safety-critical applications where temporal causality matters."
        elif overlap_ratio >= 0.4:
            analysis = "Moderate temporal reasoning. The model shows partial awareness of transient timing, "
            analysis += f"with {overlap_ratio*100:.1f}% of attention peaks in the critical window. "
            analysis += "However, some attention is dispersed to non-critical timesteps, suggesting room for improvement."
        else:
            analysis = "Poor temporal reasoning. The model exhibits 'looking at the past' behavior, "
            analysis += "focusing on early steady-state conditions rather than the critical transient phase. "
            analysis += "This is a significant concern for SBLOCA detection, as the model may miss rapid transient events."

        # Add recency analysis
        if recency_score < 0.5:
            analysis += " The low recency score indicates the model disproportionately attends to historical data, "
            analysis += "which is inappropriate for transient accident scenarios where recent data is most informative."

        return analysis
