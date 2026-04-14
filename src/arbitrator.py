"""
Arbitrator Agent - Cognitive Arbitration Layer
Implements spatio-temporal evidence consistency validation
"""
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class ArbitratorAgent:
    """
    Layer 3: Arbitration - Spatio-Temporal Consistency Validator
    Validates evidence against domain knowledge with dual-dimension scoring
    """

    def __init__(self, knowledge_base_path: str = 'config/knowledge_base.json'):
        """
        Initialize Arbitrator Agent

        Args:
            knowledge_base_path: Path to knowledge base JSON
        """
        with open(knowledge_base_path, 'r') as f:
            self.kb = json.load(f)

        # Extract critical parameters
        self.critical_vars_primary = self.kb['critical_variables']['primary']
        self.critical_vars_secondary = self.kb['critical_variables']['secondary']
        self.all_critical_vars = self.critical_vars_primary + self.critical_vars_secondary

        self.params = self.kb['arbitration_params']
        self.spatial_weight = self.params['spatial_weight']
        self.temporal_weight = self.params['temporal_weight']
        self.total_threshold = self.params['total_threshold']

        self.thresholds = self.kb['thresholds']

        # Extract transient time window ratio
        self.transient_window_ratio = None
        for rule in self.kb.get('physical_rules', []):
            if rule['id'] == 'RULE_02':
                self.transient_window_ratio = rule.get('time_window_ratio', 0.1)
                break

    def jaccard_similarity(self, set1: List[str], set2: List[str]) -> float:
        """
        Calculate Jaccard similarity between two sets

        Args:
            set1: First set of items
            set2: Second set of items

        Returns:
            Jaccard similarity score [0, 1]
        """
        s1 = set(set1)
        s2 = set(set2)
        intersection = len(s1 & s2)
        union = len(s1 | s2)
        return intersection / union if union > 0 else 0.0

    def compute_spatial_consistency(
        self,
        shap_top_features: List[str]
    ) -> Tuple[float, Dict]:
        """
        Compute spatial consistency: SHAP features vs knowledge base critical variables

        Args:
            shap_top_features: Top-K features identified by SHAP

        Returns:
            S_spatial: Spatial consistency score [0, 1]
            spatial_details: Detailed breakdown
        """
        # Jaccard similarity with all critical variables
        jaccard_score = self.jaccard_similarity(shap_top_features, self.all_critical_vars)

        # Identify matched and missing variables
        matched_vars = list(set(shap_top_features) & set(self.all_critical_vars))
        missing_critical = list(set(self.all_critical_vars) - set(shap_top_features))
        unexpected_vars = list(set(shap_top_features) - set(self.all_critical_vars))

        # Prioritize primary variables
        primary_match_count = len(set(shap_top_features) & set(self.critical_vars_primary))
        primary_match_ratio = primary_match_count / len(self.critical_vars_primary) if self.critical_vars_primary else 0

        # Weighted spatial score: 70% Jaccard + 30% primary match
        S_spatial = 0.7 * jaccard_score + 0.3 * primary_match_ratio

        spatial_details = {
            "score": float(S_spatial),
            "jaccard_similarity": float(jaccard_score),
            "primary_match_ratio": float(primary_match_ratio),
            "matched_variables": matched_vars,
            "missing_critical_variables": missing_critical,
            "unexpected_variables": unexpected_vars,
            "interpretation": self._interpret_spatial_score(S_spatial, matched_vars, missing_critical)
        }

        return S_spatial, spatial_details

    def _interpret_spatial_score(
        self,
        score: float,
        matched: List[str],
        missing: List[str]
    ) -> str:
        """Generate human-readable interpretation of spatial score"""
        if score >= 0.8:
            return f"Excellent spatial alignment. Model correctly identifies {len(matched)} critical variables."
        elif score >= 0.5:
            return f"Moderate spatial alignment. Model identifies {len(matched)} critical variables but misses {len(missing)}."
        else:
            return f"Poor spatial alignment. Model misses critical variables: {', '.join(missing[:3])}."

    def compute_temporal_consistency(
        self,
        attention_summary: Dict,
        input_sequence_length: int
    ) -> Tuple[float, Dict]:
        """
        Compute temporal consistency: Attention focus vs SBLOCA transient window

        Args:
            attention_summary: Attention analysis from Interpreter
            input_sequence_length: Total sequence length (T)

        Returns:
            S_temporal: Temporal consistency score [0, 1]
            temporal_details: Detailed breakdown
        """
        if not attention_summary.get('available', False):
            # Attention not available, return neutral score
            return 0.5, {
                "score": 0.5,
                "status": "unavailable",
                "message": "Attention weights not extracted, using neutral score"
            }

        # Define critical transient window (last 10% of sequence)
        transient_start = int(input_sequence_length * (1 - self.transient_window_ratio))
        transient_end = input_sequence_length
        critical_window = (transient_start, transient_end)

        # Extract attention peaks from summary
        attention_peaks = attention_summary.get('critical_timesteps', [])

        if not attention_peaks:
            return 0.3, {
                "score": 0.3,
                "status": "no_peaks",
                "message": "No attention peaks identified"
            }

        # Calculate overlap: how many peaks fall in critical window
        peaks_in_window = [t for t in attention_peaks if transient_start <= t < transient_end]
        overlap_ratio = len(peaks_in_window) / len(attention_peaks) if attention_peaks else 0

        # Calculate recency penalty: penalize attention on early timesteps
        # Recency score: higher if attention focuses on recent timesteps
        avg_attention_time = np.mean(attention_peaks) if attention_peaks else 0
        recency_score = avg_attention_time / input_sequence_length if input_sequence_length > 0 else 0

        # Temporal consistency: 50% overlap + 50% recency
        S_temporal = 0.5 * overlap_ratio + 0.5 * recency_score

        temporal_details = {
            "score": float(S_temporal),
            "overlap_ratio": float(overlap_ratio),
            "recency_score": float(recency_score),
            "critical_window": critical_window,
            "attention_peaks": attention_peaks,
            "peaks_in_window": peaks_in_window,
            "interpretation": self._interpret_temporal_score(
                S_temporal, overlap_ratio, recency_score, transient_start
            )
        }

        return S_temporal, temporal_details

    def _interpret_temporal_score(
        self,
        score: float,
        overlap: float,
        recency: float,
        transient_start: int
    ) -> str:
        """Generate human-readable interpretation of temporal score"""
        if score >= 0.7:
            return f"Strong temporal alignment. Attention correctly focuses on transient window (t > {transient_start})."
        elif score >= 0.4:
            if overlap < 0.3:
                return f"Weak temporal alignment. Attention scattered across time, missing transient focus."
            else:
                return f"Moderate temporal alignment. Some attention on transient, but also on early timesteps."
        else:
            return f"Poor temporal alignment. Model exhibits 'looking at the past' behavior, ignoring critical transient at t > {transient_start}."

    def detect_logic_fracture(
        self,
        S_spatial: float,
        S_temporal: float,
        S_t: float,
        uncertainty: float
    ) -> Dict:
        """
        Detect logic fracture type and severity

        Args:
            S_spatial: Spatial consistency score
            S_temporal: Temporal consistency score
            S_t: Overall consistency score
            uncertainty: Model prediction uncertainty

        Returns:
            Fracture analysis dictionary
        """
        fracture_detected = False
        fracture_type = None
        fracture_dimensions = []

        # Check overall threshold
        if S_t < self.total_threshold:
            fracture_detected = True

        # Check uncertainty
        if uncertainty > self.thresholds['uncertainty_max']:
            fracture_detected = True

        # Determine fracture dimensions
        spatial_threshold = 0.5
        temporal_threshold = 0.4

        if S_spatial < spatial_threshold:
            fracture_dimensions.append("spatial")
        if S_temporal < temporal_threshold:
            fracture_dimensions.append("temporal")

        # Classify fracture type
        if len(fracture_dimensions) == 2:
            fracture_type = "dual_dimension_fracture"
        elif "spatial" in fracture_dimensions:
            fracture_type = "spatial_fracture_only"
        elif "temporal" in fracture_dimensions:
            fracture_type = "temporal_fracture_only"
        elif fracture_detected:
            fracture_type = "uncertainty_driven"
        else:
            fracture_type = "none"

        return {
            "detected": fracture_detected,
            "type": fracture_type,
            "dimensions": fracture_dimensions,
            "severity": self._assess_severity(S_t, uncertainty),
            "description": self._describe_fracture(fracture_type, S_spatial, S_temporal, uncertainty)
        }

    def _assess_severity(self, S_t: float, uncertainty: float) -> str:
        """Assess fracture severity"""
        if S_t < 0.3 or uncertainty > 0.5:
            return "critical"
        elif S_t < 0.5 or uncertainty > 0.3:
            return "moderate"
        else:
            return "low"

    def _describe_fracture(
        self,
        fracture_type: str,
        S_spatial: float,
        S_temporal: float,
        uncertainty: float
    ) -> str:
        """Generate detailed fracture description"""
        descriptions = {
            "none": "No logic fracture detected. Evidence aligns with domain knowledge.",
            "spatial_fracture_only": f"Spatial fracture: Model focuses on incorrect variables (S_spatial={S_spatial:.3f}). Critical SBLOCA indicators not prioritized.",
            "temporal_fracture_only": f"Temporal fracture: Model attention misaligned with transient timing (S_temporal={S_temporal:.3f}). Exhibits 'looking at the past' behavior.",
            "dual_dimension_fracture": f"Dual-dimension fracture: Both spatial (S_spatial={S_spatial:.3f}) and temporal (S_temporal={S_temporal:.3f}) evidence conflicts with physics.",
            "uncertainty_driven": f"High prediction uncertainty (σ={uncertainty:.3f}) indicates model confidence issues despite reasonable evidence alignment."
        }
        return descriptions.get(fracture_type, "Unknown fracture type")

    def arbitrate(
        self,
        evidence: Dict
    ) -> Dict:
        """
        Main arbitration function: Spatio-temporal consistency validation

        Args:
            evidence: Raw evidence from Interpreter Agent

        Returns:
            Arbitration result with decision, scores, and reasoning
        """
        print("[Arbitrator Agent] Performing spatio-temporal arbitration...")

        # Extract evidence components
        shap_top_features = evidence['shap_analysis']['top_k_features']
        attention_summary = evidence['attention_analysis']
        uncertainty = evidence['model_uncertainty']['mean']
        input_shape = evidence['metadata']['input_shape']
        sequence_length = input_shape[1] if len(input_shape) >= 2 else 512

        # 1. Spatial Consistency
        S_spatial, spatial_details = self.compute_spatial_consistency(shap_top_features)
        print(f"  ✓ Spatial consistency: S_spatial = {S_spatial:.3f}")

        # 2. Temporal Consistency
        S_temporal, temporal_details = self.compute_temporal_consistency(
            attention_summary, sequence_length
        )
        print(f"  ✓ Temporal consistency: S_temporal = {S_temporal:.3f}")

        # 3. Overall Score
        S_t = self.spatial_weight * S_spatial + self.temporal_weight * S_temporal
        print(f"  ✓ Overall score: S_t = {S_t:.3f} (threshold = {self.total_threshold})")

        # 4. Logic Fracture Detection
        fracture_analysis = self.detect_logic_fracture(S_spatial, S_temporal, S_t, uncertainty)
        print(f"  ✓ Logic fracture: {fracture_analysis['type']} (severity: {fracture_analysis['severity']})")

        # 5. Final Decision
        if S_t >= self.total_threshold and not fracture_analysis['detected']:
            decision = "STRONG"
            mode = "Strong"
            recommendation = self.kb['recommendations']['STRONG']['action']
        else:
            decision = "WEAK"
            mode = "Weak"
            recommendation = self.kb['recommendations']['WEAK']['action']

        print(f"  ✓ Final decision: {decision} ({mode} mode)")

        # Compile result
        result = {
            "decision": decision,
            "mode": mode,
            "scores": {
                "S_spatial": float(S_spatial),
                "S_temporal": float(S_temporal),
                "S_t": float(S_t),
                "threshold": self.total_threshold
            },
            "spatial_analysis": spatial_details,
            "temporal_analysis": temporal_details,
            "logic_fracture": fracture_analysis,
            "recommendation": recommendation,
            "uncertainty": {
                "value": float(uncertainty),
                "threshold": self.thresholds['uncertainty_max'],
                "status": "high" if uncertainty > self.thresholds['uncertainty_max'] else "acceptable"
            }
        }

        return result
