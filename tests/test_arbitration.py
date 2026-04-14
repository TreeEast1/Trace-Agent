import pytest
import torch
import numpy as np
from src.arbitrator import Arbitrator
from src.orchestrator import TraceOrchestrator

def test_logic_fracture_detection():
    """Test that arbitrator correctly detects LOGIC_FRACTURE"""
    # Create synthetic evidence with low Jaccard similarity
    evidence = {
        'shap_top_features': [
            ['unrelated_feature_1', 'unrelated_feature_2', 'unrelated_feature_3'],
            ['different_feature_1', 'different_feature_2', 'different_feature_3']
        ],
        'prediction_uncertainty': 0.1  # Low uncertainty
    }

    arbitrator = Arbitrator()
    result = arbitrator.arbitrate(evidence)

    # Should detect LOGIC_FRACTURE due to low feature alignment
    assert result['decision']['decision'] == 'LOGIC_FRACTURE'
    assert result['decision']['mode'] == 'Weak'

def test_aligned_detection():
    """Test that arbitrator correctly detects ALIGNED state"""
    evidence = {
        'shap_top_features': [
            ['httemp026000717', 'pressure_primary', 'flow_rate_main'],
            ['temperature_core', 'level_pressurizer', 'httemp026000717']
        ],
        'prediction_uncertainty': 0.1
    }

    arbitrator = Arbitrator()
    result = arbitrator.arbitrate(evidence)

    # Should detect ALIGNED due to high feature alignment
    assert result['decision']['decision'] == 'ALIGNED'
    assert result['decision']['mode'] == 'Strong'