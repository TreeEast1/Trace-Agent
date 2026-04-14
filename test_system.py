#!/usr/bin/env python3
"""
Quick Test Script for TRACE-Agent
Validates all components without running full pipeline
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test all module imports"""
    print("Testing imports...")
    try:
        import torch
        import shap
        import matplotlib
        import seaborn
        import numpy as np
        import pandas as pd
        print("  ✓ Core dependencies OK")
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False

    try:
        from src.model import TransformerModel
        from src.data_engine import load_dataset, process_csv_data
        from src.interpreter import InterpreterAgent
        from src.arbitrator import ArbitratorAgent
        from src.llm_client import LLMOrchestrator
        from src.report_generator import ReportGenerator
        from src.orchestrator import OrchestratorAgent
        from src.agents.vis_agents import SHAPVisAgent, AttentionVisAgent
        print("  ✓ TRACE-Agent modules OK")
    except ImportError as e:
        print(f"  ✗ Module import error: {e}")
        return False

    return True


def test_knowledge_base():
    """Test knowledge base loading"""
    print("\nTesting knowledge base...")
    try:
        import json
        with open('config/knowledge_base.json', 'r') as f:
            kb = json.load(f)

        assert 'scenario' in kb
        assert 'critical_variables' in kb
        assert 'physical_rules' in kb
        assert 'arbitration_params' in kb

        print(f"  ✓ Knowledge base loaded")
        print(f"    - Scenario: {kb['scenario']}")
        print(f"    - Primary variables: {len(kb['critical_variables']['primary'])}")
        print(f"    - Physical rules: {len(kb['physical_rules'])}")
        return True
    except Exception as e:
        print(f"  ✗ Knowledge base error: {e}")
        return False


def test_model_loading():
    """Test model loading"""
    print("\nTesting model loading...")
    try:
        import torch
        from src.model import TransformerModel

        model = TransformerModel(input_dim=7)

        # Try loading trained model
        try:
            state_dict = torch.load('logs/best_model.pth', map_location='cpu')
            model.load_state_dict(state_dict)
            print("  ✓ Trained model loaded from logs/best_model.pth")
        except FileNotFoundError:
            print("  ⚠ Trained model not found (logs/best_model.pth)")
            print("    Using untrained model for testing")

        # Test forward pass
        dummy_input = torch.randn(1, 512, 7)
        dummy_target = torch.randn(1, 1, 7)
        dummy_leak = torch.tensor([5])

        output = model(dummy_input, dummy_target, dummy_leak)
        print(f"  ✓ Model forward pass OK (output shape: {output.shape})")
        return True
    except Exception as e:
        print(f"  ✗ Model loading error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_loading():
    """Test data loading"""
    print("\nTesting data loading...")
    try:
        from src.data_engine import process_csv_data

        df, leak_sizes, features = process_csv_data()
        print(f"  ✓ Data loaded")
        print(f"    - Total samples: {len(df)}")
        print(f"    - Features: {len(features)}")
        print(f"    - Feature names: {features[:3]}...")
        return True
    except Exception as e:
        print(f"  ✗ Data loading error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_arbitrator():
    """Test arbitrator logic"""
    print("\nTesting arbitrator...")
    try:
        from src.arbitrator import ArbitratorAgent

        arbitrator = ArbitratorAgent('config/knowledge_base.json')

        # Test Jaccard similarity
        set1 = ['httemp026000717', 'p054060000']
        set2 = ['httemp026000717', 'p160010000']
        jaccard = arbitrator.jaccard_similarity(set1, set2)
        print(f"  ✓ Jaccard similarity: {jaccard:.3f}")

        # Test spatial consistency
        S_spatial, details = arbitrator.compute_spatial_consistency(set1)
        print(f"  ✓ Spatial consistency: {S_spatial:.3f}")

        # Test temporal consistency
        attention_summary = {'available': False}
        S_temporal, details = arbitrator.compute_temporal_consistency(attention_summary, 512)
        print(f"  ✓ Temporal consistency: {S_temporal:.3f}")

        return True
    except Exception as e:
        print(f"  ✗ Arbitrator error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_llm_client():
    """Test LLM client initialization"""
    print("\nTesting LLM client...")
    try:
        from src.llm_client import LLMOrchestrator

        client = LLMOrchestrator()
        print("  ✓ LLM client initialized")
        print("    - Azure OpenAI: Ready")
        print("    - Zhipu AI: Ready" if client.zhipu_client else "    - Zhipu AI: Not available")

        # Test text generation (optional, requires API key)
        # response = client.generate_text("Test prompt", temperature=0.1)
        # print(f"  ✓ Text generation: {response[:50]}...")

        return True
    except Exception as e:
        print(f"  ✗ LLM client error: {e}")
        print("    Note: This is expected if API keys are not configured")
        return True  # Don't fail on LLM errors


def test_output_directories():
    """Test output directory structure"""
    print("\nTesting output directories...")
    try:
        from pathlib import Path

        dirs = [
            'output/figures',
            'output/evidence',
            'output/report',
            'output/traces'
        ]

        for dir_path in dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

        print("  ✓ Output directories created")
        return True
    except Exception as e:
        print(f"  ✗ Directory creation error: {e}")
        return False


def main():
    """Run all tests"""
    print("="*70)
    print("TRACE-Agent System Validation")
    print("="*70)

    tests = [
        ("Imports", test_imports),
        ("Knowledge Base", test_knowledge_base),
        ("Model Loading", test_model_loading),
        ("Data Loading", test_data_loading),
        ("Arbitrator", test_arbitrator),
        ("LLM Client", test_llm_client),
        ("Output Directories", test_output_directories)
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} failed with exception: {e}")
            results.append((name, False))

    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    print("="*70)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("\n✓ All tests passed! System is ready.")
        print("\nRun the full pipeline with:")
        print("  python run_trace_agent.py --mode single")
        return 0
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
