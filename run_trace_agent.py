#!/usr/bin/env python3
"""
TRACE-Agent Main Entry Point
Evidence-Driven Interpretability for Nuclear Safety AI
"""
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.orchestrator import OrchestratorAgent
from src.data_engine import load_dataset


def run_single_analysis(args):
    """Run analysis on a single sample"""
    print("\n" + "="*70)
    print("TRACE-Agent: Single Sample Analysis")
    print("="*70)

    orchestrator = OrchestratorAgent(
        model_path=args.model_path,
        knowledge_base_path=args.knowledge_base,
        output_dir=args.output_dir
    )

    # Load data
    loader = load_dataset(args.dataset_split, batch_size=1)
    sample_input, _, sample_leak = next(iter(loader))
    sample_input = sample_input.to(orchestrator.device)
    sample_leak = sample_leak.to(orchestrator.device)

    # Run pipeline
    result = orchestrator.run_complete_pipeline(
        input_data=sample_input,
        leak_label=sample_leak,
        trace_id=args.trace_id
    )

    print("\n✓ Analysis complete!")
    print(f"  Decision: {result['pipeline_stages']['arbitration']['decision']}")
    print(f"  Report: {result['report_paths']['markdown']}")


def run_batch_analysis(args):
    """Run analysis on multiple samples"""
    print("\n" + "="*70)
    print(f"TRACE-Agent: Batch Analysis ({args.num_samples} samples)")
    print("="*70)

    orchestrator = OrchestratorAgent(
        model_path=args.model_path,
        knowledge_base_path=args.knowledge_base,
        output_dir=args.output_dir
    )

    results = orchestrator.run_batch_analysis(
        dataset_split=args.dataset_split,
        num_samples=args.num_samples
    )

    # Summary statistics
    strong_count = sum(1 for r in results if r['pipeline_stages']['arbitration']['decision'] == 'STRONG')
    weak_count = len(results) - strong_count

    print("\n" + "="*70)
    print("BATCH ANALYSIS SUMMARY")
    print("="*70)
    print(f"Total Samples: {len(results)}")
    print(f"STRONG Decisions: {strong_count} ({strong_count/len(results)*100:.1f}%)")
    print(f"WEAK Decisions: {weak_count} ({weak_count/len(results)*100:.1f}%)")
    print(f"Average S_t Score: {sum(r['pipeline_stages']['arbitration']['scores']['S_t'] for r in results) / len(results):.3f}")
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description="TRACE-Agent: Evidence-Driven Interpretability for Nuclear Safety AI"
    )

    parser.add_argument(
        '--mode',
        type=str,
        choices=['single', 'batch'],
        default='single',
        help='Analysis mode: single sample or batch'
    )

    parser.add_argument(
        '--model-path',
        type=str,
        default='logs/best_model.pth',
        help='Path to trained model'
    )

    parser.add_argument(
        '--knowledge-base',
        type=str,
        default='config/knowledge_base.json',
        help='Path to knowledge base JSON'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Output directory for reports and figures'
    )

    parser.add_argument(
        '--dataset-split',
        type=str,
        choices=['train', 'val'],
        default='val',
        help='Dataset split to use'
    )

    parser.add_argument(
        '--num-samples',
        type=int,
        default=5,
        help='Number of samples for batch analysis'
    )

    parser.add_argument(
        '--trace-id',
        type=str,
        default=None,
        help='Custom trace ID (for single mode)'
    )

    args = parser.parse_args()

    try:
        if args.mode == 'single':
            run_single_analysis(args)
        elif args.mode == 'batch':
            run_batch_analysis(args)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
