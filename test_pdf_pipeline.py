#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试完整pipeline的PDF生成功能
"""

from src.pipeline import TRACEPipeline

def main():
    print("="*70)
    print("测试完整Pipeline + PDF生成")
    print("="*70)

    # 初始化pipeline
    pipeline = TRACEPipeline()

    # 运行单个样本测试，启用PDF生成
    trace_id = 'test_pdf_complete_001'
    print(f"\n运行样本测试 (trace_id={trace_id}, generate_pdf=True)...")

    result = pipeline.run_single_sample(
        sample_idx=0,
        trace_id=trace_id,
        generate_pdf=True  # 启用PDF生成
    )

    print(f"\n✓ Pipeline执行完成")
    print(f"  Trace ID: {trace_id}")
    print(f"  决策: {result['decision']}")
    print(f"  S_spatial: {result['S_spatial']:.3f}")
    print(f"  S_temporal: {result['S_temporal']:.3f}")

    # 检查生成的文件
    import os
    pdf_path = f"output/report/interpretability_report_{trace_id}.pdf"
    if os.path.exists(pdf_path):
        size_kb = os.path.getsize(pdf_path) / 1024
        print(f"\n✓ PDF文件已生成")
        print(f"  路径: {pdf_path}")
        print(f"  大小: {size_kb:.1f} KB")
    else:
        print(f"\n✗ PDF文件未找到: {pdf_path}")

    print("\n" + "="*70)
    print("测试完成")
    print("="*70)

if __name__ == "__main__":
    main()
