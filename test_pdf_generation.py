#!/usr/bin/env python3
"""
Test PDF generation from Markdown report
"""
import sys
from pathlib import Path

# Test if pypandoc can download pandoc
try:
    import pypandoc

    print("="*70)
    print("Testing PDF Generation")
    print("="*70)

    # Check if pandoc is available
    try:
        pandoc_path = pypandoc.get_pandoc_path()
        print(f"✓ Pandoc found at: {pandoc_path}")
    except OSError:
        print("✗ Pandoc not found. Attempting to download...")
        try:
            pypandoc.download_pandoc()
            pandoc_path = pypandoc.get_pandoc_path()
            print(f"✓ Pandoc downloaded successfully: {pandoc_path}")
        except Exception as e:
            print(f"✗ Failed to download pandoc: {e}")
            print("\nAlternative: Install pandoc manually:")
            print("  conda install -c conda-forge pandoc")
            print("  or")
            print("  apt-get install pandoc (Linux)")
            sys.exit(1)

    # Test conversion
    md_file = "output/report/interpretability_report_test_final_001.md"
    pdf_file = "output/report/interpretability_report_test_final_001.pdf"

    if not Path(md_file).exists():
        print(f"✗ Markdown file not found: {md_file}")
        sys.exit(1)

    print(f"\nConverting: {md_file} → {pdf_file}")

    try:
        output = pypandoc.convert_file(
            md_file,
            'pdf',
            outputfile=pdf_file,
            extra_args=['--pdf-engine=xelatex']  # Use xelatex for better Unicode support
        )

        if Path(pdf_file).exists():
            size = Path(pdf_file).stat().st_size
            print(f"✓ PDF generated successfully!")
            print(f"  File: {pdf_file}")
            print(f"  Size: {size / 1024:.1f} KB")
        else:
            print("✗ PDF file not created")
            sys.exit(1)

    except Exception as e:
        print(f"✗ Conversion failed: {e}")
        print("\nNote: PDF generation requires LaTeX (xelatex or pdflatex)")
        print("Install LaTeX:")
        print("  conda install -c conda-forge texlive-core")
        print("  or")
        print("  apt-get install texlive-xetex (Linux)")
        sys.exit(1)

    print("\n" + "="*70)
    print("PDF Generation Test Complete")
    print("="*70)

except ImportError:
    print("✗ pypandoc not installed")
    print("Install with: pip install pypandoc")
    sys.exit(1)
