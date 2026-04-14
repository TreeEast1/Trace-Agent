#!/usr/bin/env python3
"""
TRACE-Agent Main Entry Point
Usage: python main.py [--train] [--predict] [--test]
"""

import argparse
import sys
import os
sys.path.append('src')

from src.train import train_model
from src.orchestrator import main as run_orchestrator
from tests.test_arbitration import test_logic_fracture_detection, test_aligned_detection

def main():
    parser = argparse.ArgumentParser(description='TRACE-Agent System')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--predict', action='store_true', help='Run prediction pipeline')
    parser.add_argument('--test', action='store_true', help='Run tests')

    args = parser.parse_args()

    if args.train:
        print("Starting training...")
        train_model()
    elif args.predict:
        print("Running prediction pipeline...")
        run_orchestrator()
    elif args.test:
        print("Running tests...")
        test_logic_fracture_detection()
        test_aligned_detection()
        print("All tests passed!")
    else:
        print("Use --train, --predict, or --test")

if __name__ == "__main__":
    main()