#!/usr/bin/env bash
# Evaluate a trained AXON-SR checkpoint on the test fold.
# Set checkpoint_path in configs/sr.yaml first.
python3 test.py --config configs/sr.yaml
