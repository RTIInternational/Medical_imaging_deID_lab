#!/usr/bin/env python
"""Test GLiNER loading with multiprocessing settings."""
import os
import sys

# First, set environment variable to avoid torch multiprocessing issues
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

print("Testing torch import...")
try:
    import torch
    print(f"✓ Torch {torch.__version__} loaded")
    
    # Set multiprocessing start method to 'spawn' to avoid fork issues on Windows
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
        print("✓ Torch multiprocessing configured")
    except Exception as e:
        print(f"⚠ Torch multiprocessing config warning: {e}")
    
except Exception as e:
    print(f"✗ Torch import error: {e}")
    sys.exit(1)

print("\nTesting GLiNER import...")
try:
    from gliner import GLiNER
    print("✓ GLiNER import successful")
except Exception as e:
    print(f"✗ GLiNER import error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTesting GLiNER model loading...")
try:
    model = GLiNER.from_pretrained('E3-JSI/gliner-multi-pii-domains-v1')
    print(f"✓ GLiNER model loaded successfully")
    print(f"  - Model has {len(model.all_entities)} predefined entities")
except Exception as e:
    print(f"✗ GLiNER model loading error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✓ All tests passed!")
