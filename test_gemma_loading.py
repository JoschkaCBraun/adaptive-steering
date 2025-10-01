#!/usr/bin/env python3
"""Test script to debug Gemma 12B model loading."""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

print("Starting Gemma 12B model loading test...")
start_time = time.time()

# Get auth token
hf_auth_token = os.getenv('HF_AUTH_TOKEN')
print(f"HF token available: {bool(hf_auth_token)}")

# Load tokenizer
print("\n1. Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    'google/gemma-3-12b-it',
    token=hf_auth_token,
    padding_side='left'
)
print("✓ Tokenizer loaded successfully")

# Try to load model
print("\n2. Loading model (this may take several minutes)...")
print("   Using torch.float32 for numerical stability")

try:
    model = AutoModelForCausalLM.from_pretrained(
        'google/gemma-3-12b-it',
        torch_dtype=torch.float32,
        token=hf_auth_token,
        trust_remote_code=True,
        device_map='cpu',  # Force CPU to avoid MPS issues
        low_cpu_mem_usage=True  # Try to reduce memory usage
    )
    print("✓ Model loaded successfully")
    
    # Print model info
    print(f"\nModel info:")
    print(f"  - Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"  - Device: {next(model.parameters()).device}")
    
except Exception as e:
    print(f"✗ Error loading model: {e}")
    import traceback
    traceback.print_exc()

elapsed = time.time() - start_time
print(f"\nTotal time: {elapsed:.1f} seconds")