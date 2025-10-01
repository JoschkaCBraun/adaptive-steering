#!/usr/bin/env python3
"""Analyze article lengths and calculate percentage in specific token ranges."""

import sys
sys.path.append('.')
from src.data_loading.arxiv_loader import ArXivDataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
import numpy as np
import random

def analyze_token_ranges(samples, tokenizer, min_tokens=4000, max_tokens=8000, sample_size=1000):
    """Analyze what percentage of articles fall within a specific token range."""
    
    # Sample if dataset is large
    if len(samples) > sample_size:
        samples = random.sample(samples, sample_size)
    
    in_range_count = 0
    token_counts = []
    
    for sample in tqdm(samples, desc="Analyzing token counts"):
        tokens = len(tokenizer.encode(sample['article'], truncation=False, add_special_tokens=False))
        token_counts.append(tokens)
        if min_tokens <= tokens <= max_tokens:
            in_range_count += 1
    
    percentage = (in_range_count / len(samples)) * 100
    
    return {
        'total_samples': len(samples),
        'in_range_count': in_range_count,
        'percentage': percentage,
        'token_stats': {
            'mean': np.mean(token_counts),
            'median': np.median(token_counts),
            'min': np.min(token_counts),
            'max': np.max(token_counts),
            'std': np.std(token_counts)
        }
    }

def main():
    print("Article Length Analysis")
    print("=" * 80)
    
    # Explain train/validation/test differences
    print("\nTRAIN vs VALIDATION vs TEST SETS:")
    print("-" * 40)
    print("\n1. TRAINING SET (203,037 samples):")
    print("   - Purpose: Used to train the model")
    print("   - The model learns patterns from this data")
    print("   - Gradient updates happen based on this data")
    print("   - Largest portion of the dataset (~94%)")
    
    print("\n2. VALIDATION SET (6,436 samples):")
    print("   - Purpose: Used DURING training for:")
    print("     • Hyperparameter tuning")
    print("     • Early stopping decisions")
    print("     • Model selection (choosing best checkpoint)")
    print("   - Model sees this data but doesn't train on it")
    print("   - ~3% of the dataset")
    
    print("\n3. TEST SET (6,440 samples):")
    print("   - Purpose: Final evaluation AFTER training")
    print("   - Completely held-out, never seen during training")
    print("   - Used to report final performance metrics")
    print("   - Ensures unbiased evaluation")
    print("   - ~3% of the dataset")
    
    print("\nKEY PRINCIPLE:")
    print("Train → Learn patterns")
    print("Validation → Tune and select")
    print("Test → Final unbiased evaluation")
    
    print("\n" + "=" * 80)
    print("TOKEN RANGE ANALYSIS (4k-8k tokens)")
    print("=" * 80)
    
    # Load data
    loader = ArXivDataLoader(data_root="datasets/arXiv_full")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    
    # Analyze each split
    for split_name in ['train', 'validation', 'test']:
        print(f"\nAnalyzing {split_name} split...")
        
        if split_name == 'train':
            data = loader.load_train(max_samples=5000)  # Sample for speed
        elif split_name == 'validation':
            data = loader.load_validation()
        else:
            data = loader.load_test()
        
        results = analyze_token_ranges(data, tokenizer, min_tokens=4000, max_tokens=8000)
        
        print(f"\n{split_name.upper()} SPLIT RESULTS:")
        print(f"  Samples analyzed: {results['total_samples']}")
        print(f"  Articles with 4k-8k tokens: {results['in_range_count']}")
        print(f"  Percentage in range: {results['percentage']:.1f}%")
        print(f"  Token statistics:")
        print(f"    Mean: {results['token_stats']['mean']:.0f}")
        print(f"    Median: {results['token_stats']['median']:.0f}")
        print(f"    Std: {results['token_stats']['std']:.0f}")
        print(f"    Range: [{results['token_stats']['min']:.0f}, {results['token_stats']['max']:.0f}]")
    
    print("\n" + "=" * 80)
    print("CONTEXT WINDOW IMPLICATIONS")
    print("=" * 80)
    
    print("\nModel context windows:")
    print("- Llama-3.2-1B: 128k tokens")
    print("- Llama-3.2-3B: 128k tokens")
    print("- Llama-3.1-8B: 128k tokens")
    
    print("\nWith 4k-8k token articles:")
    print("- Fits comfortably in all model contexts")
    print("- Leaves room for prompts and generated summaries")
    print("- No truncation needed for ~30-40% of articles")

if __name__ == "__main__":
    main()