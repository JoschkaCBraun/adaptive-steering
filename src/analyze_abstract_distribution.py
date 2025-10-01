#!/usr/bin/env python3
"""Analyze abstract token length distribution in the filtered dataset."""

import pandas as pd
from transformers import AutoTokenizer
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt

def analyze_abstract_tokens(df, tokenizer):
    """Analyze abstract token distributions."""
    
    # Define ranges
    ranges = [
        (0, 50),
        (50, 100),
        (100, 150),
        (150, 200),
        (200, 250),
        (250, 300),
        (300, float('inf'))
    ]
    
    # Count tokens in each range
    range_counts = defaultdict(int)
    token_lengths = []
    
    print("Tokenizing abstracts...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        abstract = row['abstract']
        tokens = len(tokenizer.encode(abstract, truncation=False, add_special_tokens=False))
        token_lengths.append(tokens)
        
        # Find which range this falls into
        for start, end in ranges:
            if start <= tokens < end:
                range_counts[(start, end)] += 1
                break
    
    # Calculate percentages
    total = len(df)
    results = []
    
    for start, end in ranges:
        count = range_counts[(start, end)]
        percentage = (count / total) * 100
        
        if end == float('inf'):
            range_str = f"{start}+"
        else:
            range_str = f"{start}-{end}"
        
        results.append({
            'range': range_str,
            'count': count,
            'percentage': percentage
        })
    
    return results, token_lengths

def plot_abstract_distribution(results, output_file="plots/abstract_token_distribution.png"):
    """Create a bar plot of abstract token distributions."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ranges = [r['range'] for r in results]
    percentages = [r['percentage'] for r in results]
    
    bars = ax.bar(ranges, percentages, color='steelblue', edgecolor='black')
    
    # Add percentage labels on bars
    for bar, pct in zip(bars, percentages):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{pct:.1f}%', ha='center', va='bottom', fontsize=12)
    
    ax.set_xlabel('Abstract Token Range', fontsize=14)
    ax.set_ylabel('Percentage of Articles', fontsize=14)
    ax.set_title('Abstract Token Distribution (Filtered ArXiv Dataset)', fontsize=16)
    ax.set_ylim(0, max(percentages) * 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Analyze abstract token distribution in filtered dataset."""
    
    print("Abstract Token Distribution Analysis")
    print("=" * 80)
    
    # Load filtered dataset
    print("\nLoading filtered dataset...")
    df = pd.read_parquet('datasets/arXiv_filtered_4k_8k/arxiv_4k_8k_filtered.parquet')
    print(f"Loaded {len(df)} samples")
    
    # Initialize tokenizer
    print("\nInitializing tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    
    # Analyze distribution
    results, token_lengths = analyze_abstract_tokens(df, tokenizer)
    
    # Display results
    print("\n" + "=" * 80)
    print("ABSTRACT TOKEN DISTRIBUTION")
    print("=" * 80)
    print(f"{'Range':<10} {'Count':<10} {'Percentage':<10}")
    print("-" * 40)
    
    cumulative = 0
    for r in results:
        print(f"{r['range']:<10} {r['count']:<10} {r['percentage']:>6.1f}%")
        if r['range'] != '300+':
            cumulative += r['percentage']
    
    print("-" * 40)
    print(f"{'Total':<10} {len(df):<10} {'100.0':>6}%")
    
    # Additional statistics
    import numpy as np
    print(f"\nAbstract token statistics:")
    print(f"  Mean: {np.mean(token_lengths):.0f} tokens")
    print(f"  Median: {np.median(token_lengths):.0f} tokens")
    print(f"  Min: {np.min(token_lengths)} tokens")
    print(f"  Max: {np.max(token_lengths)} tokens")
    print(f"  Std: {np.std(token_lengths):.0f} tokens")
    
    print(f"\nPercentage under 300 tokens: {cumulative:.1f}%")
    
    # Analyze by split
    print("\n" + "=" * 80)
    print("DISTRIBUTION BY SPLIT")
    print("=" * 80)
    
    for split in ['train', 'validation', 'test']:
        split_df = df[df['split'] == split]
        split_results, split_lengths = analyze_abstract_tokens(split_df, tokenizer)
        
        print(f"\n{split.upper()} ({len(split_df)} samples):")
        print(f"{'Range':<10} {'Percentage':<10}")
        print("-" * 25)
        for r in split_results:
            print(f"{r['range']:<10} {r['percentage']:>6.1f}%")
        print(f"Mean: {np.mean(split_lengths):.0f} tokens")
    
    # Create visualization
    print("\nCreating visualization...")
    plot_abstract_distribution(results)
    print("Plot saved to plots/abstract_token_distribution.png")

if __name__ == "__main__":
    main()