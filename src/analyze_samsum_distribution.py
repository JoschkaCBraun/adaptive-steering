"""
Analyze token distribution in SamSum dataset.
"""

import pandas as pd
from pathlib import Path
import numpy as np

def analyze_samsum_distribution():
    """Analyze detailed token distribution for SamSum dataset."""
    
    # Load the parquet file
    dataset_path = Path("datasets/samsum/samsum_all.parquet")
    df = pd.read_parquet(dataset_path)
    
    print("=== SamSum Dataset Token Distribution Analysis ===\n")
    
    # Basic statistics
    print(f"Total samples: {len(df):,}")
    print(f"Train samples: {len(df[df['split'] == 'train']):,}")
    print(f"Validation samples: {len(df[df['split'] == 'validation']):,}")
    print(f"Test samples: {len(df[df['split'] == 'test']):,}")
    
    # Dialogue token distribution
    print("\n=== DIALOGUE TOKEN DISTRIBUTION ===")
    print(f"Mean: {df['dialogue_tokens'].mean():.1f} ± {df['dialogue_tokens'].std():.1f}")
    print(f"Median: {df['dialogue_tokens'].median():.0f}")
    print(f"Range: {df['dialogue_tokens'].min()} - {df['dialogue_tokens'].max()}")
    
    # Dialogue token ranges
    print("\nDialogue token ranges:")
    ranges = [
        (0, 50),
        (50, 100),
        (100, 150),
        (150, 200),
        (200, 250),
        (250, 300),
        (300, 400),
        (400, 500),
        (500, float('inf'))
    ]
    
    for start, end in ranges:
        if end == float('inf'):
            count = len(df[df['dialogue_tokens'] >= start])
            pct = count / len(df) * 100
            print(f"  {start}+ tokens: {count:,} conversations ({pct:.1f}%)")
        else:
            count = len(df[(df['dialogue_tokens'] >= start) & (df['dialogue_tokens'] < end)])
            pct = count / len(df) * 100
            print(f"  {start}-{end} tokens: {count:,} conversations ({pct:.1f}%)")
    
    # Specific range: 150-250 tokens
    count_150_250 = len(df[(df['dialogue_tokens'] >= 150) & (df['dialogue_tokens'] <= 250)])
    pct_150_250 = count_150_250 / len(df) * 100
    print(f"\n** Conversations with 150-250 tokens: {count_150_250:,} ({pct_150_250:.1f}%) **")
    
    # Summary token distribution
    print("\n=== SUMMARY TOKEN DISTRIBUTION ===")
    print(f"Mean: {df['summary_tokens'].mean():.1f} ± {df['summary_tokens'].std():.1f}")
    print(f"Median: {df['summary_tokens'].median():.0f}")
    print(f"Range: {df['summary_tokens'].min()} - {df['summary_tokens'].max()}")
    
    # Summary token ranges
    print("\nSummary token ranges:")
    summary_ranges = [
        (0, 10),
        (10, 20),
        (20, 30),
        (30, 40),
        (40, 50),
        (50, 60),
        (60, float('inf'))
    ]
    
    for start, end in summary_ranges:
        if end == float('inf'):
            count = len(df[df['summary_tokens'] >= start])
            pct = count / len(df) * 100
            print(f"  {start}+ tokens: {count:,} summaries ({pct:.1f}%)")
        else:
            count = len(df[(df['summary_tokens'] >= start) & (df['summary_tokens'] < end)])
            pct = count / len(df) * 100
            print(f"  {start}-{end} tokens: {count:,} summaries ({pct:.1f}%)")
    
    # Specific: summaries longer than 30 tokens
    count_over_30 = len(df[df['summary_tokens'] > 30])
    pct_over_30 = count_over_30 / len(df) * 100
    print(f"\n** Summaries longer than 30 tokens: {count_over_30:,} ({pct_over_30:.1f}%) **")
    
    # Percentiles
    print("\n=== PERCENTILES ===")
    print("\nDialogue tokens:")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        val = df['dialogue_tokens'].quantile(p/100)
        print(f"  {p}th percentile: {val:.0f} tokens")
    
    print("\nSummary tokens:")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        val = df['summary_tokens'].quantile(p/100)
        print(f"  {p}th percentile: {val:.0f} tokens")
    
    # Additional interesting statistics
    print("\n=== ADDITIONAL INSIGHTS ===")
    
    # Very short conversations
    very_short = len(df[df['dialogue_tokens'] < 50])
    print(f"Very short conversations (<50 tokens): {very_short:,} ({very_short/len(df)*100:.1f}%)")
    
    # Very long conversations
    very_long = len(df[df['dialogue_tokens'] > 400])
    print(f"Very long conversations (>400 tokens): {very_long:,} ({very_long/len(df)*100:.1f}%)")
    
    # Ratio analysis
    df['token_ratio'] = df['dialogue_tokens'] / df['summary_tokens']
    print(f"\nAverage compression ratio (dialogue/summary): {df['token_ratio'].mean():.1f}x")
    print(f"Median compression ratio: {df['token_ratio'].median():.1f}x")
    
    # Length correlation
    correlation = df['dialogue_tokens'].corr(df['summary_tokens'])
    print(f"\nCorrelation between dialogue and summary length: {correlation:.3f}")
    
    # Find examples at different lengths
    print("\n=== EXAMPLE CONVERSATIONS AT DIFFERENT LENGTHS ===")
    
    # Short example
    short_idx = df[df['dialogue_tokens'] < 50].index[0]
    print(f"\nShort conversation example ({df.loc[short_idx, 'dialogue_tokens']} tokens):")
    print(f"ID: {df.loc[short_idx, 'id']}")
    print(f"Dialogue preview: {df.loc[short_idx, 'dialogue'][:100]}...")
    print(f"Summary ({df.loc[short_idx, 'summary_tokens']} tokens): {df.loc[short_idx, 'summary']}")
    
    # Medium example (150-250 range)
    medium_mask = (df['dialogue_tokens'] >= 150) & (df['dialogue_tokens'] <= 250)
    if medium_mask.any():
        medium_idx = df[medium_mask].index[0]
        print(f"\nMedium conversation example ({df.loc[medium_idx, 'dialogue_tokens']} tokens):")
        print(f"ID: {df.loc[medium_idx, 'id']}")
        print(f"Dialogue preview: {df.loc[medium_idx, 'dialogue'][:100]}...")
        print(f"Summary ({df.loc[medium_idx, 'summary_tokens']} tokens): {df.loc[medium_idx, 'summary']}")
    
    # Long example
    long_idx = df[df['dialogue_tokens'] > 400].index[0]
    print(f"\nLong conversation example ({df.loc[long_idx, 'dialogue_tokens']} tokens):")
    print(f"ID: {df.loc[long_idx, 'id']}")
    print(f"Dialogue preview: {df.loc[long_idx, 'dialogue'][:100]}...")
    print(f"Summary ({df.loc[long_idx, 'summary_tokens']} tokens): {df.loc[long_idx, 'summary']}")

if __name__ == "__main__":
    analyze_samsum_distribution()