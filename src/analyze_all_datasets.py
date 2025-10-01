#!/usr/bin/env python3
"""Analyze statistics for NEWTS, SamSum, and ArXiv datasets."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, Tuple
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.load_datasets import load_newts_dataframe
from src.data_loading.samsum_loader import SamSumDataLoader
from src.data_loading.arxiv_loader import ArXivDataLoader


def calculate_statistics(lengths: list) -> Dict[str, float]:
    """Calculate mean, variance, and std for a list of lengths."""
    if not lengths:
        return {"mean": 0, "variance": 0, "std": 0}
    
    mean = np.mean(lengths)
    variance = np.var(lengths, ddof=1)  # Sample variance
    std = np.std(lengths, ddof=1)
    
    return {
        "mean": float(mean),
        "variance": float(variance),
        "std": float(std)
    }


def analyze_newts() -> Dict:
    """Analyze NEWTS dataset statistics."""
    print("Analyzing NEWTS dataset...")
    
    # Load both train and test
    train_df = load_newts_dataframe(load_test_set=False)
    test_df = load_newts_dataframe(load_test_set=True)
    
    # Combine for full statistics
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # Calculate lengths (assuming text is already tokenized or we count words)
    article_lengths = [len(row['article'].split()) for _, row in full_df.iterrows()]
    # NEWTS has two summaries, we'll analyze summary1
    summary_lengths = [len(row['summary1'].split()) for _, row in full_df.iterrows()]
    
    # Calculate compression ratios
    compression_ratios = [s/a for a, s in zip(article_lengths, summary_lengths) if a > 0]
    
    return {
        "dataset": "NEWTS",
        "total_samples": len(full_df),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "article_stats": calculate_statistics(article_lengths),
        "summary_stats": calculate_statistics(summary_lengths),
        "compression_ratio": calculate_statistics(compression_ratios),
        "article_length_range": (min(article_lengths), max(article_lengths)),
        "summary_length_range": (min(summary_lengths), max(summary_lengths))
    }


def analyze_samsum() -> Dict:
    """Analyze SamSum dataset statistics."""
    print("Analyzing SamSum dataset...")
    
    loader = SamSumDataLoader()
    
    # Load all splits
    train_data = loader.load_train()
    val_data = loader.load_validation()
    test_data = loader.load_test()
    
    all_data = train_data + val_data + test_data
    
    # Calculate lengths
    dialogue_lengths = [len(item['dialogue'].split()) for item in all_data]
    summary_lengths = [len(item['summary'].split()) for item in all_data]
    
    # Calculate compression ratios
    compression_ratios = [s/d for d, s in zip(dialogue_lengths, summary_lengths) if d > 0]
    
    return {
        "dataset": "SamSum",
        "total_samples": len(all_data),
        "train_samples": len(train_data),
        "validation_samples": len(val_data),
        "test_samples": len(test_data),
        "dialogue_stats": calculate_statistics(dialogue_lengths),
        "summary_stats": calculate_statistics(summary_lengths),
        "compression_ratio": calculate_statistics(compression_ratios),
        "dialogue_length_range": (min(dialogue_lengths), max(dialogue_lengths)),
        "summary_length_range": (min(summary_lengths), max(summary_lengths))
    }


def analyze_arxiv() -> Dict:
    """Analyze ArXiv dataset statistics."""
    print("Analyzing ArXiv dataset...")
    
    loader = ArXivDataLoader()
    
    # Load all splits
    train_data = loader.load_train()
    val_data = loader.load_validation()
    test_data = loader.load_test()
    
    all_data = train_data + val_data + test_data
    
    # Calculate lengths
    article_lengths = [len(item['article'].split()) for item in all_data]
    abstract_lengths = [len(item['abstract'].split()) for item in all_data]
    
    # Calculate compression ratios
    compression_ratios = [a/art for art, a in zip(article_lengths, abstract_lengths) if art > 0]
    
    return {
        "dataset": "ArXiv",
        "total_samples": len(all_data),
        "train_samples": len(train_data),
        "validation_samples": len(val_data),
        "test_samples": len(test_data),
        "article_stats": calculate_statistics(article_lengths),
        "abstract_stats": calculate_statistics(abstract_lengths),
        "compression_ratio": calculate_statistics(compression_ratios),
        "article_length_range": (min(article_lengths), max(article_lengths)),
        "abstract_length_range": (min(abstract_lengths), max(abstract_lengths))
    }


def main():
    """Main function to analyze all datasets."""
    results = {}
    
    # Analyze each dataset
    try:
        results['newts'] = analyze_newts()
    except Exception as e:
        print(f"Error analyzing NEWTS: {e}")
        results['newts'] = {"error": str(e)}
    
    try:
        results['samsum'] = analyze_samsum()
    except Exception as e:
        print(f"Error analyzing SamSum: {e}")
        results['samsum'] = {"error": str(e)}
    
    try:
        results['arxiv'] = analyze_arxiv()
    except Exception as e:
        print(f"Error analyzing ArXiv: {e}")
        results['arxiv'] = {"error": str(e)}
    
    # Save results
    output_file = Path(__file__).parent.parent / "dataset_statistics.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Print summary
    for dataset_name, stats in results.items():
        if "error" not in stats:
            print(f"\n{stats.get('dataset', dataset_name).upper()} Dataset:")
            print(f"  Total samples: {stats.get('total_samples', 'N/A')}")
            if dataset_name == 'newts':
                print(f"  Article length: {stats['article_stats']['mean']:.1f} ± {stats['article_stats']['std']:.1f} words")
                print(f"  Summary length: {stats['summary_stats']['mean']:.1f} ± {stats['summary_stats']['std']:.1f} words")
            elif dataset_name == 'samsum':
                print(f"  Dialogue length: {stats['dialogue_stats']['mean']:.1f} ± {stats['dialogue_stats']['std']:.1f} words")
                print(f"  Summary length: {stats['summary_stats']['mean']:.1f} ± {stats['summary_stats']['std']:.1f} words")
            elif dataset_name == 'arxiv':
                print(f"  Article length: {stats['article_stats']['mean']:.1f} ± {stats['article_stats']['std']:.1f} words")
                print(f"  Abstract length: {stats['abstract_stats']['mean']:.1f} ± {stats['abstract_stats']['std']:.1f} words")
            print(f"  Compression ratio: {stats['compression_ratio']['mean']:.3f} ± {stats['compression_ratio']['std']:.3f}")


if __name__ == "__main__":
    main()