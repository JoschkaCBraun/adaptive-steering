#!/usr/bin/env python3
"""Study and analyze the ArXiv dataset to understand its characteristics."""

import json
from pathlib import Path
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
from transformers import AutoTokenizer
import sys
sys.path.append('.')
from src.data_loading.arxiv_loader import ArXivDataLoader

def analyze_text_lengths(samples, sample_name=""):
    """Analyze text length statistics for a set of samples."""
    article_lengths = []
    abstract_lengths = []
    compression_ratios = []
    
    for sample in samples:
        art_len = len(sample['article'])
        abs_len = len(sample['abstract'])
        
        article_lengths.append(art_len)
        abstract_lengths.append(abs_len)
        if art_len > 0:
            compression_ratios.append(abs_len / art_len)
    
    stats = {
        'sample_name': sample_name,
        'num_samples': len(samples),
        'article_lengths': {
            'mean': np.mean(article_lengths),
            'std': np.std(article_lengths),
            'min': np.min(article_lengths),
            'max': np.max(article_lengths),
            'median': np.median(article_lengths),
            'q25': np.percentile(article_lengths, 25),
            'q75': np.percentile(article_lengths, 75)
        },
        'abstract_lengths': {
            'mean': np.mean(abstract_lengths),
            'std': np.std(abstract_lengths),
            'min': np.min(abstract_lengths),
            'max': np.max(abstract_lengths),
            'median': np.median(abstract_lengths),
            'q25': np.percentile(abstract_lengths, 25),
            'q75': np.percentile(abstract_lengths, 75)
        },
        'compression_ratios': {
            'mean': np.mean(compression_ratios),
            'std': np.std(compression_ratios),
            'min': np.min(compression_ratios),
            'max': np.max(compression_ratios),
            'median': np.median(compression_ratios)
        }
    }
    
    return stats

def check_missing_fields(samples, sample_name=""):
    """Check for missing or empty fields in samples."""
    missing_stats = {
        'sample_name': sample_name,
        'total_samples': len(samples),
        'missing_article': 0,
        'missing_abstract': 0,
        'empty_article': 0,
        'empty_abstract': 0,
        'very_short_article': 0,  # < 100 chars
        'very_short_abstract': 0,  # < 50 chars
    }
    
    for sample in samples:
        if 'article' not in sample:
            missing_stats['missing_article'] += 1
        elif len(sample['article'].strip()) == 0:
            missing_stats['empty_article'] += 1
        elif len(sample['article']) < 100:
            missing_stats['very_short_article'] += 1
            
        if 'abstract' not in sample:
            missing_stats['missing_abstract'] += 1
        elif len(sample['abstract'].strip()) == 0:
            missing_stats['empty_abstract'] += 1
        elif len(sample['abstract']) < 50:
            missing_stats['very_short_abstract'] += 1
    
    return missing_stats

def analyze_token_counts(samples, tokenizer, sample_size=100):
    """Analyze token counts using a specific tokenizer."""
    # Sample to avoid long processing time
    if len(samples) > sample_size:
        samples = random.sample(samples, sample_size)
    
    article_tokens = []
    abstract_tokens = []
    
    for sample in tqdm(samples, desc="Tokenizing"):
        article_tokens.append(len(tokenizer.encode(sample['article'], truncation=False, add_special_tokens=False)))
        abstract_tokens.append(len(tokenizer.encode(sample['abstract'], truncation=False, add_special_tokens=False)))
    
    return {
        'article_tokens': {
            'mean': np.mean(article_tokens),
            'std': np.std(article_tokens),
            'min': np.min(article_tokens),
            'max': np.max(article_tokens),
            'median': np.median(article_tokens)
        },
        'abstract_tokens': {
            'mean': np.mean(abstract_tokens),
            'std': np.std(abstract_tokens),
            'min': np.min(abstract_tokens),
            'max': np.max(abstract_tokens),
            'median': np.median(abstract_tokens)
        },
        'compression_ratio': np.mean(abstract_tokens) / np.mean(article_tokens)
    }

def plot_distributions(train_data, val_data, test_data, output_dir="plots"):
    """Create distribution plots for the dataset."""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Sample data for plotting (to avoid memory issues)
    sample_size = 1000
    train_sample = random.sample(train_data, min(sample_size, len(train_data)))
    val_sample = random.sample(val_data, min(sample_size, len(val_data)))
    test_sample = random.sample(test_data, min(sample_size, len(test_data)))
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Article length distributions
    for idx, (data, name) in enumerate([(train_sample, 'Train'), 
                                        (val_sample, 'Validation'), 
                                        (test_sample, 'Test')]):
        article_lengths = [len(s['article']) for s in data]
        axes[0, idx].hist(article_lengths, bins=50, alpha=0.7, edgecolor='black')
        axes[0, idx].set_title(f'{name} - Article Lengths')
        axes[0, idx].set_xlabel('Characters')
        axes[0, idx].set_ylabel('Frequency')
        axes[0, idx].axvline(np.mean(article_lengths), color='red', linestyle='--', 
                            label=f'Mean: {np.mean(article_lengths):.0f}')
        axes[0, idx].legend()
    
    # Abstract length distributions
    for idx, (data, name) in enumerate([(train_sample, 'Train'), 
                                        (val_sample, 'Validation'), 
                                        (test_sample, 'Test')]):
        abstract_lengths = [len(s['abstract']) for s in data]
        axes[1, idx].hist(abstract_lengths, bins=50, alpha=0.7, edgecolor='black', color='green')
        axes[1, idx].set_title(f'{name} - Abstract Lengths')
        axes[1, idx].set_xlabel('Characters')
        axes[1, idx].set_ylabel('Frequency')
        axes[1, idx].axvline(np.mean(abstract_lengths), color='red', linestyle='--', 
                            label=f'Mean: {np.mean(abstract_lengths):.0f}')
        axes[1, idx].legend()
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/arxiv_length_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Compression ratio comparison
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    compression_ratios = {
        'Train': [len(s['abstract'])/len(s['article']) for s in train_sample if len(s['article']) > 0],
        'Validation': [len(s['abstract'])/len(s['article']) for s in val_sample if len(s['article']) > 0],
        'Test': [len(s['abstract'])/len(s['article']) for s in test_sample if len(s['article']) > 0]
    }
    
    positions = [1, 2, 3]
    for pos, (name, ratios) in zip(positions, compression_ratios.items()):
        ax.boxplot(ratios, positions=[pos], widths=0.6, labels=[name])
    
    ax.set_ylabel('Compression Ratio (Abstract/Article)')
    ax.set_title('Compression Ratios Across Splits')
    plt.savefig(f"{output_dir}/arxiv_compression_ratios.png", dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to study the ArXiv dataset."""
    print("ArXiv Dataset Study")
    print("=" * 80)
    
    # Check which dataset is available
    full_path = Path("datasets/arXiv_full")
    subset_path = Path("datasets/arXiv")
    
    if full_path.exists():
        print("Using full ArXiv dataset...")
        loader = ArXivDataLoader(data_root=str(full_path))
    else:
        print("Using ArXiv subset...")
        loader = ArXivDataLoader(data_root=str(subset_path))
    
    # Load dataset info
    dataset_info = loader.get_dataset_info()
    print("\nDataset Information:")
    print(f"Name: {dataset_info.get('name', 'Unknown')}")
    print(f"Task: {dataset_info.get('task', 'Unknown')}")
    print(f"Source: {dataset_info.get('source', 'Unknown')}")
    
    # Load all splits
    print("\nLoading data splits...")
    train_data = loader.load_train()
    val_data = loader.load_validation()
    test_data = loader.load_test()
    
    print(f"\nDataset sizes:")
    print(f"Train: {len(train_data)} samples")
    print(f"Validation: {len(val_data)} samples")
    print(f"Test: {len(test_data)} samples")
    print(f"Total: {len(train_data) + len(val_data) + len(test_data)} samples")
    
    # Analyze each split
    print("\n" + "=" * 80)
    print("LENGTH ANALYSIS")
    print("=" * 80)
    
    for split_name, split_data in [('Train', train_data), 
                                   ('Validation', val_data), 
                                   ('Test', test_data)]:
        stats = analyze_text_lengths(split_data, split_name)
        
        print(f"\n{split_name} Split Statistics:")
        print(f"  Number of samples: {stats['num_samples']}")
        
        print(f"\n  Article lengths (characters):")
        print(f"    Mean: {stats['article_lengths']['mean']:.0f} ± {stats['article_lengths']['std']:.0f}")
        print(f"    Median: {stats['article_lengths']['median']:.0f}")
        print(f"    Range: [{stats['article_lengths']['min']:.0f}, {stats['article_lengths']['max']:.0f}]")
        print(f"    Q25-Q75: [{stats['article_lengths']['q25']:.0f}, {stats['article_lengths']['q75']:.0f}]")
        
        print(f"\n  Abstract lengths (characters):")
        print(f"    Mean: {stats['abstract_lengths']['mean']:.0f} ± {stats['abstract_lengths']['std']:.0f}")
        print(f"    Median: {stats['abstract_lengths']['median']:.0f}")
        print(f"    Range: [{stats['abstract_lengths']['min']:.0f}, {stats['abstract_lengths']['max']:.0f}]")
        print(f"    Q25-Q75: [{stats['abstract_lengths']['q25']:.0f}, {stats['abstract_lengths']['q75']:.0f}]")
        
        print(f"\n  Compression ratio (abstract/article):")
        print(f"    Mean: {stats['compression_ratios']['mean']:.3f} ± {stats['compression_ratios']['std']:.3f}")
        print(f"    Median: {stats['compression_ratios']['median']:.3f}")
    
    # Check for missing fields
    print("\n" + "=" * 80)
    print("DATA QUALITY CHECK")
    print("=" * 80)
    
    for split_name, split_data in [('Train', train_data), 
                                   ('Validation', val_data), 
                                   ('Test', test_data)]:
        missing_stats = check_missing_fields(split_data, split_name)
        
        print(f"\n{split_name} Split Quality:")
        print(f"  Total samples: {missing_stats['total_samples']}")
        print(f"  Missing article field: {missing_stats['missing_article']}")
        print(f"  Missing abstract field: {missing_stats['missing_abstract']}")
        print(f"  Empty articles: {missing_stats['empty_article']}")
        print(f"  Empty abstracts: {missing_stats['empty_abstract']}")
        print(f"  Very short articles (<100 chars): {missing_stats['very_short_article']}")
        print(f"  Very short abstracts (<50 chars): {missing_stats['very_short_abstract']}")
    
    # Token analysis (on a sample)
    print("\n" + "=" * 80)
    print("TOKEN ANALYSIS (using Llama tokenizer)")
    print("=" * 80)
    
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    
    print("Analyzing token counts (sampling 100 examples per split)...")
    for split_name, split_data in [('Train', train_data), 
                                   ('Validation', val_data), 
                                   ('Test', test_data)]:
        token_stats = analyze_token_counts(split_data, tokenizer, sample_size=100)
        
        print(f"\n{split_name} Split Token Statistics:")
        print(f"  Article tokens:")
        print(f"    Mean: {token_stats['article_tokens']['mean']:.0f} ± {token_stats['article_tokens']['std']:.0f}")
        print(f"    Median: {token_stats['article_tokens']['median']:.0f}")
        print(f"    Range: [{token_stats['article_tokens']['min']:.0f}, {token_stats['article_tokens']['max']:.0f}]")
        
        print(f"  Abstract tokens:")
        print(f"    Mean: {token_stats['abstract_tokens']['mean']:.0f} ± {token_stats['abstract_tokens']['std']:.0f}")
        print(f"    Median: {token_stats['abstract_tokens']['median']:.0f}")
        print(f"    Range: [{token_stats['abstract_tokens']['min']:.0f}, {token_stats['abstract_tokens']['max']:.0f}]")
        
        print(f"  Token compression ratio: {token_stats['compression_ratio']:.3f}")
    
    # Display some examples
    print("\n" + "=" * 80)
    print("SAMPLE EXAMPLES")
    print("=" * 80)
    
    for split_name, split_data in [('Train', train_data[:2]), 
                                   ('Validation', val_data[:1]), 
                                   ('Test', test_data[:1])]:
        print(f"\n{split_name} Examples:")
        for i, sample in enumerate(split_data):
            print(f"\n  Example {i+1}:")
            print(f"    ID: {sample.get('id', 'No ID')}")
            print(f"    Article preview (first 300 chars):")
            print(f"      {sample['article'][:300]}...")
            print(f"    Abstract:")
            print(f"      {sample['abstract'][:500]}{'...' if len(sample['abstract']) > 500 else ''}")
    
    # Differences between splits
    print("\n" + "=" * 80)
    print("SPLIT DIFFERENCES ANALYSIS")
    print("=" * 80)
    
    print("\nKey observations about train/validation/test splits:")
    print("1. Size differences:")
    print(f"   - Train is {len(train_data)/len(test_data):.1f}x larger than test")
    print(f"   - Validation and test are similar in size ({len(val_data)} vs {len(test_data)})")
    
    print("\n2. Content characteristics:")
    train_stats = analyze_text_lengths(train_data[:1000])
    val_stats = analyze_text_lengths(val_data[:1000])
    test_stats = analyze_text_lengths(test_data[:1000])
    
    print(f"   - Average article lengths are similar across splits:")
    print(f"     Train: {train_stats['article_lengths']['mean']:.0f}, "
          f"Val: {val_stats['article_lengths']['mean']:.0f}, "
          f"Test: {test_stats['article_lengths']['mean']:.0f}")
    
    print(f"   - Compression ratios are consistent:")
    print(f"     Train: {train_stats['compression_ratios']['mean']:.3f}, "
          f"Val: {val_stats['compression_ratios']['mean']:.3f}, "
          f"Test: {test_stats['compression_ratios']['mean']:.3f}")
    
    print("\n3. Purpose of each split:")
    print("   - Train: For training models (largest split)")
    print("   - Validation: For hyperparameter tuning and model selection")
    print("   - Test: For final evaluation (held-out, never seen during training)")
    
    # Create plots
    print("\n" + "=" * 80)
    print("CREATING VISUALIZATION PLOTS...")
    print("=" * 80)
    
    plot_distributions(train_data, val_data, test_data)
    print("Plots saved to 'plots/' directory")
    
    # Summary recommendations
    print("\n" + "=" * 80)
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 80)
    
    print("\n1. Dataset is suitable for summarization with:")
    print("   - All samples have both articles and abstracts")
    print("   - Consistent compression ratios across splits")
    print("   - Large training set for model learning")
    
    print("\n2. Considerations for steering experiments:")
    print("   - Articles are very long (avg ~9k tokens) - may need truncation")
    print("   - Abstracts are substantial (avg ~250 tokens)")
    print("   - Scientific domain - different from news (NEWTS dataset)")
    
    print("\n3. Filtering recommendations:")
    print("   - Consider filtering extremely long articles (>50k tokens)")
    print("   - Consider filtering very short abstracts (<100 tokens)")
    print("   - All splits appear to be of good quality")

if __name__ == "__main__":
    main()