#!/usr/bin/env python3
"""Filter ArXiv dataset by abstract length (150-300 tokens) and combine all splits."""

import pandas as pd
from transformers import AutoTokenizer
from tqdm import tqdm
from pathlib import Path
import time

def filter_by_abstract_tokens(df, tokenizer, min_tokens=150, max_tokens=300):
    """Filter dataframe by abstract token length."""
    
    print(f"Filtering abstracts between {min_tokens}-{max_tokens} tokens...")
    
    # Add abstract token counts
    abstract_tokens = []
    keep_indices = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing abstracts"):
        abstract = row['abstract']
        token_count = len(tokenizer.encode(abstract, truncation=False, add_special_tokens=False))
        
        if min_tokens <= token_count <= max_tokens:
            abstract_tokens.append(token_count)
            keep_indices.append(idx)
    
    # Filter dataframe
    filtered_df = df.loc[keep_indices].copy()
    filtered_df['abstract_tokens'] = abstract_tokens
    
    return filtered_df

def main():
    """Filter dataset by abstract length and combine splits."""
    
    print("Filtering ArXiv Dataset by Abstract Length (150-300 tokens)")
    print("=" * 80)
    
    start_time = time.time()
    
    # Load the already filtered dataset (4k-8k article tokens)
    print("\nLoading filtered dataset (4k-8k article tokens)...")
    input_file = "datasets/arXiv_filtered_4k_8k/arxiv_4k_8k_filtered.parquet"
    df = pd.read_parquet(input_file)
    print(f"Loaded {len(df)} samples")
    
    # Show split distribution before filtering
    print("\nSplit distribution before filtering:")
    print(df['split'].value_counts())
    
    # Initialize tokenizer
    print("\nInitializing tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    
    # Filter by abstract length
    filtered_df = filter_by_abstract_tokens(df, tokenizer, min_tokens=150, max_tokens=300)
    
    print(f"\nFiltered from {len(df)} to {len(filtered_df)} samples")
    print(f"Retention rate: {len(filtered_df)/len(df)*100:.1f}%")
    
    # Remove split column since we're combining everything
    filtered_df = filtered_df.drop(columns=['split'])
    
    # Create output directory
    output_dir = Path("datasets/arXiv_final_filtered")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save filtered dataset
    output_file = output_dir / "arxiv_4k8k_abstract150_300.parquet"
    print(f"\nSaving to {output_file}...")
    
    filtered_df.to_parquet(
        output_file,
        engine='pyarrow',
        compression='snappy',
        index=False
    )
    
    # Save metadata
    metadata = {
        'total_samples': len(filtered_df),
        'article_token_range': '4k-8k',
        'abstract_token_range': '150-300',
        'fields': ['id', 'article', 'abstract', 'token_count', 'abstract_tokens'],
        'tokenizer': 'meta-llama/Llama-3.2-1B',
        'file_format': 'parquet',
        'compression': 'snappy',
        'source_splits_combined': True,
        'statistics': {
            'avg_article_tokens': filtered_df['token_count'].mean(),
            'std_article_tokens': filtered_df['token_count'].std(),
            'avg_abstract_tokens': filtered_df['abstract_tokens'].mean(),
            'std_abstract_tokens': filtered_df['abstract_tokens'].std()
        }
    }
    
    import json
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Display final statistics
    total_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("FILTERING COMPLETE!")
    print("=" * 80)
    
    print(f"\nTotal processing time: {total_time:.1f} seconds")
    print(f"Output file: {output_file}")
    print(f"File size: {output_file.stat().st_size / (1024**2):.1f} MB")
    print(f"Total samples: {len(filtered_df)}")
    
    print("\nArticle token statistics:")
    print(f"  Mean: {filtered_df['token_count'].mean():.0f} ± {filtered_df['token_count'].std():.0f}")
    print(f"  Range: [{filtered_df['token_count'].min()}, {filtered_df['token_count'].max()}]")
    
    print("\nAbstract token statistics:")
    print(f"  Mean: {filtered_df['abstract_tokens'].mean():.0f} ± {filtered_df['abstract_tokens'].std():.0f}")
    print(f"  Range: [{filtered_df['abstract_tokens'].min()}, {filtered_df['abstract_tokens'].max()}]")
    
    print("\nUsage example:")
    print("```python")
    print("import pandas as pd")
    print(f"df = pd.read_parquet('{output_file}')")
    print("print(f'Loaded {len(df)} samples')")
    print("print(df.columns)  # ['id', 'article', 'abstract', 'token_count', 'abstract_tokens']")
    print("```")
    
    # Test loading speed
    print("\nTesting load speed...")
    start = time.time()
    test_df = pd.read_parquet(output_file)
    load_time = time.time() - start
    print(f"Parquet load time: {load_time:.2f} seconds for {len(test_df)} samples")
    
    # Show sample
    print("\nSample data:")
    print(test_df[['id', 'token_count', 'abstract_tokens']].head(5))

if __name__ == "__main__":
    main()