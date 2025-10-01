#!/usr/bin/env python3
"""Create filtered ArXiv dataset with articles between 4k-8k tokens - Efficient version."""

import sys
sys.path.append('.')
from src.data_loading.arxiv_loader import ArXivDataLoader
from transformers import AutoTokenizer
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import time
from multiprocessing import Pool, cpu_count
import numpy as np

def tokenize_batch(args):
    """Tokenize a batch of samples."""
    samples, tokenizer_name, min_tokens, max_tokens = args
    
    # Initialize tokenizer in each process
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    filtered = []
    for sample in samples:
        token_count = len(tokenizer.encode(sample['article'], truncation=False, add_special_tokens=False))
        
        if min_tokens <= token_count <= max_tokens:
            filtered.append({
                'id': sample['id'],
                'article': sample['article'],
                'abstract': sample['abstract'],
                'token_count': token_count  # Store for reference
            })
    
    return filtered

def process_split_parallel(data, tokenizer_name, min_tokens=4000, max_tokens=8000, n_workers=None):
    """Process a split in parallel."""
    if n_workers is None:
        n_workers = min(cpu_count() - 1, 8)  # Leave one CPU free
    
    # Split data into batches
    batch_size = max(len(data) // (n_workers * 10), 100)
    batches = [data[i:i+batch_size] for i in range(0, len(data), batch_size)]
    
    # Prepare arguments for parallel processing
    args = [(batch, tokenizer_name, min_tokens, max_tokens) for batch in batches]
    
    # Process in parallel
    filtered_samples = []
    with Pool(n_workers) as pool:
        results = list(tqdm(
            pool.imap(tokenize_batch, args),
            total=len(batches),
            desc="Processing batches"
        ))
        
        for batch_result in results:
            filtered_samples.extend(batch_result)
    
    return filtered_samples

def main():
    """Create filtered dataset with 4-8k token articles."""
    
    print("Creating Filtered ArXiv Dataset (4k-8k tokens) - Efficient Version")
    print("=" * 80)
    
    start_time = time.time()
    
    # Initialize
    loader = ArXivDataLoader(data_root="datasets/arXiv_full")
    tokenizer_name = "meta-llama/Llama-3.2-1B"
    
    # Create output directory
    output_dir = Path("datasets/arXiv_filtered_4k_8k")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_filtered_samples = []
    
    # Process each split
    for split_name in ['train', 'validation', 'test']:
        print(f"\nProcessing {split_name} split...")
        
        # Load data
        if split_name == 'train':
            data = loader.load_train()
        elif split_name == 'validation':
            data = loader.load_validation()
        else:
            data = loader.load_test()
        
        print(f"Total samples in {split_name}: {len(data)}")
        
        # Filter samples in parallel
        split_start = time.time()
        filtered = process_split_parallel(data, tokenizer_name)
        split_time = time.time() - split_start
        
        print(f"Filtered samples in {split_name}: {len(filtered)}")
        print(f"Percentage retained: {len(filtered)/len(data)*100:.1f}%")
        print(f"Processing time: {split_time:.1f} seconds")
        
        # Add split information to each sample
        for sample in filtered:
            sample['split'] = split_name
        
        all_filtered_samples.extend(filtered)
    
    # Convert to DataFrame
    print(f"\nTotal filtered samples across all splits: {len(all_filtered_samples)}")
    
    df = pd.DataFrame(all_filtered_samples)
    
    # Save as parquet with compression
    print("\nSaving to parquet format...")
    
    # Save as single file
    output_file = output_dir / "arxiv_4k_8k_filtered.parquet"
    df.to_parquet(
        output_file,
        engine='pyarrow',
        compression='snappy',
        index=False
    )
    
    # Also save by split for easier access
    for split in ['train', 'validation', 'test']:
        split_df = df[df['split'] == split]
        split_file = output_dir / f"{split}_4k_8k.parquet"
        split_df.to_parquet(split_file, engine='pyarrow', compression='snappy', index=False)
        print(f"Saved {split} split: {len(split_df)} samples")
    
    # Save metadata
    split_counts = df['split'].value_counts().to_dict()
    
    metadata = {
        'total_samples': len(df),
        'splits': split_counts,
        'token_range': '4k-8k',
        'fields': ['id', 'article', 'abstract', 'split', 'token_count'],
        'tokenizer': tokenizer_name,
        'file_format': 'parquet',
        'compression': 'snappy',
        'average_token_count': df['token_count'].mean(),
        'token_count_std': df['token_count'].std()
    }
    
    import json
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Display final statistics
    total_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("FILTERING COMPLETE!")
    print("=" * 80)
    
    print(f"\nTotal processing time: {total_time/60:.1f} minutes")
    print(f"\nOutput location: {output_dir}")
    print(f"Main file: {output_file}")
    print(f"File size: {output_file.stat().st_size / (1024**2):.1f} MB")
    
    print("\nDataset statistics:")
    for split, count in split_counts.items():
        print(f"  {split}: {count} samples")
    print(f"  Total: {len(df)} samples")
    
    print(f"\nAverage token count: {df['token_count'].mean():.0f} ± {df['token_count'].std():.0f}")
    
    print("\nUsage example:")
    print("```python")
    print("import pandas as pd")
    print("")
    print("# Load all data")
    print(f"df = pd.read_parquet('{output_file}')")
    print("")
    print("# Load specific split")
    print("train_df = pd.read_parquet('datasets/arXiv_filtered_4k_8k/train_4k_8k.parquet')")
    print("```")
    
    # Test loading speed
    print("\nTesting load speed...")
    start = time.time()
    test_df = pd.read_parquet(output_file)
    load_time = time.time() - start
    print(f"Parquet load time: {load_time:.2f} seconds for {len(test_df)} samples")
    
    # Show sample
    print("\nSample data:")
    print(test_df[['id', 'split', 'token_count']].head(10))

if __name__ == "__main__":
    main()