#!/usr/bin/env python3
"""Create filtered ArXiv dataset with articles between 4k-8k tokens."""

import sys
sys.path.append('.')
from src.data_loading.arxiv_loader import ArXivDataLoader
from transformers import AutoTokenizer
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

def filter_by_token_length(samples, tokenizer, min_tokens=4000, max_tokens=8000):
    """Filter samples by token length."""
    filtered_samples = []
    
    for sample in tqdm(samples, desc="Filtering by token length"):
        token_count = len(tokenizer.encode(sample['article'], truncation=False, add_special_tokens=False))
        
        if min_tokens <= token_count <= max_tokens:
            filtered_samples.append({
                'id': sample['id'],
                'article': sample['article'],
                'abstract': sample['abstract']
            })
    
    return filtered_samples

def main():
    """Create filtered dataset with 4-8k token articles."""
    
    print("Creating Filtered ArXiv Dataset (4k-8k tokens)")
    print("=" * 80)
    
    # Initialize
    loader = ArXivDataLoader(data_root="datasets/arXiv_full")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    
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
        
        # Filter samples
        filtered = filter_by_token_length(data, tokenizer)
        
        print(f"Filtered samples in {split_name}: {len(filtered)}")
        print(f"Percentage retained: {len(filtered)/len(data)*100:.1f}%")
        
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
        compression='snappy',  # Good balance of speed and compression
        index=False
    )
    
    # Also save split information
    split_counts = df['split'].value_counts().to_dict()
    
    # Save metadata
    metadata = {
        'total_samples': len(df),
        'splits': split_counts,
        'token_range': '4k-8k',
        'fields': ['id', 'article', 'abstract', 'split'],
        'tokenizer': 'meta-llama/Llama-3.2-1B',
        'file_format': 'parquet',
        'compression': 'snappy'
    }
    
    import json
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Display final statistics
    print("\n" + "=" * 80)
    print("FILTERING COMPLETE!")
    print("=" * 80)
    
    print(f"\nOutput location: {output_dir}")
    print(f"Main file: {output_file}")
    print(f"File size: {output_file.stat().st_size / (1024**2):.1f} MB")
    
    print("\nDataset statistics:")
    for split, count in split_counts.items():
        print(f"  {split}: {count} samples")
    print(f"  Total: {len(df)} samples")
    
    print("\nUsage example:")
    print("```python")
    print("import pandas as pd")
    print(f"df = pd.read_parquet('{output_file}')")
    print("print(df.head())")
    print("```")
    
    # Test loading speed
    print("\nTesting load speed...")
    import time
    start = time.time()
    test_df = pd.read_parquet(output_file)
    load_time = time.time() - start
    print(f"Parquet load time: {load_time:.2f} seconds")
    
    # Show sample
    print("\nSample data:")
    print(test_df[['id', 'split']].head())

if __name__ == "__main__":
    main()