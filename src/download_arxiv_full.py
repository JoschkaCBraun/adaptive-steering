#!/usr/bin/env python3
"""Download the full ArXiv Summarization dataset with progress tracking."""

import os
from pathlib import Path
from datasets import load_dataset
import json
from tqdm import tqdm
import time

def download_arxiv_full():
    """Download the full ArXiv Summarization dataset."""
    
    print("Downloading FULL ArXiv Summarization dataset from Hugging Face...")
    print("Expected sizes: Train ~203k, Validation ~6.4k, Test ~6.4k samples")
    print("This will take significant time and disk space!\n")
    
    start_time = time.time()
    
    # Create the arXiv directory
    arxiv_dir = Path("datasets/arXiv_full")
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load the dataset
        print("Loading dataset from Hugging Face (this may take 10-30 minutes)...")
        dataset = load_dataset("ccdv/arxiv-summarization")
        
        print("\nDataset loaded successfully!")
        
        # Save dataset splits
        for split_name, split_data in dataset.items():
            print(f"\nProcessing {split_name} split with {len(split_data)} samples...")
            
            # Create split directory
            split_dir = arxiv_dir / split_name
            split_dir.mkdir(exist_ok=True)
            
            # Save data in batches to avoid memory issues
            batch_size = 1000
            total_batches = (len(split_data) + batch_size - 1) // batch_size
            
            for batch_idx in tqdm(range(total_batches), desc=f"Saving {split_name}"):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(split_data))
                
                batch_data = []
                for j in range(start_idx, end_idx):
                    item = split_data[j]
                    batch_data.append({
                        'article': item['article'],
                        'abstract': item['abstract'],
                        'id': item.get('id', f"{split_name}_{j}")
                    })
                
                # Save batch
                batch_file = split_dir / f"batch_{batch_idx:04d}.json"
                with open(batch_file, 'w') as f:
                    json.dump(batch_data, f, indent=2)
            
            # Save metadata
            metadata = {
                'split': split_name,
                'total_samples': len(split_data),
                'batch_size': batch_size,
                'num_batches': total_batches
            }
            
            with open(split_dir / 'metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)
        
        # Save overall dataset info
        dataset_info = {
            'name': 'ArXiv Summarization (Full)',
            'source': 'https://huggingface.co/datasets/ccdv/arxiv-summarization',
            'splits': list(dataset.keys()),
            'task': 'abstractive summarization',
            'is_full_dataset': True,
            'format': {
                'article': 'Full text of the scientific article',
                'abstract': 'Abstract/summary of the article',
                'id': 'Unique identifier for each sample'
            },
            'statistics': {
                split: len(data) for split, data in dataset.items()
            }
        }
        
        with open(arxiv_dir / 'dataset_info.json', 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        elapsed_time = time.time() - start_time
        print(f"\nArXiv dataset successfully downloaded to datasets/arXiv_full/")
        print(f"Total time: {elapsed_time/60:.1f} minutes")
        
        # Print final statistics
        print("\nDataset statistics:")
        for split_name, split_data in dataset.items():
            print(f"  {split_name}: {len(split_data)} samples")
            
    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("\nTip: The download may fail due to:")
        print("- Network timeouts (try again with better connection)")
        print("- Memory constraints (the dataset is large)")
        print("- Disk space issues")
        print("\nYou can use the subset version for initial experiments.")

if __name__ == "__main__":
    download_arxiv_full()