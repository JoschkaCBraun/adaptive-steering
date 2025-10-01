#!/usr/bin/env python3
"""Download a subset of the ArXiv Summarization dataset for testing."""

import os
from pathlib import Path
from datasets import load_dataset
import json
from tqdm import tqdm

def download_arxiv_subset(max_samples=100):
    """Download a subset of the ArXiv Summarization dataset."""
    
    print(f"Downloading ArXiv Summarization dataset subset ({max_samples} samples per split)...")
    
    # Create the arXiv directory
    arxiv_dir = Path("datasets/arXiv")
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    
    # Load the dataset in streaming mode to avoid downloading everything
    dataset = load_dataset("ccdv/arxiv-summarization", streaming=True)
    
    # Process each split
    for split_name in ['train', 'validation', 'test']:
        print(f"\nProcessing {split_name} split...")
        
        # Create split directory
        split_dir = arxiv_dir / split_name
        split_dir.mkdir(exist_ok=True)
        
        # Get the streaming dataset for this split
        if split_name in dataset:
            split_data = dataset[split_name]
            
            # Collect samples
            samples = []
            for i, item in enumerate(tqdm(split_data, desc=f"Downloading {split_name}", total=max_samples)):
                if i >= max_samples:
                    break
                    
                samples.append({
                    'article': item['article'],
                    'abstract': item['abstract'],
                    'id': item.get('id', f"{split_name}_{i}")
                })
            
            # Save the samples
            subset_file = split_dir / 'subset.json'
            with open(subset_file, 'w') as f:
                json.dump(samples, f, indent=2)
            
            # Save metadata
            metadata = {
                'split': split_name,
                'total_samples': len(samples),
                'is_subset': True,
                'max_samples': max_samples
            }
            
            with open(split_dir / 'metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"Saved {len(samples)} samples for {split_name}")
    
    # Save overall dataset info
    dataset_info = {
        'name': 'ArXiv Summarization (Subset)',
        'source': 'https://huggingface.co/datasets/ccdv/arxiv-summarization',
        'splits': ['train', 'validation', 'test'],
        'task': 'abstractive summarization',
        'is_subset': True,
        'samples_per_split': max_samples,
        'format': {
            'article': 'Full text of the scientific article',
            'abstract': 'Abstract/summary of the article',
            'id': 'Unique identifier for each sample'
        }
    }
    
    with open(arxiv_dir / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print(f"\nArXiv dataset subset successfully downloaded and saved to datasets/arXiv/")
    print("To download the full dataset, run download_arxiv_dataset.py")

if __name__ == "__main__":
    download_arxiv_subset(100)  # Download 100 samples per split