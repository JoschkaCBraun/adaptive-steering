#!/usr/bin/env python3
"""Download and save the ArXiv Summarization dataset."""

import os
from pathlib import Path
from datasets import load_dataset
import json
from tqdm import tqdm

def download_arxiv_dataset():
    """Download the ArXiv Summarization dataset and save it to the datasets folder."""
    
    print("Downloading ArXiv Summarization dataset from Hugging Face...")
    print("This may take a while for the first download...")
    
    # Load the dataset
    dataset = load_dataset("ccdv/arxiv-summarization")
    
    # Create the arXiv directory
    arxiv_dir = Path("datasets/arXiv")
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    
    # Save dataset splits
    for split_name, split_data in dataset.items():
        print(f"\nProcessing {split_name} split with {len(split_data)} samples...")
        
        # Create split directory
        split_dir = arxiv_dir / split_name
        split_dir.mkdir(exist_ok=True)
        
        # Save data in batches to avoid memory issues
        batch_size = 1000
        for i in tqdm(range(0, len(split_data), batch_size)):
            batch_end = min(i + batch_size, len(split_data))
            batch_data = []
            
            for j in range(i, batch_end):
                item = split_data[j]
                batch_data.append({
                    'article': item['article'],
                    'abstract': item['abstract'],
                    'id': item.get('id', f"{split_name}_{j}")
                })
            
            # Save batch
            batch_file = split_dir / f"batch_{i // batch_size:04d}.json"
            with open(batch_file, 'w') as f:
                json.dump(batch_data, f, indent=2)
        
        # Save metadata
        metadata = {
            'split': split_name,
            'total_samples': len(split_data),
            'batch_size': batch_size,
            'num_batches': (len(split_data) + batch_size - 1) // batch_size
        }
        
        with open(split_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
    
    # Save overall dataset info
    dataset_info = {
        'name': 'ArXiv Summarization',
        'source': 'https://huggingface.co/datasets/ccdv/arxiv-summarization',
        'splits': list(dataset.keys()),
        'task': 'abstractive summarization',
        'format': {
            'article': 'Full text of the scientific article',
            'abstract': 'Abstract/summary of the article',
            'id': 'Unique identifier for each sample'
        }
    }
    
    with open(arxiv_dir / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print("\nArXiv dataset successfully downloaded and saved to datasets/arXiv/")
    
    # Print basic statistics
    for split_name, split_data in dataset.items():
        print(f"\n{split_name} split: {len(split_data)} samples")

if __name__ == "__main__":
    download_arxiv_dataset()