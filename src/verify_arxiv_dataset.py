#!/usr/bin/env python3
"""Verify ArXiv dataset and display basic statistics."""

from data_loading.arxiv_loader import ArXivDataLoader
import json

def main():
    """Verify the ArXiv dataset and display statistics."""
    
    # Initialize loader
    loader = ArXivDataLoader()
    
    # Get and display dataset info
    print("ArXiv Dataset Information")
    print("=" * 50)
    
    dataset_info = loader.get_dataset_info()
    print(f"Name: {dataset_info.get('name', 'Unknown')}")
    print(f"Source: {dataset_info.get('source', 'Unknown')}")
    print(f"Task: {dataset_info.get('task', 'Unknown')}")
    print(f"Is Subset: {dataset_info.get('is_subset', False)}")
    
    # Get statistics
    print("\nDataset Statistics")
    print("=" * 50)
    
    stats = loader.get_stats()
    
    for split, split_stats in stats['splits'].items():
        print(f"\n{split.upper()} Split:")
        print(f"  Total samples: {split_stats['total_samples']}")
        print(f"  Avg article length: {split_stats['avg_article_length']:.0f} chars")
        print(f"  Avg abstract length: {split_stats['avg_abstract_length']:.0f} chars")
    
    # Load and display a sample
    print("\nSample Article (from train set)")
    print("=" * 50)
    
    train_samples = loader.load_train(max_samples=1)
    if train_samples:
        sample = train_samples[0]
        print(f"ID: {sample['id']}")
        print(f"Article length: {len(sample['article'])} chars")
        print(f"Abstract length: {len(sample['abstract'])} chars")
        print(f"\nArticle preview (first 500 chars):")
        print(sample['article'][:500] + "...")
        print(f"\nAbstract:")
        print(sample['abstract'])
    
    # Test sampling functionality
    print("\nTesting random sampling...")
    random_samples = loader.sample_articles('train', n_samples=5, seed=42)
    print(f"Successfully sampled {len(random_samples)} articles")
    
    # Test streaming functionality
    print("\nTesting streaming...")
    batch_count = 0
    total_samples = 0
    for batch in loader.stream_split('train', batch_size=10):
        batch_count += 1
        total_samples += len(batch)
        if batch_count >= 3:  # Only test first 3 batches
            break
    print(f"Successfully streamed {batch_count} batches with {total_samples} total samples")
    
    print("\nDataset verification complete!")

if __name__ == "__main__":
    main()