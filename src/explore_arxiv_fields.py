#!/usr/bin/env python3
"""Explore all fields in the ArXiv dataset."""

import sys
sys.path.append('.')
from src.data_loading.arxiv_loader import ArXivDataLoader
import json
from datasets import load_dataset

def explore_dataset_fields():
    """Explore what fields are available in the original ArXiv dataset."""
    
    print("ArXiv Dataset Field Exploration")
    print("=" * 80)
    
    # First, let's check what's in our saved JSON files
    print("\n1. CHECKING SAVED JSON STRUCTURE:")
    print("-" * 40)
    
    loader = ArXivDataLoader(data_root="datasets/arXiv_full")
    
    # Load a few samples
    samples = loader.load_train(max_samples=5)
    
    if samples:
        print(f"\nFields in our saved data:")
        for key in samples[0].keys():
            print(f"  - {key}")
        
        print(f"\nSample data structure:")
        sample = samples[0]
        for key, value in sample.items():
            if isinstance(value, str):
                print(f"  {key}: {type(value).__name__} (length: {len(value)} chars)")
            else:
                print(f"  {key}: {type(value).__name__} = {value}")
    
    # Now let's check the original dataset to see if we missed any fields
    print("\n\n2. CHECKING ORIGINAL HUGGING FACE DATASET:")
    print("-" * 40)
    print("Loading original dataset to check all available fields...")
    
    try:
        # Load just one sample to check structure
        dataset = load_dataset("ccdv/arxiv-summarization", split="train", streaming=True)
        
        # Get first sample
        for sample in dataset:
            print(f"\nAll fields in original dataset:")
            for key in sample.keys():
                print(f"  - {key}")
            
            print(f"\n\nDetailed field information:")
            for key, value in sample.items():
                if isinstance(value, str):
                    preview = value[:200] + "..." if len(value) > 200 else value
                    print(f"\n{key.upper()}:")
                    print(f"  Type: {type(value).__name__}")
                    print(f"  Length: {len(value)} characters")
                    print(f"  Preview: {preview}")
                else:
                    print(f"\n{key.upper()}:")
                    print(f"  Type: {type(value).__name__}")
                    print(f"  Value: {value}")
            
            break  # Just check first sample
            
    except Exception as e:
        print(f"Error loading original dataset: {e}")
    
    # Questions to ask the user
    print("\n\n3. QUESTIONS FOR YOU:")
    print("=" * 80)
    print("\nBased on the data exploration, here are some questions:")
    print("\n1. Do you want to preserve the article IDs in the filtered dataset?")
    print("   - These might be useful for tracking which articles you've used")
    print("\n2. Do you need any metadata like:")
    print("   - Original position in the dataset?")
    print("   - Token counts for quick reference?")
    print("   - Character lengths?")
    print("\n3. Would you like the filtered dataset to include:")
    print("   - Just articles from train set?")
    print("   - Combined articles from train + validation + test?")
    print("   - Keep them separated by split?")
    print("\n4. For the filtered dataset format, would you prefer:")
    print("   - JSON files (like current format)?")
    print("   - CSV for easier viewing?")
    print("   - Parquet for faster loading?")
    print("\n5. Do you want to add any computed fields like:")
    print("   - Compression ratio (abstract_tokens/article_tokens)?")
    print("   - Academic field/domain (if detectable)?")
    print("   - Readability scores?")

if __name__ == "__main__":
    explore_dataset_fields()