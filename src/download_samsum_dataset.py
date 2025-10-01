#!/usr/bin/env python3
"""Download the SAMSum dataset from Hugging Face."""

from datasets import load_dataset
import json
import os
from pathlib import Path


def download_samsum_dataset():
    """Download SAMSum dataset and save to local directory."""
    # Create output directory
    output_dir = Path("datasets/samsum")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading SAMSum dataset from Hugging Face...")
    
    # Load the dataset
    dataset = load_dataset("knkarthick/samsum")
    
    # Save each split
    for split_name in ["train", "validation", "test"]:
        if split_name in dataset:
            print(f"Processing {split_name} split...")
            
            # Convert to list of dictionaries
            data = []
            for item in dataset[split_name]:
                data.append({
                    "id": item.get("id", ""),
                    "dialogue": item.get("dialogue", ""),
                    "summary": item.get("summary", "")
                })
            
            # Save as JSON
            output_file = output_dir / f"{split_name}.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"Saved {len(data)} examples to {output_file}")
    
    # Save dataset info
    info = {
        "dataset_name": "SAMSum",
        "source": "https://huggingface.co/datasets/knkarthick/samsum",
        "description": "SAMSum Corpus contains about 16k messenger-like conversations with summaries",
        "splits": {
            split: len(dataset[split]) 
            for split in ["train", "validation", "test"] 
            if split in dataset
        }
    }
    
    with open(output_dir / "dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)
    
    print("\nDataset download complete!")
    print(f"Files saved to: {output_dir}")


if __name__ == "__main__":
    download_samsum_dataset()