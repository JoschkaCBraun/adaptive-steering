"""
Convert SamSum dataset from JSON to Parquet format with token counts.
"""

import json
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer
import logging
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_json_data(file_path):
    """Load data from JSON file."""
    with open(file_path, 'r') as f:
        # First try to load as JSON array
        try:
            data = json.load(f)
            if isinstance(data, list):
                return data
        except:
            pass
        
        # If that fails, try line by line
        f.seek(0)
        data = []
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except:
                    continue
        return data

def convert_samsum_to_parquet():
    """Convert SamSum dataset to parquet format."""
    
    # Paths
    dataset_dir = Path("datasets/samsum")
    
    # Load tokenizer for token counting
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    
    # Load all splits
    all_data = []
    
    for split in ['train', 'validation', 'test']:
        logger.info(f"Loading {split} split...")
        file_path = dataset_dir / f"{split}.json"
        
        data = load_json_data(file_path)
        logger.info(f"Loaded {len(data)} samples from {split}")
        
        # Add split information and process each sample
        for sample in tqdm(data, desc=f"Processing {split}"):
            # Count tokens - ensure text is string
            dialogue_text = str(sample.get('dialogue', ''))
            summary_text = str(sample.get('summary', ''))
            
            try:
                dialogue_tokens = len(tokenizer.encode(dialogue_text, add_special_tokens=False))
                summary_tokens = len(tokenizer.encode(summary_text, add_special_tokens=False))
            except Exception as e:
                logger.warning(f"Error tokenizing sample {sample.get('id', 'unknown')}: {e}")
                dialogue_tokens = 0
                summary_tokens = 0
            
            processed_sample = {
                'id': sample.get('id', ''),
                'split': split,
                'dialogue': dialogue_text,
                'summary': summary_text,
                'dialogue_tokens': dialogue_tokens,
                'summary_tokens': summary_tokens
            }
            all_data.append(processed_sample)
    
    # Create DataFrame
    logger.info(f"Creating DataFrame with {len(all_data)} total samples...")
    df = pd.DataFrame(all_data)
    
    # Calculate statistics
    logger.info("Calculating statistics...")
    stats = {
        'total_samples': int(len(df)),
        'splits': {
            'train': int(len(df[df['split'] == 'train'])),
            'validation': int(len(df[df['split'] == 'validation'])),
            'test': int(len(df[df['split'] == 'test']))
        },
        'dialogue_tokens': {
            'mean': float(df['dialogue_tokens'].mean()),
            'std': float(df['dialogue_tokens'].std()),
            'min': int(df['dialogue_tokens'].min()),
            'max': int(df['dialogue_tokens'].max()),
            'percentiles': {
                '25': float(df['dialogue_tokens'].quantile(0.25)),
                '50': float(df['dialogue_tokens'].quantile(0.50)),
                '75': float(df['dialogue_tokens'].quantile(0.75)),
                '90': float(df['dialogue_tokens'].quantile(0.90)),
                '95': float(df['dialogue_tokens'].quantile(0.95)),
                '99': float(df['dialogue_tokens'].quantile(0.99))
            }
        },
        'summary_tokens': {
            'mean': float(df['summary_tokens'].mean()),
            'std': float(df['summary_tokens'].std()),
            'min': int(df['summary_tokens'].min()),
            'max': int(df['summary_tokens'].max()),
            'percentiles': {
                '25': float(df['summary_tokens'].quantile(0.25)),
                '50': float(df['summary_tokens'].quantile(0.50)),
                '75': float(df['summary_tokens'].quantile(0.75)),
                '90': float(df['summary_tokens'].quantile(0.90)),
                '95': float(df['summary_tokens'].quantile(0.95)),
                '99': float(df['summary_tokens'].quantile(0.99))
            }
        }
    }
    
    # Print statistics
    logger.info("\nDataset Statistics:")
    logger.info(f"Total samples: {stats['total_samples']}")
    logger.info(f"Train: {stats['splits']['train']}")
    logger.info(f"Validation: {stats['splits']['validation']}")
    logger.info(f"Test: {stats['splits']['test']}")
    
    logger.info("\nDialogue token statistics:")
    logger.info(f"Mean: {stats['dialogue_tokens']['mean']:.1f} ± {stats['dialogue_tokens']['std']:.1f}")
    logger.info(f"Range: {stats['dialogue_tokens']['min']} - {stats['dialogue_tokens']['max']}")
    logger.info(f"50th percentile: {stats['dialogue_tokens']['percentiles']['50']:.0f}")
    logger.info(f"90th percentile: {stats['dialogue_tokens']['percentiles']['90']:.0f}")
    
    logger.info("\nSummary token statistics:")
    logger.info(f"Mean: {stats['summary_tokens']['mean']:.1f} ± {stats['summary_tokens']['std']:.1f}")
    logger.info(f"Range: {stats['summary_tokens']['min']} - {stats['summary_tokens']['max']}")
    logger.info(f"50th percentile: {stats['summary_tokens']['percentiles']['50']:.0f}")
    logger.info(f"90th percentile: {stats['summary_tokens']['percentiles']['90']:.0f}")
    
    # Save to parquet
    output_path = dataset_dir / "samsum_all.parquet"
    logger.info(f"\nSaving to {output_path}...")
    df.to_parquet(output_path, compression='snappy', index=False)
    
    # Save metadata
    metadata = {
        'dataset_name': 'SamSum',
        'total_samples': stats['total_samples'],
        'splits': stats['splits'],
        'fields': ['id', 'split', 'dialogue', 'summary', 'dialogue_tokens', 'summary_tokens'],
        'tokenizer': 'meta-llama/Llama-3.2-1B',
        'file_format': 'parquet',
        'compression': 'snappy',
        'statistics': {
            'dialogue_tokens': stats['dialogue_tokens'],
            'summary_tokens': stats['summary_tokens']
        }
    }
    
    metadata_path = dataset_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Metadata saved to {metadata_path}")
    logger.info("\nConversion complete!")
    
    # Print token distribution for reference
    logger.info("\nToken distribution for dialogues:")
    for percentile in [50, 75, 90, 95, 99]:
        count = stats['dialogue_tokens']['percentiles'][str(percentile)]
        logger.info(f"  {percentile}% of dialogues have ≤ {count:.0f} tokens")
    
    logger.info("\nToken distribution for summaries:")
    for percentile in [50, 75, 90, 95, 99]:
        count = stats['summary_tokens']['percentiles'][str(percentile)]
        logger.info(f"  {percentile}% of summaries have ≤ {count:.0f} tokens")

if __name__ == "__main__":
    convert_samsum_to_parquet()