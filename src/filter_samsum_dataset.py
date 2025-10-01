"""
Filter SamSum dataset based on dialogue and summary length criteria.
"""

import pandas as pd
from pathlib import Path
import json
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def filter_samsum_dataset():
    """Filter SamSum dataset for specific dialogue and summary lengths."""
    
    # Load the parquet file
    dataset_path = Path("datasets/samsum/samsum_all.parquet")
    logger.info(f"Loading dataset from {dataset_path}")
    df = pd.read_parquet(dataset_path)
    
    logger.info(f"Original dataset size: {len(df):,} samples")
    
    # Apply filters
    # Conversations: 150-300 tokens (inclusive)
    # Summaries: at least 30 tokens
    filtered_df = df[
        (df['dialogue_tokens'] >= 150) & 
        (df['dialogue_tokens'] <= 300) &
        (df['summary_tokens'] >= 30)
    ].copy()
    
    logger.info(f"Filtered dataset size: {len(filtered_df):,} samples")
    logger.info(f"Retention rate: {len(filtered_df)/len(df)*100:.1f}%")
    
    # Split distribution in filtered dataset
    logger.info("\nSplit distribution in filtered dataset:")
    for split in ['train', 'validation', 'test']:
        count = len(filtered_df[filtered_df['split'] == split])
        logger.info(f"  {split}: {count:,} samples")
    
    # Statistics of filtered dataset
    logger.info("\nFiltered dataset statistics:")
    logger.info(f"Dialogue tokens - Mean: {filtered_df['dialogue_tokens'].mean():.1f} ± {filtered_df['dialogue_tokens'].std():.1f}")
    logger.info(f"Dialogue tokens - Range: {filtered_df['dialogue_tokens'].min()} - {filtered_df['dialogue_tokens'].max()}")
    logger.info(f"Summary tokens - Mean: {filtered_df['summary_tokens'].mean():.1f} ± {filtered_df['summary_tokens'].std():.1f}")
    logger.info(f"Summary tokens - Range: {filtered_df['summary_tokens'].min()} - {filtered_df['summary_tokens'].max()}")
    
    # Save filtered dataset
    output_path = Path("datasets/samsum/samsum_filtered_150_300_min30.parquet")
    logger.info(f"\nSaving filtered dataset to {output_path}")
    filtered_df.to_parquet(output_path, compression='snappy', index=False)
    
    # Create metadata for filtered dataset
    metadata = {
        'dataset_name': 'SamSum Filtered',
        'total_samples': int(len(filtered_df)),
        'splits': {
            'train': int(len(filtered_df[filtered_df['split'] == 'train'])),
            'validation': int(len(filtered_df[filtered_df['split'] == 'validation'])),
            'test': int(len(filtered_df[filtered_df['split'] == 'test']))
        },
        'filters': {
            'dialogue_tokens': '150-300',
            'summary_tokens': '≥30'
        },
        'fields': ['id', 'split', 'dialogue', 'summary', 'dialogue_tokens', 'summary_tokens'],
        'tokenizer': 'meta-llama/Llama-3.2-1B',
        'file_format': 'parquet',
        'compression': 'snappy',
        'statistics': {
            'dialogue_tokens': {
                'mean': float(filtered_df['dialogue_tokens'].mean()),
                'std': float(filtered_df['dialogue_tokens'].std()),
                'min': int(filtered_df['dialogue_tokens'].min()),
                'max': int(filtered_df['dialogue_tokens'].max()),
                'percentiles': {
                    '25': float(filtered_df['dialogue_tokens'].quantile(0.25)),
                    '50': float(filtered_df['dialogue_tokens'].quantile(0.50)),
                    '75': float(filtered_df['dialogue_tokens'].quantile(0.75)),
                    '90': float(filtered_df['dialogue_tokens'].quantile(0.90)),
                    '95': float(filtered_df['dialogue_tokens'].quantile(0.95))
                }
            },
            'summary_tokens': {
                'mean': float(filtered_df['summary_tokens'].mean()),
                'std': float(filtered_df['summary_tokens'].std()),
                'min': int(filtered_df['summary_tokens'].min()),
                'max': int(filtered_df['summary_tokens'].max()),
                'percentiles': {
                    '25': float(filtered_df['summary_tokens'].quantile(0.25)),
                    '50': float(filtered_df['summary_tokens'].quantile(0.50)),
                    '75': float(filtered_df['summary_tokens'].quantile(0.75)),
                    '90': float(filtered_df['summary_tokens'].quantile(0.90)),
                    '95': float(filtered_df['summary_tokens'].quantile(0.95))
                }
            }
        }
    }
    
    metadata_path = Path("datasets/samsum/samsum_filtered_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata saved to {metadata_path}")
    
    # Show some examples
    logger.info("\n=== EXAMPLE FILTERED CONVERSATIONS ===")
    for i, (idx, row) in enumerate(filtered_df.head(3).iterrows()):
        logger.info(f"\nExample {i+1}:")
        logger.info(f"ID: {row['id']}")
        logger.info(f"Dialogue tokens: {row['dialogue_tokens']}")
        logger.info(f"Summary tokens: {row['summary_tokens']}")
        logger.info(f"Dialogue preview: {row['dialogue'][:100]}...")
        logger.info(f"Summary: {row['summary']}")
    
    # Compression ratio analysis
    filtered_df['compression_ratio'] = filtered_df['dialogue_tokens'] / filtered_df['summary_tokens']
    logger.info(f"\nAverage compression ratio: {filtered_df['compression_ratio'].mean():.1f}x")
    
    return filtered_df

if __name__ == "__main__":
    filter_samsum_dataset()