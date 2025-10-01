"""Data loader for ArXiv Summarization dataset."""

import json
from pathlib import Path
from typing import List, Dict, Optional, Iterator
import random

class ArXivDataLoader:
    """Loader for ArXiv Summarization dataset."""
    
    def __init__(self, data_root: str = "datasets/arXiv", use_filtered: bool = True):
        """Initialize the ArXiv data loader.
        
        Args:
            data_root: Path to the ArXiv dataset directory
            use_filtered: Whether to use the filtered subset (4k-5k tokens, 200-300 abstract tokens)
        """
        self.data_root = Path(data_root)
        self.use_filtered = use_filtered
        
        # Check for filtered dataset first if requested
        if use_filtered and (self.data_root / "arxiv_4k5k_abstract200_300.parquet").exists():
            self.parquet_file = "arxiv_4k5k_abstract200_300.parquet"
            self.is_parquet = True
        # Check if using new parquet format
        elif (self.data_root / "arxiv_4k8k_abstract150_300.parquet").exists():
            self.parquet_file = "arxiv_4k8k_abstract150_300.parquet"
            self.is_parquet = True
        else:
            self.is_parquet = False
            self._validate_dataset()
        
    def _validate_dataset(self):
        """Validate that the dataset directory exists and has expected structure."""
        if not self.data_root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.data_root}")
            
        # Check for splits
        expected_splits = ['train', 'validation', 'test']
        for split in expected_splits:
            split_dir = self.data_root / split
            if not split_dir.exists():
                raise FileNotFoundError(f"Missing split directory: {split_dir}")
    
    def load_split(self, split: str, max_samples: Optional[int] = None) -> List[Dict]:
        """Load a specific split of the dataset.
        
        Args:
            split: Split name ('train', 'validation', or 'test')
            max_samples: Maximum number of samples to load (None for all)
            
        Returns:
            List of samples, each containing 'article', 'abstract', and 'id'
        """
        if self.is_parquet:
            # Load from parquet file
            import pandas as pd
            df = pd.read_parquet(self.data_root / self.parquet_file)
            
            # Convert to list of dicts
            samples = df.to_dict('records')
            
            # Note: In parquet format, all splits are combined
            if max_samples:
                samples = samples[:max_samples]
            
            return samples
        
        split_dir = self.data_root / split
        
        # Check if we have subset file or batch files
        subset_file = split_dir / 'subset.json'
        if subset_file.exists():
            # Load from subset file
            with open(subset_file, 'r') as f:
                samples = json.load(f)
        else:
            # Load from batch files
            samples = []
            batch_files = sorted(split_dir.glob('batch_*.json'))
            
            for batch_file in batch_files:
                with open(batch_file, 'r') as f:
                    batch_data = json.load(f)
                    samples.extend(batch_data)
                    
                if max_samples and len(samples) >= max_samples:
                    break
        
        # Limit samples if requested
        if max_samples:
            samples = samples[:max_samples]
            
        return samples
    
    def load_train(self, max_samples: Optional[int] = None) -> List[Dict]:
        """Load training data."""
        return self.load_split('train', max_samples)
    
    def load_validation(self, max_samples: Optional[int] = None) -> List[Dict]:
        """Load validation data."""
        return self.load_split('validation', max_samples)
    
    def load_test(self, max_samples: Optional[int] = None) -> List[Dict]:
        """Load test data."""
        return self.load_split('test', max_samples)
    
    def get_dataset_info(self) -> Dict:
        """Get dataset information."""
        # Check for filtered dataset metadata first
        if self.use_filtered and self.is_parquet:
            metadata_file = self.data_root / 'arxiv_4k5k_abstract200_300_metadata.json'
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    return json.load(f)
        
        # Check for regular dataset info
        info_file = self.data_root / 'dataset_info.json'
        if info_file.exists():
            with open(info_file, 'r') as f:
                return json.load(f)
        
        # For parquet files, check generic metadata
        if self.is_parquet:
            metadata_file = self.data_root / 'metadata.json'
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    return json.load(f)
        
        return {}
    
    def get_split_metadata(self, split: str) -> Dict:
        """Get metadata for a specific split."""
        metadata_file = self.data_root / split / 'metadata.json'
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def sample_articles(self, split: str, n_samples: int, seed: Optional[int] = None) -> List[Dict]:
        """Randomly sample articles from a split.
        
        Args:
            split: Split name
            n_samples: Number of samples to return
            seed: Random seed for reproducibility
            
        Returns:
            List of randomly sampled articles
        """
        if seed is not None:
            random.seed(seed)
            
        samples = self.load_split(split)
        
        if n_samples > len(samples):
            print(f"Warning: Requested {n_samples} samples but only {len(samples)} available. Returning all.")
            return samples
            
        return random.sample(samples, n_samples)
    
    def stream_split(self, split: str, batch_size: int = 32) -> Iterator[List[Dict]]:
        """Stream data in batches to save memory.
        
        Args:
            split: Split name
            batch_size: Number of samples per batch
            
        Yields:
            Batches of samples
        """
        samples = self.load_split(split)
        
        for i in range(0, len(samples), batch_size):
            yield samples[i:i + batch_size]
    
    def get_stats(self) -> Dict:
        """Get basic statistics about the dataset."""
        stats = {
            'dataset_info': self.get_dataset_info(),
            'splits': {}
        }
        
        for split in ['train', 'validation', 'test']:
            metadata = self.get_split_metadata(split)
            
            # Load a few samples to compute average lengths
            samples = self.load_split(split, max_samples=100)
            
            if samples:
                avg_article_len = sum(len(s['article']) for s in samples) / len(samples)
                avg_abstract_len = sum(len(s['abstract']) for s in samples) / len(samples)
                
                stats['splits'][split] = {
                    'total_samples': metadata.get('total_samples', len(samples)),
                    'avg_article_length': avg_article_len,
                    'avg_abstract_length': avg_abstract_len,
                    'is_subset': metadata.get('is_subset', False)
                }
            
        return stats