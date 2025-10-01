"""Data loader for SamSum conversation summarization dataset."""

import json
from pathlib import Path
from typing import List, Dict, Optional, Iterator
import random
import pandas as pd

class SamSumDataLoader:
    """Loader for SamSum conversation summarization dataset."""
    
    def __init__(self, data_root: str = "datasets/samsum", use_filtered: bool = False):
        """Initialize the SamSum data loader.
        
        Args:
            data_root: Path to the SamSum dataset directory
            use_filtered: Whether to use the filtered dataset (150-300 dialogue tokens, ≥30 summary tokens)
        """
        self.data_root = Path(data_root)
        self.use_filtered = use_filtered
        
        # Check which parquet file to use
        if use_filtered and (self.data_root / "samsum_filtered_150_300_min30.parquet").exists():
            self.parquet_file = "samsum_filtered_150_300_min30.parquet"
            self.is_parquet = True
            self._df = None  # Lazy load
        elif (self.data_root / "samsum_all.parquet").exists():
            self.parquet_file = "samsum_all.parquet"
            self.is_parquet = True
            self._df = None  # Lazy load
        else:
            self.is_parquet = False
            self._validate_dataset()
    
    def _validate_dataset(self):
        """Validate that the dataset directory exists and has expected structure."""
        if not self.data_root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.data_root}")
            
        # Check for JSON files
        expected_files = ['train.json', 'validation.json', 'test.json']
        for file in expected_files:
            if not (self.data_root / file).exists():
                raise FileNotFoundError(f"Missing file: {self.data_root / file}")
    
    def _load_parquet(self):
        """Lazy load the parquet file."""
        if self._df is None:
            self._df = pd.read_parquet(self.data_root / self.parquet_file)
    
    def load_split(self, split: str, max_samples: Optional[int] = None) -> List[Dict]:
        """Load a specific split of the dataset.
        
        Args:
            split: Split name ('train', 'validation', or 'test')
            max_samples: Maximum number of samples to load (None for all)
            
        Returns:
            List of samples, each containing 'id', 'dialogue', 'summary'
        """
        if self.is_parquet:
            self._load_parquet()
            
            # Filter by split
            if split in self._df['split'].values:
                split_df = self._df[self._df['split'] == split]
            else:
                # If split column doesn't exist or split not found, return all
                split_df = self._df
            
            # Convert to list of dicts
            samples = split_df.to_dict('records')
            
            # Limit samples if requested
            if max_samples:
                samples = samples[:max_samples]
                
            return samples
        
        else:
            # Load from JSON files
            file_path = self.data_root / f"{split}.json"
            
            with open(file_path, 'r') as f:
                try:
                    # Try loading as JSON array
                    data = json.load(f)
                except:
                    # If that fails, try line by line
                    f.seek(0)
                    data = []
                    for line in f:
                        line = line.strip()
                        if line:
                            data.append(json.loads(line))
            
            # Limit samples if requested
            if max_samples:
                data = data[:max_samples]
                
            return data
    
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
        # Try metadata.json first (from parquet conversion)
        metadata_file = self.data_root / 'metadata.json'
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                return json.load(f)
        
        # Fall back to dataset_info.json
        info_file = self.data_root / 'dataset_info.json'
        if info_file.exists():
            with open(info_file, 'r') as f:
                return json.load(f)
        
        return {}
    
    def sample_conversations(self, split: str, n_samples: int, seed: Optional[int] = None) -> List[Dict]:
        """Randomly sample conversations from a split.
        
        Args:
            split: Split name
            n_samples: Number of samples to return
            seed: Random seed for reproducibility
            
        Returns:
            List of randomly sampled conversations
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
        info = self.get_dataset_info()
        
        # If we have metadata from parquet conversion, use that
        if 'statistics' in info:
            return info
        
        # Otherwise calculate basic stats
        stats = {
            'dataset_name': 'SamSum',
            'splits': {}
        }
        
        for split in ['train', 'validation', 'test']:
            samples = self.load_split(split, max_samples=100)
            
            if samples:
                avg_dialogue_len = sum(len(s.get('dialogue', '')) for s in samples) / len(samples)
                avg_summary_len = sum(len(s.get('summary', '')) for s in samples) / len(samples)
                
                stats['splits'][split] = {
                    'total_samples': len(self.load_split(split)),
                    'avg_dialogue_length': avg_dialogue_len,
                    'avg_summary_length': avg_summary_len
                }
        
        return stats