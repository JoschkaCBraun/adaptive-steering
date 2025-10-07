"""
Training data persistence utilities for adaptive steering.

This module provides functions to save and load training activations used
for kappa calculation in adaptive steering methods.
"""

import os
import json
import pickle
from typing import Dict, List, Optional, Any
from pathlib import Path
import torch
from torch import Tensor
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_training_data_path(
    behavior_type: str,
    model_alias: str,
    num_samples: int,
    representation_type: str,
    steering_layers: List[int],
    language: str = 'en',
    pairing_type: Optional[str] = None,
    tid: Optional[int] = None
) -> str:
    """
    Generate a consistent file path for saving/loading training activations.
    
    Args:
        behavior_type: Type of behavior (sentiment, topic, toxicity, readability)
        model_alias: Model identifier
        num_samples: Number of training samples used
        representation_type: Type of representation used
        steering_layers: List of layers used for steering
        language: Language code
        pairing_type: Type of pairing (for topic vectors)
        tid: Topic ID (for topic vectors)
        
    Returns:
        str: Path to the training data file
    """
    # Create base directory if it doesn't exist
    base_dir = Path("data/training_activations")
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # Build filename components
    filename_parts = [
        behavior_type,
        model_alias,
        f"{num_samples}samples",
        representation_type,
        f"layers{'_'.join(map(str, steering_layers))}",
        language
    ]
    
    if pairing_type:
        filename_parts.append(pairing_type)
    if tid is not None:
        filename_parts.append(f"tid{tid}")
    
    filename = "_".join(filename_parts) + ".pt"
    return str(base_dir / filename)


def save_training_activations(
    positive_activations: Dict[int, List[Tensor]],
    negative_activations: Dict[int, List[Tensor]],
    behavior_type: str,
    model_alias: str,
    num_samples: int,
    representation_type: str,
    steering_layers: List[int],
    language: str = 'en',
    pairing_type: Optional[str] = None,
    tid: Optional[int] = None,
    additional_metadata: Optional[Dict[str, Any]] = None
) -> str:
    """
    Save training activations for later use in adaptive steering.
    
    Args:
        positive_activations: Dictionary mapping layer indices to lists of positive activations
        negative_activations: Dictionary mapping layer indices to lists of negative activations
        behavior_type: Type of behavior (sentiment, topic, toxicity, readability)
        model_alias: Model identifier
        num_samples: Number of training samples used
        representation_type: Type of representation used
        steering_layers: List of layers used for steering
        language: Language code
        pairing_type: Type of pairing (for topic vectors)
        tid: Topic ID (for topic vectors)
        additional_metadata: Any additional metadata to save
        
    Returns:
        str: Path where the data was saved
    """
    filepath = get_training_data_path(
        behavior_type, model_alias, num_samples,
        representation_type, steering_layers, language,
        pairing_type, tid
    )
    
    # Prepare metadata
    metadata = {
        'behavior_type': behavior_type,
        'model_alias': model_alias,
        'num_samples': num_samples,
        'representation_type': representation_type,
        'steering_layers': steering_layers,
        'language': language,
        'pairing_type': pairing_type,
        'tid': tid,
        'num_positive_samples': {layer: len(acts) for layer, acts in positive_activations.items()},
        'num_negative_samples': {layer: len(acts) for layer, acts in negative_activations.items()},
        'activation_shape': {layer: acts[0].shape for layer, acts in positive_activations.items() if acts}
    }
    
    if additional_metadata:
        metadata.update(additional_metadata)
    
    # Save data
    data_to_save = {
        'positive_activations': positive_activations,
        'negative_activations': negative_activations,
        'metadata': metadata
    }
    
    torch.save(data_to_save, filepath)
    logger.info(f"Saved training activations to {filepath}")
    
    # Also save metadata as JSON for easy inspection
    metadata_filepath = filepath.replace('.pt', '_metadata.json')
    # Convert tensor shapes to lists for JSON serialization
    for key in ['activation_shape']:
        if key in metadata:
            metadata[key] = {
                layer: list(shape) for layer, shape in metadata[key].items()
            }
    
    with open(metadata_filepath, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {metadata_filepath}")
    
    return filepath


def load_training_activations(
    behavior_type: str,
    model_alias: str,
    num_samples: int,
    representation_type: str,
    steering_layers: List[int],
    language: str = 'en',
    pairing_type: Optional[str] = None,
    tid: Optional[int] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    Load previously saved training activations.
    
    Args:
        behavior_type: Type of behavior (sentiment, topic, toxicity, readability)
        model_alias: Model identifier
        num_samples: Number of training samples used
        representation_type: Type of representation used
        steering_layers: List of layers used for steering
        language: Language code
        pairing_type: Type of pairing (for topic vectors)
        tid: Topic ID (for topic vectors)
        device: Device to load tensors to (if None, loads to CPU)
        
    Returns:
        Dictionary containing:
            - 'positive': Dictionary of positive activations by layer
            - 'negative': Dictionary of negative activations by layer
            - 'metadata': Metadata about the saved activations
            
    Raises:
        FileNotFoundError: If the training data file doesn't exist
    """
    filepath = get_training_data_path(
        behavior_type, model_alias, num_samples,
        representation_type, steering_layers, language,
        pairing_type, tid
    )
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Training activations not found at {filepath}. "
            "Please ensure the training data has been saved first."
        )
    
    # Load data
    if device is None:
        device = torch.device("cpu")
    
    loaded_data = torch.load(filepath, map_location=device)
    
    logger.info(f"Loaded training activations from {filepath}")
    logger.info(f"Metadata: {loaded_data['metadata']}")
    
    return {
        'positive': loaded_data['positive_activations'],
        'negative': loaded_data['negative_activations'],
        'metadata': loaded_data['metadata']
    }


def exists_training_activations(
    behavior_type: str,
    model_alias: str,
    num_samples: int,
    representation_type: str,
    steering_layers: List[int],
    language: str = 'en',
    pairing_type: Optional[str] = None,
    tid: Optional[int] = None
) -> bool:
    """
    Check if training activations exist for the given configuration.
    
    Args:
        Same as load_training_activations
        
    Returns:
        bool: True if the training data file exists, False otherwise
    """
    filepath = get_training_data_path(
        behavior_type, model_alias, num_samples,
        representation_type, steering_layers, language,
        pairing_type, tid
    )
    
    return os.path.exists(filepath)


def list_available_training_data(base_dir: str = "data/training_activations") -> List[Dict[str, Any]]:
    """
    List all available training data files with their metadata.
    
    Args:
        base_dir: Directory to search for training data files
        
    Returns:
        List of dictionaries containing metadata for each available training data file
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        return []
    
    available_data = []
    
    for metadata_file in base_path.glob("*_metadata.json"):
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
            metadata['filepath'] = str(metadata_file).replace('_metadata.json', '.pt')
            available_data.append(metadata)
    
    return available_data


def cleanup_old_training_data(
    days_to_keep: int = 7,
    base_dir: str = "data/training_activations"
) -> List[str]:
    """
    Remove training data files older than a specified number of days.
    
    Args:
        days_to_keep: Number of days to keep files
        base_dir: Directory containing training data files
        
    Returns:
        List of removed file paths
    """
    import time
    from datetime import datetime, timedelta
    
    base_path = Path(base_dir)
    if not base_path.exists():
        return []
    
    removed_files = []
    cutoff_time = time.time() - (days_to_keep * 24 * 60 * 60)
    
    for filepath in base_path.glob("*.pt"):
        if os.path.getmtime(filepath) < cutoff_time:
            # Remove both the data file and metadata
            os.remove(filepath)
            removed_files.append(str(filepath))
            
            metadata_file = str(filepath).replace('.pt', '_metadata.json')
            if os.path.exists(metadata_file):
                os.remove(metadata_file)
                removed_files.append(metadata_file)
            
            logger.info(f"Removed old training data: {filepath}")
    
    return removed_files