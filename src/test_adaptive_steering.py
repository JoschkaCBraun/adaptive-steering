"""
Test script to compare fixed vs adaptive steering methods.

This script demonstrates the difference between traditional fixed-strength
steering and the new adaptive threshold-based steering approach.
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from typing import Dict, List, Tuple
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import necessary modules
from config.experiment_config import ExperimentConfig
from src.utils.load_models_and_tokenizers import load_model_and_tokenizer
from src.train_vectors.get_steering_vector import get_steering_vector
from src.utils.generation_utils import (
    generate_text_with_steering_vector,
    generate_text_with_adaptive_steering,
    generate_text_without_steering_vector
)
from src.utils.training_data_utils import (
    save_training_activations,
    load_training_activations,
    exists_training_activations
)
from src.utils.get_prompt import get_summary_prompt
from src.utils.load_datasets import load_newts_dataframe
from steering_vectors import train_steering_vector
from src.create_training_samples.create_sentiment_vector_training_samples import (
    create_sentiment_vector_training_samples
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_activations_from_training(
    model,
    tokenizer,
    training_samples: List[Tuple[str, str]],
    layers: List[int],
    device: torch.device
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
    """
    Extract activations from training samples for kappa calculation.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        training_samples: List of (positive, negative) text pairs
        layers: List of layer indices to extract activations from
        device: Device to use for computation
        
    Returns:
        Tuple of (positive_activations, negative_activations) dictionaries
    """
    from steering_vectors.record_activations import record_activations
    
    positive_activations = {layer: [] for layer in layers}
    negative_activations = {layer: [] for layer in layers}
    
    for pos_text, neg_text in training_samples[:100]:  # Limit for efficiency
        # Record positive activation
        with record_activations(
            model,
            layer_types=["decoder_block"],
            layer_ids=layers
        ) as recorder:
            inputs = tokenizer(pos_text, return_tensors="pt", truncation=True).to(device)
            model(**inputs)
            
            for layer in layers:
                # Get activation from the last token position
                activation = recorder.get_activations(f"decoder_block.{layer}")
                if activation is not None:
                    # Take the last token's activation
                    last_token_act = activation[0, -1, :].detach().cpu()
                    positive_activations[layer].append(last_token_act)
        
        # Record negative activation
        with record_activations(
            model,
            layer_types=["decoder_block"],
            layer_ids=layers
        ) as recorder:
            inputs = tokenizer(neg_text, return_tensors="pt", truncation=True).to(device)
            model(**inputs)
            
            for layer in layers:
                activation = recorder.get_activations(f"decoder_block.{layer}")
                if activation is not None:
                    last_token_act = activation[0, -1, :].detach().cpu()
                    negative_activations[layer].append(last_token_act)
    
    return positive_activations, negative_activations


def compare_steering_methods(
    model,
    tokenizer,
    prompt: str,
    steering_vector,
    positive_activations: Dict,
    negative_activations: Dict,
    device: torch.device,
    steering_layer: int,
    fixed_strengths: List[float] = [-2, -1, 0, 1, 2],
    adaptive_thresholds: List[float] = [-1, 0, 0.5, 1, 2],
    max_new_tokens: int = 150
) -> Dict:
    """
    Compare different steering methods on the same prompt.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt: Input prompt
        steering_vector: The steering vector to apply
        positive_activations: Positive training activations for kappa calculation
        negative_activations: Negative training activations for kappa calculation
        device: Device to use
        steering_layer: Layer to apply steering to
        fixed_strengths: List of fixed steering strengths to test
        adaptive_thresholds: List of adaptive thresholds to test
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        Dictionary containing results for each method
    """
    results = {
        'prompt': prompt,
        'baseline': None,
        'fixed_steering': {},
        'adaptive_steering': {}
    }
    
    # Generate baseline (no steering)
    logger.info("Generating baseline (no steering)...")
    results['baseline'] = generate_text_without_steering_vector(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=max_new_tokens
    )
    
    # Test fixed steering with different strengths
    logger.info("Testing fixed steering...")
    for strength in fixed_strengths:
        logger.info(f"  Fixed strength: {strength}")
        try:
            summary = generate_text_with_steering_vector(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                steering_vector=steering_vector,
                steering_strength=strength,
                device=device,
                max_new_tokens=max_new_tokens
            )
            results['fixed_steering'][strength] = summary
        except Exception as e:
            logger.error(f"  Error with fixed strength {strength}: {e}")
            results['fixed_steering'][strength] = f"ERROR: {str(e)}"
    
    # Test adaptive steering with different thresholds
    logger.info("Testing adaptive steering...")
    for threshold in adaptive_thresholds:
        logger.info(f"  Adaptive threshold: {threshold}")
        try:
            summary = generate_text_with_adaptive_steering(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                steering_vector=steering_vector,
                positive_activations=positive_activations,
                negative_activations=negative_activations,
                threshold=threshold,
                device=device,
                max_new_tokens=max_new_tokens,
                steering_layer=steering_layer,
                use_per_token=False
            )
            results['adaptive_steering'][threshold] = summary
        except Exception as e:
            logger.error(f"  Error with adaptive threshold {threshold}: {e}")
            results['adaptive_steering'][threshold] = f"ERROR: {str(e)}"
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Test adaptive steering methods")
    parser.add_argument('--model', type=str, default='llama3_1b',
                       help='Model alias to use')
    parser.add_argument('--behavior', type=str, default='sentiment',
                       choices=['sentiment', 'toxicity', 'readability'],
                       help='Behavior type to steer')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of training samples for steering vector')
    parser.add_argument('--num-test', type=int, default=3,
                       help='Number of test prompts to evaluate')
    parser.add_argument('--output-dir', type=str, default='results/adaptive_steering_comparison',
                       help='Directory to save results')
    parser.add_argument('--use-cached-activations', action='store_true',
                       help='Use cached training activations if available')
    args = parser.parse_args()
    
    # Setup
    config = ExperimentConfig()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine steering layer based on model
    if '1b' in args.model.lower():
        steering_layers = [8]
    elif '3b' in args.model.lower():
        steering_layers = [16]
    elif '8b' in args.model.lower():
        steering_layers = [24]
    else:
        steering_layers = [8]  # Default
    
    logger.info(f"Using model: {args.model}")
    logger.info(f"Steering behavior: {args.behavior}")
    logger.info(f"Steering layers: {steering_layers}")
    
    # Load model and tokenizer
    logger.info("Loading model and tokenizer...")
    tokenizer, model, device = load_model_and_tokenizer(model_alias=args.model)
    model.eval()
    
    # Get training samples
    logger.info("Creating training samples...")
    if args.behavior == 'sentiment':
        training_samples = create_sentiment_vector_training_samples(
            representation_type='words',
            num_samples=args.num_samples,
            language='en'
        )
    else:
        # Add support for other behaviors as needed
        raise NotImplementedError(f"Behavior {args.behavior} not yet supported in test script")
    
    # Train steering vector
    logger.info("Training steering vector...")
    steering_vector = train_steering_vector(
        model=model,
        tokenizer=tokenizer,
        training_samples=training_samples[:args.num_samples],
        layers=steering_layers,
        layer_type='decoder_block'
    )
    
    # Get or extract training activations for kappa calculation
    training_data_params = {
        'behavior_type': args.behavior,
        'model_alias': args.model,
        'num_samples': args.num_samples,
        'representation_type': 'words',
        'steering_layers': steering_layers,
        'language': 'en'
    }
    
    if args.use_cached_activations and exists_training_activations(**training_data_params):
        logger.info("Loading cached training activations...")
        training_data = load_training_activations(**training_data_params, device=device)
        positive_activations = training_data['positive']
        negative_activations = training_data['negative']
    else:
        logger.info("Extracting training activations...")
        positive_activations, negative_activations = extract_activations_from_training(
            model, tokenizer, training_samples[:args.num_samples],
            steering_layers, device
        )
        
        # Save for future use
        logger.info("Saving training activations...")
        save_training_activations(
            positive_activations=positive_activations,
            negative_activations=negative_activations,
            **training_data_params
        )
    
    # Load test prompts
    logger.info("Loading test prompts...")
    df = load_newts_dataframe(num_articles=args.num_test, load_test_set=True)
    test_articles = df['article'].tolist()[:args.num_test]
    
    # Run comparisons
    all_results = []
    for i, article in enumerate(test_articles):
        logger.info(f"\nProcessing article {i+1}/{args.num_test}")
        
        # Create prompt
        prompt = get_summary_prompt(article, dataset='newts')
        
        # Compare methods
        results = compare_steering_methods(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            steering_vector=steering_vector,
            positive_activations=positive_activations,
            negative_activations=negative_activations,
            device=device,
            steering_layer=steering_layers[0],
            fixed_strengths=[-2, -1, 0.5, 1, 2],
            adaptive_thresholds=[-1, 0, 0.5, 1, 2]
        )
        
        results['article_index'] = i
        results['article_preview'] = article[:500] + "..." if len(article) > 500 else article
        all_results.append(results)
        
        # Save intermediate results
        intermediate_file = output_dir / f"results_article_{i}.json"
        with open(intermediate_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved intermediate results to {intermediate_file}")
    
    # Save final results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_file = output_dir / f"comparison_results_{args.model}_{args.behavior}_{timestamp}.json"
    
    final_output = {
        'metadata': {
            'model': args.model,
            'behavior': args.behavior,
            'num_training_samples': args.num_samples,
            'num_test_articles': args.num_test,
            'steering_layers': steering_layers,
            'timestamp': timestamp
        },
        'results': all_results
    }
    
    with open(final_file, 'w') as f:
        json.dump(final_output, f, indent=2)
    
    logger.info(f"\nResults saved to {final_file}")
    
    # Print summary
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    for i, result in enumerate(all_results):
        print(f"\nArticle {i+1}:")
        print(f"  Article preview: {result['article_preview'][:100]}...")
        print(f"\n  Baseline: {result['baseline'][:100]}...")
        
        print("\n  Fixed Steering Results:")
        for strength, text in result['fixed_steering'].items():
            if not text.startswith("ERROR"):
                print(f"    Strength {strength}: {text[:100]}...")
        
        print("\n  Adaptive Steering Results:")
        for threshold, text in result['adaptive_steering'].items():
            if not text.startswith("ERROR"):
                print(f"    Threshold {threshold}: {text[:100]}...")


if __name__ == "__main__":
    main()