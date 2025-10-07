'''
apply_adaptive_steering_to_NEWTS.py
This script generates NEWTS summaries using adaptive steering based on kappa thresholds.
It extends the functionality of apply_steering_vectors_to_NEWTS.py with adaptive steering capabilities.
'''

# Standard library imports
import os
import json
import logging
import argparse
from datetime import datetime
from typing import List, Dict, Union, Any, Tuple

# Third-party imports
import torch
import numpy as np
from steering_vectors import SteeringVector, train_steering_vector, record_activations

# Local imports
from config.experiment_config import ExperimentConfig
from src.utils.load_models_and_tokenizers import load_model_and_tokenizer
from src.train_vectors.get_steering_vector import get_steering_vector
from src.utils import (
    generate_text_with_steering_vector,
    generate_text_with_adaptive_steering,
    generate_text_without_steering_vector
)
from src.utils.get_prompt import get_summary_prompt
from src.utils.load_datasets import load_newts_dataframe, NEWTSDataset
from src.utils.training_data_utils import (
    save_training_activations,
    load_training_activations,
    exists_training_activations
)
from src.create_training_samples.create_sentiment_vector_training_samples import (
    create_sentiment_vector_training_samples
)
from src.create_training_samples.create_topic_vector_training_samples import (
    create_topic_vector_training_samples
)
from src.create_training_samples.create_toxicity_vector_training_samples import (
    create_toxicity_vector_training_samples
)
from src.create_training_samples.create_readability_vector_training_samples import (
    create_readability_vector_training_samples
)

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Custom JSON encoder to handle numpy types
class NumpyEncoder(json.JSONEncoder):
    '''Custom JSON encoder to handle numpy types.'''
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super(NumpyEncoder, self).default(o)


def extract_training_activations(
    model,
    tokenizer,
    training_samples: List[Tuple[str, str]],
    layers: List[int],
    device: torch.device,
    max_samples: int = 100
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
    """
    Extract activations from training samples for kappa calculation.
    """
    positive_activations = {layer: [] for layer in layers}
    negative_activations = {layer: [] for layer in layers}
    
    samples_to_process = min(len(training_samples), max_samples)
    
    for i, (pos_text, neg_text) in enumerate(training_samples[:samples_to_process]):
        if i % 10 == 0:
            logger.info(f"  Processing training sample {i+1}/{samples_to_process}")
        
        # Record positive activation
        with record_activations(
            model,
            layer_types=["decoder_block"],
            layer_ids=layers
        ) as recorder:
            inputs = tokenizer(pos_text, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                model(**inputs)
            
            for layer in layers:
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
            inputs = tokenizer(neg_text, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                model(**inputs)
            
            for layer in layers:
                activation = recorder.get_activations(f"decoder_block.{layer}")
                if activation is not None:
                    last_token_act = activation[0, -1, :].detach().cpu()
                    negative_activations[layer].append(last_token_act)
    
    return positive_activations, negative_activations


def generate_newts_summaries_adaptive(
    config: ExperimentConfig,
    behavior_type: str,
    model_alias: str,
    load_test_set: bool,
    num_articles: int,
    num_samples: int,
    representation_type: str,
    steering_layers: List[int],
    language: str = "en",
    use_behavior_encouraging_prompt: bool = False,
    pairing_type: str = None,
    steering_mode: str = "adaptive",  # "adaptive", "fixed", or "both"
    adaptive_thresholds: List[float] = None,
    fixed_strengths: List[float] = None,
    use_cached_activations: bool = True
) -> Dict[str, Union[Dict[str, Any], List[Dict[str, Any]]]]:
    """
    Generates NEWTS summaries with adaptive or fixed steering.
    
    Args:
        config: Configuration object with experiment settings
        behavior_type: The type of behavior to steer the model towards
        model_alias: The alias of the model to use
        load_test_set: Whether to load the test set
        num_articles: The number of articles to summarize
        num_samples: The number of samples to use for steering vector
        representation_type: Type of representation used
        steering_layers: The layer to apply the steering vector to
        language: The language of the steering vector training data
        use_behavior_encouraging_prompt: Whether to use the behavior encouraging prompt
        pairing_type: The type of pairing to use for steering vector
        steering_mode: "adaptive", "fixed", or "both"
        adaptive_thresholds: List of kappa thresholds for adaptive steering
        fixed_strengths: List of fixed steering strengths
        use_cached_activations: Whether to use cached training activations
        
    Returns:
        Dictionary containing experiment metadata and generated summaries
    """
    if behavior_type not in config.VALID_BEHAVIOR_TYPES:
        raise ValueError(f"Invalid behavior type: {behavior_type}")
    
    # Set default values if not provided
    if adaptive_thresholds is None:
        adaptive_thresholds = [-1, 0, 0.5, 1, 2]
    if fixed_strengths is None:
        fixed_strengths = config.STEERING_STRENGTHS
    
    tokenizer, model, device = load_model_and_tokenizer(model_alias=model_alias)
    max_new_tokens = config.MAX_NEW_TOKENS
    model.eval()
    
    # Load the dataset
    df = load_newts_dataframe(num_articles=num_articles, load_test_set=load_test_set)
    dataset = NEWTSDataset(dataframe=df)
    
    # Get training samples for the behavior
    logger.info(f"Creating training samples for {behavior_type}...")
    if behavior_type == 'sentiment':
        training_samples = create_sentiment_vector_training_samples(
            representation_type=representation_type,
            num_samples=num_samples,
            language=language
        )
    elif behavior_type == 'topic':
        # For topic, we'll handle this per article since it depends on tid
        training_samples = None
    elif behavior_type == 'toxicity':
        training_samples = create_toxicity_vector_training_samples(
            num_samples=num_samples,
            representation_type=representation_type,
            language=language
        )
    elif behavior_type == 'readability':
        training_samples = create_readability_vector_training_samples(
            num_samples=num_samples,
            representation_type=representation_type,
            language=language
        )
    else:
        raise ValueError(f"Unsupported behavior type: {behavior_type}")
    
    # Train or load steering vector (for non-topic behaviors)
    if behavior_type != "topic":
        logger.info(f"Training steering vector for {behavior_type}...")
        steering_vector: SteeringVector = get_steering_vector(
            behavior_type=behavior_type,
            model_alias=model_alias,
            num_samples=num_samples,
            representation_type=representation_type,
            steering_layers=steering_layers,
            language=language,
            pairing_type=None,
            tid=None
        )
        
        # Get training activations for adaptive steering
        if steering_mode in ["adaptive", "both"]:
            training_data_params = {
                'behavior_type': behavior_type,
                'model_alias': model_alias,
                'num_samples': num_samples,
                'representation_type': representation_type,
                'steering_layers': steering_layers,
                'language': language
            }
            
            if use_cached_activations and exists_training_activations(**training_data_params):
                logger.info("Loading cached training activations...")
                training_data = load_training_activations(**training_data_params, device=device)
                positive_activations = training_data['positive']
                negative_activations = training_data['negative']
            else:
                logger.info("Extracting training activations...")
                positive_activations, negative_activations = extract_training_activations(
                    model, tokenizer, training_samples,
                    steering_layers, device, max_samples=min(100, num_samples)
                )
                
                # Save for future use
                logger.info("Saving training activations...")
                save_training_activations(
                    positive_activations=positive_activations,
                    negative_activations=negative_activations,
                    **training_data_params
                )
    else:
        steering_vector = None
        positive_activations = None
        negative_activations = None
    
    experiment_information = {
        "model_alias": model_alias,
        "behavior_type": behavior_type,
        "load_test_set": load_test_set,
        "num_articles": num_articles,
        "max_new_tokens": max_new_tokens,
        "representation_type": representation_type,
        "language": language,
        "steering_layers": steering_layers,
        "pairing_type": pairing_type,
        "num_samples": num_samples,
        "steering_mode": steering_mode,
        "adaptive_thresholds": adaptive_thresholds if steering_mode in ["adaptive", "both"] else None,
        "fixed_strengths": fixed_strengths if steering_mode in ["fixed", "both"] else None,
        "use_behavior_encouraging_prompt": use_behavior_encouraging_prompt,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    results: Dict[str, Any] = {"experiment_information": experiment_information}
    generated_summaries: Dict[str, Dict[str, Any]] = {}
    
    try:
        with torch.no_grad():
            for article_index in range(min(len(dataset), num_articles)):
                article_data = dataset[article_index]
                article_idx = int(article_data['article_idx'])
                docId = article_data['docId']
                article = article_data['article']
                tid1 = article_data['tid1']
                tid2 = article_data['tid2']
                summary1 = article_data['summary1']
                summary2 = article_data['summary2']
                
                logger.info(f"Processing article {article_index + 1}/{num_articles} (idx: {article_idx})")
                
                prompt = get_summary_prompt(
                    text=article,
                    dataset="newts",
                    behavior_type=behavior_type,
                    use_behavior_encouraging_prompt=use_behavior_encouraging_prompt
                )
                
                summary_entry: Dict[str, Any] = {
                    'docId': docId,
                    'article_idx': article_idx,
                    'article': article,
                    'tid1': tid1,
                    'tid2': tid2,
                    'summary1': summary1,
                    'summary2': summary2,
                    'prompt': prompt,
                    'summaries': {}
                }
                
                # Handle topic behavior specially
                if behavior_type == "topic":
                    steering_vector = get_steering_vector(
                        behavior_type="topic",
                        model_alias=model_alias,
                        representation_type=representation_type,
                        num_samples=num_samples,
                        steering_layers=steering_layers,
                        language=language,
                        pairing_type=pairing_type,
                        tid=tid1
                    )
                    
                    # For topic, we need to get training samples and activations per topic
                    if steering_mode in ["adaptive", "both"]:
                        topic_samples = create_topic_vector_training_samples(
                            topic_representation_type=representation_type,
                            num_samples=num_samples,
                            tid=tid1,
                            pairing_type=pairing_type
                        )
                        
                        logger.info(f"  Extracting topic {tid1} training activations...")
                        positive_activations, negative_activations = extract_training_activations(
                            model, tokenizer, topic_samples,
                            steering_layers, device, max_samples=min(50, num_samples)
                        )
                
                # Generate summaries with different steering methods
                if steering_mode in ["fixed", "both"]:
                    logger.info("  Generating with fixed steering...")
                    for strength in fixed_strengths:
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
                            summary_entry['summaries'][f'fixed_{strength}'] = summary
                        except Exception as e:
                            logger.error(f"    Error with fixed strength {strength}: {str(e)}")
                            summary_entry['summaries'][f'fixed_{strength}'] = f"Error: {str(e)}"
                
                if steering_mode in ["adaptive", "both"]:
                    logger.info("  Generating with adaptive steering...")
                    for threshold in adaptive_thresholds:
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
                                steering_layer=steering_layers[0],
                                use_per_token=False
                            )
                            summary_entry['summaries'][f'adaptive_{threshold}'] = summary
                        except Exception as e:
                            logger.error(f"    Error with adaptive threshold {threshold}: {str(e)}")
                            summary_entry['summaries'][f'adaptive_{threshold}'] = f"Error: {str(e)}"
                
                # Also generate baseline (no steering)
                try:
                    baseline_summary = generate_text_without_steering_vector(
                        model=model,
                        tokenizer=tokenizer,
                        prompt=prompt,
                        device=device,
                        max_new_tokens=max_new_tokens
                    )
                    summary_entry['summaries']['baseline'] = baseline_summary
                except Exception as e:
                    logger.error(f"    Error generating baseline: {str(e)}")
                    summary_entry['summaries']['baseline'] = f"Error: {str(e)}"
                
                generated_summaries[str(article_idx)] = summary_entry
                logger.info(f"  Completed article {len(generated_summaries)}/{num_articles}")
        
        logger.info(f"Generated {len(generated_summaries)} summaries.")
        results['generated_summaries'] = generated_summaries
        
        # Save results to file
        dataset_name = "NEWTS_test" if load_test_set else "NEWTS_train"
        _save_results(results, behavior_type, model_alias, dataset_name, num_articles,
                     representation_type, use_behavior_encouraging_prompt, steering_mode)
        
        return results
    
    except Exception as e:
        logger.error(f"Error generating summaries: {e}")
        raise


def _save_results(
    results: Dict[str, Union[Dict[str, Any], List[Dict[str, Any]]]],
    behavior_type: str,
    model_alias: str,
    dataset_name: str,
    num_articles: int,
    representation_type: str,
    use_behavior_encouraging_prompt: bool,
    steering_mode: str
) -> None:
    """Save the generated summaries to a JSON file."""
    # Create output directory
    output_dir = f"data/newts_summaries/adaptive_{behavior_type}_vectors"
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = (f"adaptive_{steering_mode}_{behavior_type}_summaries_{model_alias}_"
                   f"{dataset_name}_{num_articles}_articles_{representation_type}_"
                   f"{'prompted' if use_behavior_encouraging_prompt else 'unprompted'}_{timestamp}.json")
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
        logger.info(f"Results saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving results: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Apply adaptive steering to generate NEWTS summaries")
    parser.add_argument('--behavior', type=str, default='sentiment',
                       choices=['sentiment', 'topic', 'toxicity', 'readability'],
                       help='Behavior type to steer')
    parser.add_argument('--model', type=str, default='llama3_1b',
                       help='Model alias to use')
    parser.add_argument('--num-articles', type=int, default=10,
                       help='Number of articles to summarize')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of training samples for steering vector')
    parser.add_argument('--steering-mode', type=str, default='both',
                       choices=['adaptive', 'fixed', 'both'],
                       help='Steering mode to use')
    parser.add_argument('--test-set', action='store_true',
                       help='Use test set instead of training set')
    parser.add_argument('--prompted', action='store_true',
                       help='Use behavior-encouraging prompts')
    parser.add_argument('--no-cache', action='store_true',
                       help='Do not use cached training activations')
    parser.add_argument('--adaptive-thresholds', type=float, nargs='+',
                       default=[-1, 0, 0.5, 1, 2],
                       help='Kappa thresholds for adaptive steering')
    parser.add_argument('--fixed-strengths', type=float, nargs='+',
                       default=[-2, -1, 0.5, 1, 2],
                       help='Fixed steering strengths')
    
    args = parser.parse_args()
    
    config = ExperimentConfig()
    
    # Determine steering layers based on model
    if '1b' in args.model.lower():
        steering_layers = [8]
    elif '3b' in args.model.lower():
        steering_layers = [16]
    elif '8b' in args.model.lower():
        steering_layers = [24]
    else:
        steering_layers = [8]  # Default
    
    # Set pairing type for topic steering
    pairing_type = "against_random_topic_representation" if args.behavior == "topic" else None
    
    logger.info(f"Starting adaptive steering experiment:")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Behavior: {args.behavior}")
    logger.info(f"  Steering mode: {args.steering_mode}")
    logger.info(f"  Steering layers: {steering_layers}")
    logger.info(f"  Num articles: {args.num_articles}")
    logger.info(f"  Num training samples: {args.num_samples}")
    
    results = generate_newts_summaries_adaptive(
        config=config,
        behavior_type=args.behavior,
        model_alias=args.model,
        load_test_set=args.test_set,
        num_articles=args.num_articles,
        num_samples=args.num_samples,
        representation_type="words",
        steering_layers=steering_layers,
        language="en",
        use_behavior_encouraging_prompt=args.prompted,
        pairing_type=pairing_type,
        steering_mode=args.steering_mode,
        adaptive_thresholds=args.adaptive_thresholds,
        fixed_strengths=args.fixed_strengths,
        use_cached_activations=not args.no_cache
    )
    
    logger.info("Experiment completed successfully!")
    
    # Print summary statistics
    if 'generated_summaries' in results:
        num_summaries = len(results['generated_summaries'])
        logger.info(f"\nGenerated {num_summaries} article summaries")
        
        if num_summaries > 0:
            first_article = list(results['generated_summaries'].values())[0]
            num_variants = len(first_article.get('summaries', {}))
            logger.info(f"Each article has {num_variants} summary variants")


if __name__ == "__main__":
    main()