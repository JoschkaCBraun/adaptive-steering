"""
generate_vanilla_summaries.py
Minimal script to generate vanilla/baseline summaries without any steering or prompt engineering.
Supports multiple datasets: NEWTS, ArXiv, and SamSum.
"""

# Standard library imports
import os
import json
import numpy as np
import logging
from datetime import datetime
from typing import Dict, Any
import argparse

# Third-party imports
import torch

# Local imports
from config.experiment_config import ExperimentConfig
from src.utils.load_models_and_tokenizers import load_model_and_tokenizer
from src.utils import generate_text_without_steering_vector
from src.utils.get_prompt import get_summary_prompt
from src.utils.load_datasets import load_newts_dataframe, NEWTSDataset
from src.data_loading.arxiv_loader import ArXivDataLoader
from src.data_loading.samsum_loader import SamSumDataLoader

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate_vanilla_summaries(
    model_alias: str,
    dataset: str = "newts",
    load_test_set: bool = True,
    num_articles: int = 250,
    max_new_tokens: int = None,
    config: ExperimentConfig = None,
) -> Dict[str, Any]:
    """
    Generates vanilla summaries without any steering or prompt engineering.
    
    Args:
        model_alias: The alias of the model to use (e.g., 'llama3_1b', 'llama3_3b', 'llama3_8b').
        dataset: The dataset to use ('newts', 'arxiv', or 'samsum').
        load_test_set: Whether to load the test set (True) or training set (False).
        num_articles: The number of articles to summarize.
        max_new_tokens: Maximum number of new tokens to generate. If None, uses dataset-specific defaults.
        config: Optional ExperimentConfig instance.
        
    Returns:
        Dictionary containing experiment metadata and generated summaries.
    """
    # Initialize config if not provided
    if config is None:
        config = ExperimentConfig()
    
    # Use dataset-specific token limits if not explicitly provided
    if max_new_tokens is None:
        max_new_tokens = config.DATASET_MAX_TOKENS.get(dataset, 150)
    
    logger.info(f"Loading model {model_alias}...")
    tokenizer, model, device = load_model_and_tokenizer(model_alias=model_alias)
    model.eval()
    
    # Load the dataset
    logger.info(f"Loading {dataset} {'test' if load_test_set else 'train'} dataset with {num_articles} articles...")
    
    if dataset == "newts":
        df = load_newts_dataframe(num_articles=num_articles, load_test_set=load_test_set)
        dataset_obj = NEWTSDataset(dataframe=df)
        dataset_type = "newts"
    elif dataset == "arxiv":
        arxiv_loader = ArXivDataLoader()
        # ArXiv dataset doesn't have train/test splits in our filtered version
        # Load all samples and limit to num_articles
        samples = arxiv_loader.load_split('train', max_samples=num_articles)
        dataset_obj = samples  # Direct list of samples
        dataset_type = "arxiv"
    elif dataset == "samsum":
        samsum_loader = SamSumDataLoader()
        # Load the appropriate split
        if load_test_set:
            samples = samsum_loader.load_test(max_samples=num_articles)
        else:
            samples = samsum_loader.load_train(max_samples=num_articles)
        dataset_obj = samples  # Direct list of samples
        dataset_type = "samsum"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    experiment_information = {
        "experiment_name": "vanilla_baseline",
        "model_alias": model_alias,
        "dataset": dataset,
        "load_test_set": load_test_set,
        "num_articles": num_articles,
        "max_new_tokens": max_new_tokens,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    results = {"experiment_information": experiment_information}
    generated_summaries_dict = {}
    
    try:
        with torch.no_grad():
            for article_idx in range(min(len(dataset_obj), num_articles)):
                if dataset_type == "newts":
                    article_data = dataset_obj[article_idx]
                    article_actual_idx = int(article_data['article_idx']) 
                    docId = article_data['docId']
                    article = article_data['article']
                    tid1 = article_data['tid1']
                    tid2 = article_data['tid2']
                    original_summary1 = article_data['summary1']
                    original_summary2 = article_data['summary2']
                    
                    logger.info(f"Processing article {article_idx + 1}/{num_articles} (Article ID: {article_actual_idx})...")
                    
                    # Generate neutral prompt and summary
                    try:
                        prompt_text = get_summary_prompt(text=article, dataset="newts")  # Default neutral prompt
                        summary_text = generate_text_without_steering_vector(
                            model=model, 
                            tokenizer=tokenizer, 
                            prompt=prompt_text,
                            device=device, 
                            max_new_tokens=max_new_tokens
                        )
                    except Exception as e:
                        logger.error(f"Error generating summary for article {article_actual_idx}: {str(e)}")
                        prompt_text = "Error in prompt generation"
                        summary_text = f"Error: {str(e)}"
                    
                    current_article_results = {
                        'docId': docId,
                        'article_idx': article_actual_idx,
                        'article': article,
                        'tid1': tid1,
                        'tid2': tid2,
                        'original_summary1': original_summary1,
                        'original_summary2': original_summary2,
                        'vanilla_prompt': prompt_text,
                        'vanilla_summary': summary_text
                    }

                    generated_summaries_dict[str(article_actual_idx)] = current_article_results
                    
                elif dataset_type == "arxiv":
                    article_data = dataset_obj[article_idx]
                    article_id = article_data['id']
                    paper_text = article_data['article']
                    original_abstract = article_data['abstract']
                    
                    logger.info(f"Processing paper {article_idx + 1}/{num_articles} (Paper ID: {article_id})...")
                    
                    # Generate neutral prompt and abstract
                    try:
                        prompt_text = get_summary_prompt(text=paper_text, dataset="arxiv")
                        summary_text = generate_text_without_steering_vector(
                            model=model,
                            tokenizer=tokenizer,
                            prompt=prompt_text,
                            device=device,
                            max_new_tokens=max_new_tokens
                        )
                    except Exception as e:
                        logger.error(f"Error generating abstract for paper {article_id}: {str(e)}")
                        prompt_text = "Error in prompt generation"
                        summary_text = f"Error: {str(e)}"
                    
                    current_article_results = {
                        'paper_id': article_id,
                        'paper': paper_text,
                        'original_abstract': original_abstract,
                        'vanilla_prompt': prompt_text,
                        'vanilla_abstract': summary_text
                    }
                    
                    generated_summaries_dict[article_id] = current_article_results
                    
                elif dataset_type == "samsum":
                    conversation_data = dataset_obj[article_idx]
                    conversation_id = conversation_data.get('id', f'sample_{article_idx}')
                    dialogue_text = conversation_data.get('dialogue', '')
                    original_summary = conversation_data.get('summary', '')
                    
                    logger.info(f"Processing conversation {article_idx + 1}/{num_articles} (ID: {conversation_id})...")
                    
                    # Generate neutral prompt and summary
                    try:
                        prompt_text = get_summary_prompt(text=dialogue_text, dataset="samsum")
                        summary_text = generate_text_without_steering_vector(
                            model=model,
                            tokenizer=tokenizer,
                            prompt=prompt_text,
                            device=device,
                            max_new_tokens=max_new_tokens
                        )
                    except Exception as e:
                        logger.error(f"Error generating summary for conversation {conversation_id}: {str(e)}")
                        prompt_text = "Error in prompt generation"
                        summary_text = f"Error: {str(e)}"
                    
                    current_article_results = {
                        'conversation_id': conversation_id,
                        'dialogue': dialogue_text,
                        'original_summary': original_summary,
                        'vanilla_prompt': prompt_text,
                        'vanilla_summary': summary_text
                    }
                    
                    generated_summaries_dict[conversation_id] = current_article_results
                    
                else:
                    raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        results['generated_summaries'] = generated_summaries_dict
        logger.info(f"Generated summaries for {len(generated_summaries_dict)} articles.")
        
        # Save results to file
        dataset_name = f"{dataset.upper()}_{'test' if load_test_set else 'train'}"
        save_results(results=results, model_alias=model_alias, dataset_name=dataset_name, num_articles=num_articles)
        
        return results
    
    except Exception as e:
        logger.error(f"Fatal error in generate_vanilla_summaries: {e}")
        raise


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_results(
    results: Dict[str, Any],
    model_alias: str,
    dataset_name: str,
    num_articles: int,
) -> None:
    """
    Save the generated summaries to a JSON file.
    
    Args:
        results: The results dictionary containing experiment info and summaries.
        model_alias: The model used.
        dataset_name: The dataset used (e.g., "NEWTS_train", "ARXIV_test").
        num_articles: Number of articles processed.
    """
    # Extract dataset type from dataset_name (e.g., "NEWTS_train" -> "newts")
    dataset_type = dataset_name.split('_')[0].lower()
    
    # Use dataset-specific paths
    if dataset_type == "newts":
        base_path = os.getenv("NEWTS_SUMMARIES_PATH", "./data/newts_summaries")
    elif dataset_type == "arxiv":
        base_path = "./data/arxiv_summaries"
    elif dataset_type == "samsum":
        base_path = "./data/samsum_summaries"
    else:
        base_path = "./outputs"
    
    output_dir = os.path.join(base_path, "vanilla_baseline")
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"vanilla_summaries_{model_alias}_{dataset_name}_{num_articles}_articles_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    logger.info(f"Results saved to {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Generate vanilla summaries for different datasets')
    parser.add_argument('--model', type=str, default='llama3_1b', 
                       choices=['llama3_1b', 'llama3_3b', 'llama3_8b', 'gemma_3_1b', 'gemma_3_3b', 'gemma_3_4b', 'gemma_3_9b', 'gemma_3_12b', 'gemma_3_27b',
                               'qwen3_0.6b', 'qwen3_1.7b', 'qwen3_4b', 'qwen3_8b', 'qwen3_14b', 'qwen3_32b'],
                       help='Model to use for generation')
    parser.add_argument('--dataset', type=str, default='newts',
                       choices=['newts', 'arxiv', 'samsum'],
                       help='Dataset to use for summary generation')
    parser.add_argument('--test-set', action='store_true',
                       help='Use test set instead of training set')
    parser.add_argument('--num-articles', type=int, default=250,
                       help='Number of articles to summarize')
    parser.add_argument('--max-tokens', type=int, default=None,
                       help='Maximum number of new tokens to generate (default: dataset-specific)')
    
    args = parser.parse_args()
    
    # Load config to get dataset-specific defaults
    config = ExperimentConfig()
    
    # Use dataset-specific default if not provided
    max_tokens = args.max_tokens
    if max_tokens is None:
        max_tokens = config.DATASET_MAX_TOKENS.get(args.dataset, 150)
        logger.info(f"Using dataset-specific max_tokens: {max_tokens}")
    
    logger.info(f"Starting vanilla summary generation with model={args.model}, "
                f"dataset={args.dataset}, test_set={args.test_set}, "
                f"num_articles={args.num_articles}, max_tokens={max_tokens}")
    
    results = generate_vanilla_summaries(
        model_alias=args.model,
        dataset=args.dataset,
        load_test_set=args.test_set,
        num_articles=args.num_articles,
        max_new_tokens=max_tokens,
        config=config,
    )
    
    logger.info("Vanilla summary generation completed!")


if __name__ == "__main__":
    main()