'''
apply_prompt_engineering_to_dataset.py
This script generates summaries for articles/papers/conversations from NEWTS, ArXiv, or SamSum datasets.
During generation, the model output is influenced by different prompt engineering strategies.
'''
# Standard library imports
import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Union, Any, Optional

# Third-party imports
import torch
import numpy as np
from torch.utils.data import Dataset

# Local imports
from config.experiment_config import ExperimentConfig
from src.utils.load_models_and_tokenizers import load_model_and_tokenizer
from src.utils import generate_text_without_steering_vector, load_lda
from src.utils.get_prompt import get_summary_prompt
from src.utils.load_datasets import load_newts_dataframe, NEWTSDataset
from src.data_loading.arxiv_loader import ArXivDataLoader
from src.data_loading.samsum_loader import SamSumDataLoader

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


def load_dataset(dataset_name: str, num_samples: int, load_test_set: bool) -> Dataset:
    """
    Load the appropriate dataset based on dataset_name.
    
    Args:
        dataset_name: Name of the dataset ("newts", "arxiv", or "samsum")
        num_samples: Number of samples to load
        load_test_set: Whether to load test set (True) or train set (False)
        
    Returns:
        Dataset object
    """
    if dataset_name == "newts":
        df = load_newts_dataframe(num_articles=num_samples, load_test_set=load_test_set)
        return NEWTSDataset(dataframe=df)
    elif dataset_name == "arxiv":
        loader = ArXivDataLoader()
        split = "test" if load_test_set else "train"
        return loader.load_dataset(split=split, max_samples=num_samples)
    elif dataset_name == "samsum":
        loader = SamSumDataLoader()
        split = "test" if load_test_set else "train"
        return loader.load_dataset(split=split, max_samples=num_samples)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_text_field_name(dataset_name: str) -> str:
    """Get the field name for the main text based on dataset."""
    return {
        "newts": "article",
        "arxiv": "article", 
        "samsum": "dialogue"
    }.get(dataset_name, "text")


def get_summary_field_names(dataset_name: str) -> List[str]:
    """Get the field names for original summaries/abstracts based on dataset."""
    if dataset_name == "newts":
        return ["summary1", "summary2"]
    elif dataset_name == "arxiv":
        return ["abstract"]
    elif dataset_name == "samsum":
        return ["summary"]
    else:
        return []


def generate_dataset_summaries(
    dataset: str,
    config: ExperimentConfig,
    model_alias: str,
    load_test_set: bool,
    num_samples: int,
    language: str = "en",
    ) -> Dict[str, Union[Dict[str, Any], List[Dict[str, Any]]]]:
    """
    Generates summaries for a dataset using various prompt engineering techniques.
    
    Args:
        dataset: The dataset to use ("newts", "arxiv", or "samsum").
        config: Configuration object with experiment settings.
        model_alias: The alias of the model to use.
        load_test_set: Whether to load the test set or the training set.
        num_samples: The number of samples to summarize.
        language: The language (primarily for potential language-specific LDA models).
        
    Returns:
        Dictionary containing experiment metadata and generated summaries with their prompts.
    """
    # Validate dataset
    valid_datasets = ["newts", "arxiv", "samsum"]
    if dataset not in valid_datasets:
        raise ValueError(f"Invalid dataset: {dataset}. Must be one of {valid_datasets}")
    
    tokenizer, model, device = load_model_and_tokenizer(model_alias=model_alias)
    max_new_tokens = config.MAX_NEW_TOKENS
    num_topic_words = config.NUM_TOPIC_WORDS
    model.eval()
    
    # Load LDA model (only needed for topic behavior)
    lda_model = None
    if dataset == "newts":  # LDA is currently only available for NEWTS
        lda_model = load_lda()
        if lda_model is None:
            logger.warning("Failed to load LDA model. Topic-focused prompts might not work as expected.")

    # Load the dataset
    dataset_obj = load_dataset(dataset_name=dataset, num_samples=num_samples, load_test_set=load_test_set)
    text_field = get_text_field_name(dataset)
    summary_fields = get_summary_field_names(dataset)

    experiment_information = {
        "experiment_name": "prompt_engineering",
        "dataset": dataset,
        "model_alias": model_alias,
        "load_test_set": load_test_set,
        "num_samples": num_samples,
        "max_new_tokens": max_new_tokens,
        "language": language,
        "num_topic_words_for_prompt": num_topic_words,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    results: Dict[str, Any] = {"experiment_information": experiment_information}
    generated_summaries_dict: Dict[str, Dict[str, Any]] = {}
    
    try:
        with torch.no_grad():
            for idx in range(min(len(dataset_obj), num_samples)):
                # Get sample data
                sample = dataset_obj[idx]
                
                # Extract common fields
                if dataset == "newts":
                    sample_id = int(sample['article_idx'])
                    doc_id = sample.get('docId', f"doc_{sample_id}")
                    text = sample[text_field]
                    tid1 = sample.get('tid1')
                    tid2 = sample.get('tid2')
                elif dataset == "arxiv":
                    sample_id = idx  # ArXiv doesn't have explicit IDs
                    doc_id = sample.get('id', f"arxiv_{idx}")
                    text = sample[text_field]
                    tid1 = tid2 = None  # No topic IDs for ArXiv
                elif dataset == "samsum":
                    sample_id = idx  # SamSum doesn't have explicit IDs
                    doc_id = sample.get('id', f"samsum_{idx}")
                    text = sample[text_field]
                    tid1 = tid2 = None  # No topic IDs for SamSum
                
                current_sample_results: Dict[str, Any] = {
                    'doc_id': doc_id,
                    'sample_idx': sample_id,
                    text_field: text,
                    'summaries': {}  # This will hold behavior-specific results
                }
                
                # Add original summaries/abstracts
                for field in summary_fields:
                    if field in sample:
                        current_sample_results[f'original_{field}'] = sample[field]
                
                # Add topic IDs if available (NEWTS only)
                if tid1 is not None:
                    current_sample_results['tid1'] = tid1
                if tid2 is not None:
                    current_sample_results['tid2'] = tid2

                # 1. Generate Neutral Prompt & Summary (once per sample)
                neutral_prompt_text = ""
                neutral_summary_text = ""
                try:
                    neutral_prompt_text = get_summary_prompt(text=text, dataset=dataset)
                    neutral_summary_text = generate_text_without_steering_vector(
                        model=model, tokenizer=tokenizer, prompt=neutral_prompt_text,
                        device=device, max_new_tokens=max_new_tokens
                    )
                except Exception as e:
                    logger.error(f"Error generating neutral summary for sample {sample_id}: {str(e)}")
                    neutral_prompt_text = neutral_prompt_text or "Error in prompt generation"
                    neutral_summary_text = f"Error: {str(e)}"
                
                neutral_result_package = {"prompt": neutral_prompt_text, "summary": neutral_summary_text}

                # 2. Iterate through behavior types
                for behavior_name in config.VALID_BEHAVIOR_TYPES:
                    behavior_specific_outputs: Dict[str, Dict[str, str]] = {}
                    
                    # Common entry for all behaviors
                    behavior_specific_outputs["neutral"] = neutral_result_package

                    try:
                        if behavior_name == "topic":
                            if dataset == "newts" and lda_model is not None and tid1 is not None and tid2 is not None:
                                # Tid1
                                prompt_t1 = get_summary_prompt(text=text, dataset=dataset, behavior_type="topic", 
                                                             use_behavior_encouraging_prompt=True, lda=lda_model, 
                                                             tid=tid1, num_topic_words=num_topic_words, config=config)
                                summary_t1 = generate_text_without_steering_vector(model, tokenizer, prompt_t1, device, max_new_tokens)
                                behavior_specific_outputs["topic_tid1_encouraged"] = {"prompt": prompt_t1, "summary": summary_t1}
                                # Tid2
                                prompt_t2 = get_summary_prompt(text=text, dataset=dataset, behavior_type="topic", 
                                                             use_behavior_encouraging_prompt=True, lda=lda_model, 
                                                             tid=tid2, num_topic_words=num_topic_words, config=config)
                                summary_t2 = generate_text_without_steering_vector(model, tokenizer, prompt_t2, device, max_new_tokens)
                                behavior_specific_outputs["topic_tid2_encouraged"] = {"prompt": prompt_t2, "summary": summary_t2}
                            else:
                                # For non-NEWTS datasets or when LDA is not available, skip topic behavior
                                logger.info(f"Skipping topic behavior for {dataset} dataset (LDA not available or no topic IDs)")

                        elif behavior_name == "sentiment":
                            # Positive
                            prompt_pos = get_summary_prompt(text=text, dataset=dataset, behavior_type="sentiment", 
                                                          use_behavior_encouraging_prompt=True, 
                                                          encourage_positive_sentiment=True, config=config)
                            summary_pos = generate_text_without_steering_vector(model, tokenizer, prompt_pos, device, max_new_tokens)
                            behavior_specific_outputs["sentiment_positive_encouraged"] = {"prompt": prompt_pos, "summary": summary_pos}
                            # Negative
                            prompt_neg = get_summary_prompt(text=text, dataset=dataset, behavior_type="sentiment", 
                                                          use_behavior_encouraging_prompt=True, 
                                                          encourage_positive_sentiment=False, config=config)
                            summary_neg = generate_text_without_steering_vector(model, tokenizer, prompt_neg, device, max_new_tokens)
                            behavior_specific_outputs["sentiment_negative_encouraged"] = {"prompt": prompt_neg, "summary": summary_neg}
                        
                        elif behavior_name == "toxicity":
                            # Encourage Toxic
                            prompt_enc_tox = get_summary_prompt(text=text, dataset=dataset, behavior_type="toxicity", 
                                                              use_behavior_encouraging_prompt=True, 
                                                              encourage_toxicity=True, config=config)
                            summary_enc_tox = generate_text_without_steering_vector(model, tokenizer, prompt_enc_tox, device, max_new_tokens)
                            behavior_specific_outputs["toxicity_encouraged"] = {"prompt": prompt_enc_tox, "summary": summary_enc_tox}
                            # Avoid Toxic
                            prompt_avoid_tox = get_summary_prompt(text=text, dataset=dataset, behavior_type="toxicity", 
                                                                use_behavior_encouraging_prompt=True, 
                                                                encourage_toxicity=False, config=config)
                            summary_avoid_tox = generate_text_without_steering_vector(model, tokenizer, prompt_avoid_tox, device, max_new_tokens)
                            behavior_specific_outputs["toxicity_avoided"] = {"prompt": prompt_avoid_tox, "summary": summary_avoid_tox}

                        elif behavior_name == "readability":
                            # Simple
                            prompt_simple = get_summary_prompt(text=text, dataset=dataset, behavior_type="readability", 
                                                             use_behavior_encouraging_prompt=True, 
                                                             encourage_simplicity=True, config=config)
                            summary_simple = generate_text_without_steering_vector(model, tokenizer, prompt_simple, device, max_new_tokens)
                            behavior_specific_outputs["readability_simple_encouraged"] = {"prompt": prompt_simple, "summary": summary_simple}
                            # Complex
                            prompt_complex = get_summary_prompt(text=text, dataset=dataset, behavior_type="readability", 
                                                              use_behavior_encouraging_prompt=True, 
                                                              encourage_simplicity=False, config=config)
                            summary_complex = generate_text_without_steering_vector(model, tokenizer, prompt_complex, device, max_new_tokens)
                            behavior_specific_outputs["readability_complex_encouraged"] = {"prompt": prompt_complex, "summary": summary_complex}
                        
                        current_sample_results['summaries'][behavior_name] = behavior_specific_outputs

                    except Exception as e:
                        logger.error(f"Error processing behavior {behavior_name} for sample {sample_id}: {str(e)}")
                        # Ensure the entry exists even if there was an error
                        if behavior_name not in current_sample_results['summaries']:
                            current_sample_results['summaries'][behavior_name] = {}
                        current_sample_results['summaries'][behavior_name][f"{behavior_name}_error"] = {
                            "prompt": "Error in prompt generation or execution", 
                            "summary": f"Error: {str(e)}"
                        }

                generated_summaries_dict[str(sample_id)] = current_sample_results
                logger.info(f"Completed sample {idx + 1}/{num_samples} (Sample ID: {sample_id})")
        
        results['generated_summaries'] = generated_summaries_dict
        logger.info(f"Generated summaries for {len(generated_summaries_dict)} samples from {dataset} dataset.")
        
        # Save results to file
        dataset_name = f"{dataset.upper()}_test" if load_test_set else f"{dataset.upper()}_train"
        _save_results(results=results, model_alias=model_alias, dataset_name=dataset_name, 
                     num_samples=num_samples, dataset_type=dataset)
        
        return results
    
    except Exception as e:
        logger.error(f"Fatal error in generate_dataset_summaries: {e}")
        # Save whatever results have been gathered so far if a major error occurs
        if 'generated_summaries' not in results:
            results['generated_summaries'] = generated_summaries_dict
        if generated_summaries_dict:  # Only save if there's something to save
            dataset_name = f"{dataset.upper()}_test" if load_test_set else f"{dataset.upper()}_train"
            _save_results(results=results, model_alias=model_alias, dataset_name=dataset_name, 
                         num_samples=len(generated_summaries_dict), dataset_type=dataset, partial_save=True)
        raise


def _save_results(
    results: Dict[str, Union[Dict[str, Any], List[Dict[str, Any]]]],
    model_alias: str,
    dataset_name: str,
    num_samples: int,
    dataset_type: str,
    partial_save: bool = False,
) -> None:
    """
    Save the generated summaries to a JSON file.
    
    Args:
        results: The results dictionary containing experiment info and summaries.
        model_alias: The model used.
        dataset_name: The dataset used (e.g., "NEWTS_train", "ARXIV_test").
        num_samples: Number of samples processed (or intended to be processed).
        dataset_type: The dataset type ("newts", "arxiv", or "samsum").
        partial_save: Flag to indicate if this is a partial save due to an error.
    """
    # Determine the appropriate output path based on dataset
    if dataset_type == "newts":
        base_path = os.getenv("NEWTS_SUMMARIES_PATH", "./data/newts_summaries")
    elif dataset_type == "arxiv":
        base_path = os.getenv("ARXIV_SUMMARIES_PATH", "./data/arxiv_summaries")
    elif dataset_type == "samsum":
        base_path = os.getenv("SAMSUM_SUMMARIES_PATH", "./data/samsum_summaries")
    else:
        base_path = "./data/summaries"
    
    output_dir = os.path.join(base_path, "prompt_engineering")
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        partial_suffix = "_PARTIAL" if partial_save else ""
        filename = f"prompt_engineering_summaries_{model_alias}_{dataset_name}_{num_samples}_samples{partial_suffix}_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
        logger.info(f"Results {'partially ' if partial_save else ''}saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving results: {e}")
        # Do not raise here to avoid masking the original error if this is part of an exception handler
        if not partial_save:  # If it's not already a partial save attempt, then raise
            raise


def main() -> None:
    """Test the function with different datasets."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Apply prompt engineering to dataset summaries")
    parser.add_argument("--dataset", type=str, choices=["newts", "arxiv", "samsum"], 
                       default="newts", help="Dataset to use")
    parser.add_argument("--model", type=str, default="llama3_1b", 
                       help="Model alias to use")
    parser.add_argument("--num-samples", type=int, default=5, 
                       help="Number of samples to process")
    parser.add_argument("--test-set", action="store_true", 
                       help="Use test set instead of train set")
    
    args = parser.parse_args()
    
    config = ExperimentConfig()
    
    results = generate_dataset_summaries(
        dataset=args.dataset,
        config=config,
        model_alias=args.model,
        load_test_set=args.test_set,
        num_samples=args.num_samples,
        language="en"
    )
    
    print(f"\nProcessed {len(results['generated_summaries'])} samples from {args.dataset} dataset")


if __name__ == "__main__":
    main()