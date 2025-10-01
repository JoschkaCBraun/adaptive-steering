"""
Generate summaries using Gemma 3 models with proper multimodal support.
This script is specifically designed for Gemma 3's architecture.
"""

import os
import json
import numpy as np
import logging
from datetime import datetime
from typing import Dict, Any
import argparse
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.append(parent_dir)

from config.model_config import MODEL_CONFIGS
from src.utils.get_prompt import get_summary_prompt
from src.utils.load_datasets import load_newts_dataframe, NEWTSDataset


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


def generate_gemma3_summaries(
    model_alias: str,
    load_test_set: bool,
    num_articles: int,
    max_new_tokens: int = 150,
) -> Dict[str, Any]:
    """
    Generates summaries using Gemma 3 models with proper configuration.
    """
    if model_alias not in MODEL_CONFIGS or "gemma_3" not in model_alias:
        raise ValueError(f"Invalid Gemma 3 model: {model_alias}")
    
    model_name = MODEL_CONFIGS[model_alias]['model_name']
    
    logger.info(f"Loading Gemma 3 model {model_alias} ({model_name})...")
    
    # Proper device handling for Mac
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        # Don't use device_map for MPS
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            token=os.getenv('HUGGINGFACE_TOKEN'),
            trust_remote_code=True
        ).to(device)
    else:
        # Use device_map for CUDA/CPU
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            token=os.getenv('HUGGINGFACE_TOKEN'),
            trust_remote_code=True
        )
        device = model.device
    
    model.eval()
    
    # Use AutoProcessor for Gemma 3
    processor = AutoProcessor.from_pretrained(
        model_name,
        token=os.getenv('HUGGINGFACE_TOKEN'),
        trust_remote_code=True
    )
    
    # Load dataset
    logger.info(f"Loading {'test' if load_test_set else 'train'} dataset with {num_articles} articles...")
    df = load_newts_dataframe(num_articles=num_articles, load_test_set=load_test_set)
    dataset = NEWTSDataset(dataframe=df)
    
    experiment_information = {
        "experiment_name": "gemma3_vanilla",
        "model_alias": model_alias,
        "load_test_set": load_test_set,
        "num_articles": num_articles,
        "max_new_tokens": max_new_tokens,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    results = {"experiment_information": experiment_information}
    generated_summaries_dict = {}
    
    try:
        with torch.no_grad():
            for article_idx in range(min(len(dataset), num_articles)):
                article_data = dataset[article_idx]
                article_actual_idx = int(article_data['article_idx'])
                docId = article_data['docId']
                article = article_data['article']
                tid1 = article_data['tid1']
                tid2 = article_data['tid2']
                original_summary1 = article_data['summary1']
                original_summary2 = article_data['summary2']
                
                logger.info(f"Processing article {article_idx + 1}/{num_articles} (Article ID: {article_actual_idx})...")
                
                try:
                    # Get neutral prompt
                    prompt_text = get_summary_prompt(text=article, dataset="newts")
                    
                    # Create message format for Gemma 3
                    messages = [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": prompt_text}]
                        }
                    ]
                    
                    # Process with chat template
                    inputs = processor.apply_chat_template(
                        messages, 
                        add_generation_prompt=True, 
                        tokenize=True,
                        return_dict=True, 
                        return_tensors="pt"
                    ).to(device, dtype=torch.bfloat16)
                    
                    input_len = inputs["input_ids"].shape[-1]
                    
                    # Generate
                    with torch.inference_mode():
                        generation = model.generate(
                            **inputs, 
                            max_new_tokens=max_new_tokens, 
                            do_sample=True,
                            top_p=0.95,
                            top_k=50,
                            temperature=1.0
                        )
                        generation = generation[0][input_len:]
                    
                    # Decode
                    summary_text = processor.decode(generation, skip_special_tokens=True)
                    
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
        
        results['generated_summaries'] = generated_summaries_dict
        logger.info(f"Generated summaries for {len(generated_summaries_dict)} articles.")
        
        # Save results
        dataset_name = "NEWTS_test" if load_test_set else "NEWTS_train"
        save_results(results=results, model_alias=model_alias, dataset_name=dataset_name, num_articles=num_articles)
        
        return results
        
    except Exception as e:
        logger.error(f"Fatal error in generate_gemma3_summaries: {e}")
        raise


def save_results(
    results: Dict[str, Any],
    model_alias: str,
    dataset_name: str,
    num_articles: int,
) -> None:
    """Save the generated summaries to a JSON file."""
    NEWTS_SUMMARIES_PATH = os.getenv("NEWTS_SUMMARIES_PATH", "./outputs")
    output_dir = os.path.join(NEWTS_SUMMARIES_PATH, "vanilla_baseline")
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"gemma3_summaries_{model_alias}_{dataset_name}_{num_articles}_articles_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    logger.info(f"Results saved to {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Generate summaries with Gemma 3 models')
    parser.add_argument('--model', type=str, default='gemma_3_1b',
                       choices=['gemma_3_1b', 'gemma_3_4b', 'gemma_3_12b', 'gemma_3_27b'],
                       help='Gemma 3 model to use')
    parser.add_argument('--test-set', action='store_true',
                       help='Use test set instead of training set')
    parser.add_argument('--num-articles', type=int, default=3,
                       help='Number of articles to summarize')
    parser.add_argument('--max-tokens', type=int, default=150,
                       help='Maximum number of new tokens to generate')
    
    args = parser.parse_args()
    
    logger.info(f"Starting Gemma 3 summary generation with model={args.model}, "
                f"test_set={args.test_set}, num_articles={args.num_articles}")
    
    results = generate_gemma3_summaries(
        model_alias=args.model,
        load_test_set=args.test_set,
        num_articles=args.num_articles,
        max_new_tokens=args.max_tokens,
    )
    
    logger.info("Gemma 3 summary generation completed!")


if __name__ == "__main__":
    main()