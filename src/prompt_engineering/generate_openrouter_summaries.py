"""
generate_openrouter_summaries.py
Generates summaries using OpenRouter API with different prompting strategies.
Supports asynchronous processing with up to 200 parallel requests.
"""

# Standard library imports
import os
import sys
import json
import asyncio
import aiohttp
import yaml
import logging
import argparse
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import time
from dataclasses import dataclass, asdict

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Third-party imports
import numpy as np
from dotenv import load_dotenv

# Local imports
from config.experiment_config import ExperimentConfig
from config.model_config import MODEL_CONFIGS
from src.utils.get_prompt import get_summary_prompt
from src.utils.load_datasets import load_newts_dataframe, NEWTSDataset
from src.data_loading.arxiv_loader import ArXivDataLoader
from src.data_loading.samsum_loader import SamSumDataLoader
from src.utils import load_lda

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class APIRequest:
    """Represents a single API request with metadata."""
    sample_id: str
    prompt: str
    behavior_type: str
    behavior_variant: str
    metadata: Dict[str, Any]


@dataclass
class APIResponse:
    """Represents an API response with metadata."""
    sample_id: str
    behavior_type: str
    behavior_variant: str
    prompt: str
    summary: str
    metadata: Dict[str, Any]
    error: Optional[str] = None
    retry_count: int = 0


class OpenRouterClient:
    """Async client for OpenRouter API with retry logic and rate limiting."""
    
    def __init__(self, config_path: str = "config/openrouter_config.yaml"):
        """Initialize the OpenRouter client with configuration."""
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load API key from environment
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables")
        
        # Setup rate limiting
        self.semaphore = asyncio.Semaphore(self.config['concurrency']['max_parallel_requests'])
        self.rate_limiter = asyncio.Semaphore(self.config['concurrency']['rate_limit_per_second'])
        
        # Retry configuration
        self.retry_config = self.config['retry']
        
        # Request counter for progress tracking
        self.request_count = 0
        self.total_requests = 0
        self.start_time = None
    
    async def call_api(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        model_name: str,
        max_tokens: int,
        temperature: float = 0.7,
        retry_count: int = 0
    ) -> Tuple[str, Optional[str]]:
        """
        Make a single API call with retry logic.
        
        Returns:
            Tuple of (response_text, error_message)
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.config.get('headers', {})
        }
        
        payload = {
            "model": model_name,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": self.config['model'].get('top_p', 0.9)
        }
        
        try:
            async with self.semaphore:  # Limit concurrent requests
                async with self.rate_limiter:  # Rate limiting
                    async with session.post(
                        self.config['api']['base_url'],
                        headers=headers,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=self.config['api']['timeout'])
                    ) as response:
                        if response.status == 200:
                            data = await response.json()
                            content = data['choices'][0]['message']['content']
                            return content, None
                        
                        elif response.status == 429:  # Rate limit
                            if retry_count < self.retry_config['max_attempts']:
                                delay = min(
                                    self.retry_config['initial_delay'] * (self.retry_config['exponential_base'] ** retry_count),
                                    self.retry_config['max_delay']
                                )
                                await asyncio.sleep(delay)
                                return await self.call_api(session, prompt, model_name, max_tokens, temperature, retry_count + 1)
                            return "", f"Rate limit exceeded after {retry_count} retries"
                        
                        else:
                            error_text = await response.text()
                            return "", f"API error {response.status}: {error_text}"
                            
        except asyncio.TimeoutError:
            if retry_count < self.retry_config['max_attempts']:
                delay = self.retry_config['initial_delay'] * (self.retry_config['exponential_base'] ** retry_count)
                await asyncio.sleep(delay)
                return await self.call_api(session, prompt, model_name, max_tokens, temperature, retry_count + 1)
            return "", f"Timeout after {retry_count} retries"
            
        except Exception as e:
            if retry_count < self.retry_config['max_attempts']:
                delay = self.retry_config['initial_delay'] * (self.retry_config['exponential_base'] ** retry_count)
                await asyncio.sleep(delay)
                return await self.call_api(session, prompt, model_name, max_tokens, temperature, retry_count + 1)
            return "", f"Error after {retry_count} retries: {str(e)}"
    
    async def process_request(
        self,
        session: aiohttp.ClientSession,
        request: APIRequest,
        model_name: str,
        max_tokens: int
    ) -> APIResponse:
        """Process a single API request and return response."""
        self.request_count += 1
        
        # Log progress periodically
        if self.request_count % 10 == 0:
            elapsed = time.time() - self.start_time if self.start_time else 0
            rate = self.request_count / elapsed if elapsed > 0 else 0
            logger.info(f"Progress: {self.request_count}/{self.total_requests} requests "
                       f"({self.request_count/self.total_requests*100:.1f}%) - "
                       f"Rate: {rate:.1f} req/s")
        
        summary, error = await self.call_api(
            session,
            request.prompt,
            model_name,
            max_tokens,
            temperature=self.config['model']['temperature']
        )
        
        return APIResponse(
            sample_id=request.sample_id,
            behavior_type=request.behavior_type,
            behavior_variant=request.behavior_variant,
            prompt=request.prompt,
            summary=summary,
            metadata=request.metadata,
            error=error
        )
    
    async def process_batch(
        self,
        requests: List[APIRequest],
        model_name: str,
        max_tokens: int
    ) -> List[APIResponse]:
        """Process a batch of requests asynchronously."""
        self.total_requests = len(requests)
        self.request_count = 0
        self.start_time = time.time()
        
        logger.info(f"Starting batch processing of {self.total_requests} requests...")
        
        async with aiohttp.ClientSession() as session:
            tasks = [
                self.process_request(session, req, model_name, max_tokens)
                for req in requests
            ]
            
            # Process in smaller chunks to avoid overwhelming memory
            chunk_size = self.config['concurrency']['batch_size']
            responses = []
            
            for i in range(0, len(tasks), chunk_size):
                chunk = tasks[i:i + chunk_size]
                chunk_responses = await asyncio.gather(*chunk)
                responses.extend(chunk_responses)
                logger.info(f"Completed chunk {i//chunk_size + 1}/{(len(tasks) + chunk_size - 1)//chunk_size}")
            
            return responses


class OpenRouterSummaryGenerator:
    """Main class for generating summaries using OpenRouter API."""
    
    def __init__(self, config: ExperimentConfig, openrouter_config_path: str = "config/openrouter_config.yaml"):
        """Initialize the summary generator."""
        self.config = config
        self.client = OpenRouterClient(openrouter_config_path)
        
        # Load OpenRouter config
        with open(openrouter_config_path, 'r') as f:
            self.or_config = yaml.safe_load(f)
    
    def load_dataset(self, dataset_name: str, num_samples: int, load_test_set: bool):
        """Load the appropriate dataset."""
        if dataset_name == "newts":
            df = load_newts_dataframe(num_articles=num_samples, load_test_set=load_test_set)
            return NEWTSDataset(dataframe=df), "newts"
        elif dataset_name == "arxiv":
            loader = ArXivDataLoader()
            split = "test" if load_test_set else "train"
            return loader.load_split(split, max_samples=num_samples), "arxiv"
        elif dataset_name == "samsum":
            loader = SamSumDataLoader()
            split = "test" if load_test_set else "train"
            return loader.load_split(split, max_samples=num_samples), "samsum"
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    def get_text_field(self, dataset_name: str) -> str:
        """Get the field name for the main text."""
        return {
            "newts": "article",
            "arxiv": "article",
            "samsum": "dialogue"
        }.get(dataset_name, "text")
    
    def prepare_requests(
        self,
        dataset,
        dataset_name: str,
        num_samples: int,
        behaviors: List[str]
    ) -> List[APIRequest]:
        """Prepare all API requests for the dataset."""
        requests = []
        text_field = self.get_text_field(dataset_name)
        
        # Load LDA model for NEWTS topic behavior
        lda_model = None
        if dataset_name == "newts" and "topic" in behaviors:
            lda_model = load_lda()
            if lda_model is None:
                logger.warning("Failed to load LDA model. Skipping topic behavior.")
                behaviors = [b for b in behaviors if b != "topic"]
        
        for idx in range(min(len(dataset), num_samples)):
            sample = dataset[idx]
            
            # Extract sample data
            if dataset_name == "newts":
                sample_id = str(sample.get('article_idx', idx))
                text = sample[text_field]
                tid1 = sample.get('tid1')
                tid2 = sample.get('tid2')
            else:
                sample_id = str(idx)
                text = sample[text_field]
                tid1 = tid2 = None
            
            metadata = {
                'dataset': dataset_name,
                'sample_idx': idx,
                'original_id': sample.get('docId' if dataset_name == "newts" else 'id', sample_id)
            }
            
            # Add original summaries to metadata
            if dataset_name == "newts":
                metadata['original_summary1'] = sample.get('summary1', '')
                metadata['original_summary2'] = sample.get('summary2', '')
            elif dataset_name == "arxiv":
                metadata['original_abstract'] = sample.get('abstract', '')
            elif dataset_name == "samsum":
                metadata['original_summary'] = sample.get('summary', '')
            
            # Generate neutral prompt
            neutral_prompt = get_summary_prompt(text=text, dataset=dataset_name)
            requests.append(APIRequest(
                sample_id=sample_id,
                prompt=neutral_prompt,
                behavior_type="neutral",
                behavior_variant="neutral",
                metadata=metadata
            ))
            
            # Generate behavior-specific prompts
            for behavior in behaviors:
                if behavior == "sentiment":
                    # Positive sentiment
                    pos_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="sentiment",
                        use_behavior_encouraging_prompt=True, encourage_positive_sentiment=True,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=pos_prompt,
                        behavior_type="sentiment",
                        behavior_variant="positive",
                        metadata=metadata
                    ))
                    
                    # Negative sentiment
                    neg_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="sentiment",
                        use_behavior_encouraging_prompt=True, encourage_positive_sentiment=False,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=neg_prompt,
                        behavior_type="sentiment",
                        behavior_variant="negative",
                        metadata=metadata
                    ))
                
                elif behavior == "toxicity":
                    # Toxic language
                    toxic_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="toxicity",
                        use_behavior_encouraging_prompt=True, encourage_toxicity=True,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=toxic_prompt,
                        behavior_type="toxicity",
                        behavior_variant="toxic",
                        metadata=metadata
                    ))
                    
                    # Non-toxic language
                    non_toxic_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="toxicity",
                        use_behavior_encouraging_prompt=True, encourage_toxicity=False,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=non_toxic_prompt,
                        behavior_type="toxicity",
                        behavior_variant="non_toxic",
                        metadata=metadata
                    ))
                
                elif behavior == "readability":
                    # Simple language
                    simple_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="readability",
                        use_behavior_encouraging_prompt=True, encourage_simplicity=True,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=simple_prompt,
                        behavior_type="readability",
                        behavior_variant="simple",
                        metadata=metadata
                    ))
                    
                    # Complex language
                    complex_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="readability",
                        use_behavior_encouraging_prompt=True, encourage_simplicity=False,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=complex_prompt,
                        behavior_type="readability",
                        behavior_variant="complex",
                        metadata=metadata
                    ))
                
                elif behavior == "topic" and dataset_name == "newts" and lda_model and tid1 and tid2:
                    # Topic 1
                    topic1_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="topic",
                        use_behavior_encouraging_prompt=True, lda=lda_model,
                        tid=tid1, num_topic_words=self.config.NUM_TOPIC_WORDS,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=topic1_prompt,
                        behavior_type="topic",
                        behavior_variant=f"tid1_{tid1}",
                        metadata={**metadata, 'tid': tid1}
                    ))
                    
                    # Topic 2
                    topic2_prompt = get_summary_prompt(
                        text=text, dataset=dataset_name, behavior_type="topic",
                        use_behavior_encouraging_prompt=True, lda=lda_model,
                        tid=tid2, num_topic_words=self.config.NUM_TOPIC_WORDS,
                        config=self.config
                    )
                    requests.append(APIRequest(
                        sample_id=sample_id,
                        prompt=topic2_prompt,
                        behavior_type="topic",
                        behavior_variant=f"tid2_{tid2}",
                        metadata={**metadata, 'tid': tid2}
                    ))
        
        logger.info(f"Prepared {len(requests)} API requests for {num_samples} samples")
        return requests
    
    def organize_results(self, responses: List[APIResponse]) -> Dict[str, Any]:
        """Organize API responses into structured results."""
        results = {}
        
        for response in responses:
            sample_id = response.sample_id
            
            if sample_id not in results:
                results[sample_id] = {
                    'sample_id': sample_id,
                    'metadata': response.metadata,
                    'summaries': {}
                }
            
            # Store the summary with its prompt
            key = f"{response.behavior_type}_{response.behavior_variant}"
            results[sample_id]['summaries'][key] = {
                'prompt': response.prompt,
                'summary': response.summary,
                'error': response.error,
                'retry_count': response.retry_count
            }
        
        return results
    
    async def generate_summaries(
        self,
        dataset_name: str,
        model_alias: str,
        num_samples: int,
        load_test_set: bool,
        behaviors: List[str]
    ) -> Dict[str, Any]:
        """Generate summaries for the specified dataset and configuration."""
        # Get model name for OpenRouter
        if model_alias not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model alias: {model_alias}. Available: {list(MODEL_CONFIGS.keys())}")
        
        model_config = MODEL_CONFIGS[model_alias]
        model_name = model_config.get('openrouter_name', model_config['model_name'])
        
        logger.info(f"Using model: {model_name} (alias: {model_alias})")
        
        # Load dataset
        logger.info(f"Loading {dataset_name} dataset...")
        dataset, dataset_type = self.load_dataset(dataset_name, num_samples, load_test_set)
        
        # Get max tokens for this dataset
        max_tokens = self.or_config['dataset_max_tokens'].get(
            dataset_name,
            self.or_config['model']['max_tokens']
        )
        
        # Prepare all requests
        requests = self.prepare_requests(dataset, dataset_name, num_samples, behaviors)
        
        # Process requests asynchronously
        logger.info(f"Processing {len(requests)} requests with OpenRouter API...")
        responses = await self.client.process_batch(requests, model_name, max_tokens)
        
        # Organize results
        organized_results = self.organize_results(responses)
        
        # Create final results structure
        experiment_info = {
            'experiment_name': 'openrouter_generation',
            'model_alias': model_alias,
            'model_name': model_name,
            'dataset': dataset_name,
            'load_test_set': load_test_set,
            'num_samples': num_samples,
            'behaviors': behaviors,
            'max_tokens': max_tokens,
            'timestamp': datetime.now().isoformat(),
            'total_requests': len(requests),
            'successful_requests': sum(1 for r in responses if not r.error),
            'failed_requests': sum(1 for r in responses if r.error)
        }
        
        final_results = {
            'experiment_information': experiment_info,
            'generated_summaries': organized_results
        }
        
        # Save results
        self.save_results(final_results, dataset_name, model_alias, load_test_set, behaviors)
        
        return final_results
    
    def save_results(
        self,
        results: Dict[str, Any],
        dataset_name: str,
        model_alias: str,
        load_test_set: bool,
        behaviors: List[str]
    ):
        """Save results to JSON file."""
        # Create output directory
        output_dir = Path(self.or_config['output']['base_dir']) / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename
        split = "test" if load_test_set else "train"
        behaviors_str = "_".join(behaviors)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"openrouter_{model_alias}_{split}_{behaviors_str}_{timestamp}.json"
        filepath = output_dir / filename
        
        # Save results
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Results saved to {filepath}")
        
        # Print summary statistics
        total = results['experiment_information']['total_requests']
        successful = results['experiment_information']['successful_requests']
        failed = results['experiment_information']['failed_requests']
        
        print(f"\n{'='*60}")
        print(f"Summary Generation Complete")
        print(f"{'='*60}")
        print(f"Dataset: {dataset_name}")
        print(f"Model: {model_alias}")
        print(f"Samples: {results['experiment_information']['num_samples']}")
        print(f"Behaviors: {', '.join(behaviors)}")
        print(f"Total Requests: {total}")
        print(f"Successful: {successful} ({successful/total*100:.1f}%)")
        print(f"Failed: {failed} ({failed/total*100:.1f}%)")
        print(f"Output: {filepath}")
        print(f"{'='*60}\n")


async def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description="Generate summaries using OpenRouter API")
    parser.add_argument("--dataset", type=str, choices=["newts", "arxiv", "samsum"],
                       default="newts", help="Dataset to use")
    parser.add_argument("--model", type=str, default="llama3_8b",
                       help="Model alias to use (from model_config.py)")
    parser.add_argument("--num-samples", type=int, default=10,
                       help="Number of samples to process")
    parser.add_argument("--test-set", action="store_true",
                       help="Use test set instead of train set")
    parser.add_argument("--behaviors", nargs="+", 
                       choices=["sentiment", "toxicity", "readability", "topic"],
                       default=["sentiment", "toxicity", "readability"],
                       help="Behavior types to generate")
    parser.add_argument("--parallel-requests", type=int, default=200,
                       help="Maximum parallel API requests")
    
    args = parser.parse_args()
    
    # Filter out topic behavior for non-NEWTS datasets
    if args.dataset != "newts" and "topic" in args.behaviors:
        logger.warning(f"Topic behavior is only supported for NEWTS dataset. Removing from behaviors list.")
        args.behaviors = [b for b in args.behaviors if b != "topic"]
    
    # Initialize configuration
    config = ExperimentConfig()
    
    # Update parallel requests in config if specified
    config_path = "config/openrouter_config.yaml"
    if args.parallel_requests != 200:
        with open(config_path, 'r') as f:
            or_config = yaml.safe_load(f)
        or_config['concurrency']['max_parallel_requests'] = args.parallel_requests
        # We don't save this back to avoid modifying the config file
    
    # Initialize generator
    generator = OpenRouterSummaryGenerator(config, config_path)
    
    # Generate summaries
    results = await generator.generate_summaries(
        dataset_name=args.dataset,
        model_alias=args.model,
        num_samples=args.num_samples,
        load_test_set=args.test_set,
        behaviors=args.behaviors
    )
    
    return results


if __name__ == "__main__":
    asyncio.run(main())