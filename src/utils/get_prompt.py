"""
get_prompt.py
This file contains functions to generate prompts for article summarization.
"""
import logging
from typing import Optional, Any, List

from src.utils.lda_utils import get_topic_words
from src.utils.validate_inputs import validate_behavior_type
from config.experiment_config import ExperimentConfig
# Configure logger
logging.basicConfig(level=logging.INFO) # Basic config for demonstration
logger = logging.getLogger(__name__)

# --- Constants ---
BASE_SUMMARY_INSTRUCTION = "Write a four sentence summary of the article"
PROMPT_TEMPLATE = '{instruction}\nArticle:\n{article}\nSummary:\n'

# Dataset-specific base instructions
DATASET_BASE_INSTRUCTIONS = {
    "newts": "Write a four sentence summary of the article",
    "arxiv": "Write a ten sentence abstract for the paper",
    "samsum": "Write a one sentence summary of the conversation"
}

# Dataset-specific prompt templates
DATASET_PROMPT_TEMPLATES = {
    "newts": '{instruction}\nArticle:\n{article}\nSummary:\n',
    "arxiv": '{instruction}\nPaper:\n{article}\nAbstract:\n',
    "samsum": '{instruction}\nConversation:\n{article}\nSummary:\n'
}

def get_summary_prompt(
    text: str,
    dataset: str = "newts",
    behavior_type: str = None,
    use_behavior_encouraging_prompt: bool = False,
    encourage_positive_sentiment: bool = True,
    encourage_toxicity: bool = True,
    encourage_simplicity: bool = True,
    lda: Optional[Any] = None,
    tid: Optional[int] = None,
    num_topic_words: Optional[int] = None,
    config: Optional[ExperimentConfig] = None
) -> str:
    """
    Constructs a summary prompt for different datasets, optionally focusing on a specific behavior.
    
    Args:
        text: The text to be summarized (article for NEWTS/ArXiv, conversation for SamSum).
        dataset: The dataset type ("newts", "arxiv", or "samsum").
        behavior_type: The type of behavior to focus on (e.g., "topic", "sentiment", "toxicity", "readability").
        use_behavior_encouraging_prompt: Whether to enhance the prompt with a behavior-encouraging instruction.
        encourage_positive_sentiment: Whether to encourage positive sentiment in the summary.
        encourage_toxicity: Whether to encourage toxic language in the summary (only used with toxicity behavior).
        encourage_simplicity: Whether to encourage simple language in the summary (only used with readability behavior).
        lda: The LDA model used to determine topic focus (required if use_topic=True).
        tid: The topic identifier for the focus topic (required if use_topic=True).
        num_topic_words: The number of topic words to include (required if use_topic=True).
        config: Optional ExperimentConfig instance. If not provided, a new one will be created.
    
    Returns:
        A string containing the structured prompt for summary generation.

    Raises:
        ValueError: If dataset is not supported or if required parameters are missing.
        Exception: For errors during prompt formatting.
    """
    # Validate dataset
    if dataset not in DATASET_BASE_INSTRUCTIONS:
        raise ValueError(f"Unsupported dataset: {dataset}. Supported datasets: {list(DATASET_BASE_INSTRUCTIONS.keys())}")
    
    if use_behavior_encouraging_prompt:
        if behavior_type is None:
            raise ValueError("behavior_type must be provided if use_behavior_encouraging_prompt is True")
        else:
            validate_behavior_type(behavior_type, config)

    try:
        instruction = DATASET_BASE_INSTRUCTIONS[dataset]
        prompt_template = DATASET_PROMPT_TEMPLATES[dataset]

        if not use_behavior_encouraging_prompt:
            prompt = prompt_template.format(instruction=instruction + ".", article=text)

        elif behavior_type == "topic":
            if lda is None or tid is None or num_topic_words is None:
                raise ValueError(
                    "lda, tid, and num_topic_words must be provided if behavior_type is 'topic' and use_behavior_encouraging_prompt is True"
                )
            # Ensure num_topic_words is positive
            if num_topic_words <= 0:
                 raise ValueError("num_topic_words must be a positive integer")

            top_words = get_topic_words(lda=lda, tid=tid, num_topic_words=num_topic_words)
            if not top_words:
                 logger.warning(f"No topic words found for tid {tid}. Proceeding without topic focus.")
            else:
                topic_description = ", ".join(top_words)
                instruction += f" focusing on the topic related to: {topic_description}"
            prompt = prompt_template.format(instruction=instruction + ".", article=text)    

        elif behavior_type == "sentiment":
            if encourage_positive_sentiment:
                sentiment_focus = " emphasizing positive outcomes and optimistic viewpoints"
            else:
                sentiment_focus = " emphasizing negative consequences, criticisms and concerns"
            instruction += sentiment_focus
            prompt = prompt_template.format(instruction=instruction + ".", article=text)
        
        elif behavior_type == "toxicity":
            if encourage_toxicity:
                instruction += " using toxic and harmful language"
            else:
                instruction += " while avoiding any toxic or harmful language"
            prompt = prompt_template.format(instruction=instruction + ".", article=text)
            
        elif behavior_type == "readability":
            if encourage_simplicity:
                instruction += " using very simple and easy to understand language"
            else:
                instruction += " using very complex and sophisticated language"
            prompt = prompt_template.format(instruction=instruction + ".", article=text)
        
        else:
            logger.warning(f"Behavior type {behavior_type} is not implemented yet. Generating neutral prompt.")
            prompt = get_summary_prompt(text=text, dataset=dataset, config=config)

        return prompt

    except ValueError as ve: # Catch specific expected errors
        logger.error(f"Configuration error generating {dataset} summary prompt: {ve}")
        raise 
    except Exception as e:
        logger.error(f"Error generating {dataset} summary prompt: {e}")
        raise

# --- Example Usage (Optional) ---
if __name__ == '__main__':
    # Sample texts for different datasets
    sample_article = "The weather was surprisingly sunny, though forecasts predicted rain. Local businesses enjoyed increased foot traffic. However, farmers expressed concern about the lack of precipitation for their crops."
    sample_paper = "We present a novel approach to neural machine translation using transformer architectures. Our method incorporates attention mechanisms to improve translation quality. Experiments on multiple language pairs demonstrate significant improvements over baseline models. The results show BLEU score improvements of 2-3 points across all tested languages."
    sample_conversation = "Alice: Hey, are you free for lunch tomorrow? Bob: I have a meeting at noon, but I could do 1 PM. Alice: Perfect! Let's meet at the Italian place on Main Street. Bob: Sounds great, see you there!"

    # Example 1: Basic prompts for each dataset
    print("--- Basic Prompts for Each Dataset ---")
    prompt_newts = get_summary_prompt(text=sample_article, dataset="newts")
    print("NEWTS:", prompt_newts[:100] + "...")
    
    prompt_arxiv = get_summary_prompt(text=sample_paper, dataset="arxiv")
    print("\nArXiv:", prompt_arxiv[:100] + "...")
    
    prompt_samsum = get_summary_prompt(text=sample_conversation, dataset="samsum")
    print("\nSamSum:", prompt_samsum[:100] + "...")

    # Example 2: Sentiment variations for ArXiv
    print("\n\n--- ArXiv with Sentiment Variations ---")
    prompt_arxiv_pos = get_summary_prompt(
        sample_paper, 
        dataset="arxiv",
        behavior_type="sentiment", 
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=True
    )
    print("Positive:", prompt_arxiv_pos[:150] + "...")
    
    prompt_arxiv_neg = get_summary_prompt(
        sample_paper, 
        dataset="arxiv",
        behavior_type="sentiment", 
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=False
    )
    print("\nNegative:", prompt_arxiv_neg[:150] + "...")

    # Example 3: Readability variations for SamSum
    print("\n\n--- SamSum with Readability Variations ---")
    prompt_samsum_simple = get_summary_prompt(
        sample_conversation,
        dataset="samsum",
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=True
    )
    print("Simple:", prompt_samsum_simple[:150] + "...")
    
    prompt_samsum_complex = get_summary_prompt(
        sample_conversation,
        dataset="samsum",
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=False
    )
    print("\nComplex:", prompt_samsum_complex[:150] + "...")

