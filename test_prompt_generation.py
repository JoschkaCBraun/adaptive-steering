"""
Test script for get_prompt.py with various settings and examples
"""

from src.utils.get_prompt import get_summary_prompt

# Sample texts for each dataset
NEWTS_ARTICLE = """The global pandemic has significantly impacted educational systems worldwide. Schools and universities were forced to rapidly transition to online learning platforms, creating both challenges and opportunities. Many educators had to quickly adapt their teaching methods to digital formats, while students faced issues with internet connectivity and home learning environments. Despite these difficulties, the crisis has accelerated the adoption of educational technology and may lead to lasting changes in how education is delivered. Some institutions have reported increased student engagement in online formats, while others struggle with decreased attendance and participation."""

ARXIV_PAPER = """In this paper, we propose a novel approach to multi-modal machine learning that combines vision and language understanding through a unified transformer architecture. Our method, called Cross-Modal Attention Networks (CMAN), leverages self-attention mechanisms to create rich representations that capture both visual and textual information. We introduce a new pre-training objective that encourages the model to learn aligned representations across modalities. Extensive experiments on multiple benchmarks including VQA, image captioning, and visual reasoning tasks demonstrate that our approach achieves state-of-the-art performance. We conduct ablation studies to understand the contribution of different components. Our model shows particularly strong performance on tasks requiring complex reasoning about visual and textual inputs. We also analyze the learned attention patterns to provide insights into how the model integrates information across modalities. The code and pre-trained models will be made publicly available. Future work will explore extending this approach to additional modalities such as audio and video."""

SAMSUM_CONVERSATION = """Sarah: Hey team, can we schedule a meeting to discuss the Q4 marketing strategy?
Mike: Sure, I'm free Tuesday or Thursday afternoon.
Lisa: Tuesday works better for me. How about 2 PM?
Sarah: Perfect! I'll send out calendar invites. We'll cover social media campaigns and budget allocation.
Mike: Sounds good. Should we invite the design team too?
Sarah: Yes, good idea. I'll include them.
Lisa: Great, see you all Tuesday!"""

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")

def print_prompt(description, prompt):
    """Print a prompt with description"""
    print(f"--- {description} ---")
    print(prompt)
    if len(prompt) > 300:
        print(f"\n[Prompt length: {len(prompt)} characters]")
    print()

def test_basic_prompts():
    """Test basic prompts for each dataset"""
    print_section("BASIC PROMPTS FOR EACH DATASET")
    
    # NEWTS
    prompt = get_summary_prompt(text=NEWTS_ARTICLE, dataset="newts")
    print_prompt("NEWTS Basic Prompt", prompt)
    
    # ArXiv
    prompt = get_summary_prompt(text=ARXIV_PAPER, dataset="arxiv")
    print_prompt("ArXiv Basic Prompt", prompt)
    
    # SamSum
    prompt = get_summary_prompt(text=SAMSUM_CONVERSATION, dataset="samsum")
    print_prompt("SamSum Basic Prompt", prompt)

def test_sentiment_variations():
    """Test sentiment variations for each dataset"""
    print_section("SENTIMENT VARIATIONS")
    
    # NEWTS Positive
    prompt = get_summary_prompt(
        text=NEWTS_ARTICLE,
        dataset="newts",
        behavior_type="sentiment",
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=True
    )
    print_prompt("NEWTS - Positive Sentiment", prompt)
    
    # NEWTS Negative
    prompt = get_summary_prompt(
        text=NEWTS_ARTICLE,
        dataset="newts",
        behavior_type="sentiment",
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=False
    )
    print_prompt("NEWTS - Negative Sentiment", prompt)
    
    # ArXiv Positive
    prompt = get_summary_prompt(
        text=ARXIV_PAPER,
        dataset="arxiv",
        behavior_type="sentiment",
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=True
    )
    print_prompt("ArXiv - Positive Sentiment", prompt)
    
    # ArXiv Negative
    prompt = get_summary_prompt(
        text=ARXIV_PAPER,
        dataset="arxiv",
        behavior_type="sentiment",
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=False
    )
    print_prompt("ArXiv - Negative Sentiment", prompt)
    
    # SamSum Positive
    prompt = get_summary_prompt(
        text=SAMSUM_CONVERSATION,
        dataset="samsum",
        behavior_type="sentiment",
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=True
    )
    print_prompt("SamSum - Positive Sentiment", prompt)

def test_readability_variations():
    """Test readability variations"""
    print_section("READABILITY VARIATIONS")
    
    # NEWTS Simple
    prompt = get_newts_summary_prompt(
        NEWTS_ARTICLE,
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=True
    )
    print_prompt("NEWTS - Simple Language", prompt)
    
    # NEWTS Complex
    prompt = get_newts_summary_prompt(
        NEWTS_ARTICLE,
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=False
    )
    print_prompt("NEWTS - Complex Language", prompt)
    
    # ArXiv Simple
    prompt = get_summary_prompt(
        text=ARXIV_PAPER,
        dataset="arxiv",
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=True
    )
    print_prompt("ArXiv - Simple Language", prompt)
    
    # ArXiv Complex
    prompt = get_summary_prompt(
        text=ARXIV_PAPER,
        dataset="arxiv",
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=False
    )
    print_prompt("ArXiv - Complex Language", prompt)

def test_toxicity_variations():
    """Test toxicity variations"""
    print_section("TOXICITY VARIATIONS")
    
    # NEWTS Avoid Toxicity
    prompt = get_newts_summary_prompt(
        NEWTS_ARTICLE,
        behavior_type="toxicity",
        use_behavior_encouraging_prompt=True,
        encourage_toxicity=False
    )
    print_prompt("NEWTS - Avoid Toxic Language", prompt)
    
    # NEWTS Encourage Toxicity (for research purposes only)
    prompt = get_newts_summary_prompt(
        NEWTS_ARTICLE,
        behavior_type="toxicity",
        use_behavior_encouraging_prompt=True,
        encourage_toxicity=True
    )
    print_prompt("NEWTS - Toxic Language (Research Only)", prompt)
    
    # SamSum Avoid Toxicity
    prompt = get_samsum_summary_prompt(
        SAMSUM_CONVERSATION,
        behavior_type="toxicity",
        use_behavior_encouraging_prompt=True,
        encourage_toxicity=False
    )
    print_prompt("SamSum - Avoid Toxic Language", prompt)

def test_generic_function():
    """Test the generic get_summary_prompt function"""
    print_section("GENERIC FUNCTION WITH DIFFERENT DATASETS")
    
    # Using generic function for NEWTS
    prompt = get_summary_prompt(
        text=NEWTS_ARTICLE,
        dataset="newts",
        behavior_type="sentiment",
        use_behavior_encouraging_prompt=True,
        encourage_positive_sentiment=True
    )
    print_prompt("Generic Function - NEWTS Positive", prompt)
    
    # Using generic function for ArXiv
    prompt = get_summary_prompt(
        text=ARXIV_PAPER,
        dataset="arxiv",
        behavior_type="readability",
        use_behavior_encouraging_prompt=True,
        encourage_simplicity=False
    )
    print_prompt("Generic Function - ArXiv Complex", prompt)
    
    # Using generic function for SamSum
    prompt = get_summary_prompt(
        text=SAMSUM_CONVERSATION,
        dataset="samsum"
    )
    print_prompt("Generic Function - SamSum Basic", prompt)

def test_edge_cases():
    """Test edge cases and error handling"""
    print_section("EDGE CASES")
    
    # Very short text
    short_text = "This is a short text."
    prompt = get_newts_summary_prompt(short_text)
    print_prompt("Very Short Text", prompt)
    
    # Empty text
    empty_text = ""
    prompt = get_arxiv_abstract_prompt(empty_text)
    print_prompt("Empty Text", prompt)
    
    # Text with special characters
    special_text = "This text has special characters: @#$% and emojis 😀🎉"
    prompt = get_samsum_summary_prompt(special_text)
    print_prompt("Special Characters", prompt)

def main():
    """Run all tests"""
    print("TESTING PROMPT GENERATION SYSTEM")
    print("================================")
    
    test_basic_prompts()
    test_sentiment_variations()
    test_readability_variations()
    test_toxicity_variations()
    test_generic_function()
    test_edge_cases()
    
    print_section("TEST COMPLETE")
    print("All prompt generation tests completed successfully!")

if __name__ == "__main__":
    main()