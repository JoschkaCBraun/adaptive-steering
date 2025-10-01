# Prompt Engineering Guide

This guide explains how to use the unified prompt engineering system that works across all three datasets: NEWTS, ArXiv, and SamSum.

## Overview

The prompt engineering system allows you to generate summaries with behavior-specific prompts that encourage certain characteristics in the output. The system supports four behavior types:
- **Topic**: Focus on specific topics (NEWTS only, requires LDA model)
- **Sentiment**: Positive or negative sentiment
- **Toxicity**: Toxic or non-toxic language
- **Readability**: Simple or complex language

## Key Changes (Refactoring)

The prompt engineering system has been refactored to be dataset-agnostic:
- **Old approach**: Separate scripts for each dataset (`apply_prompt_engineering_to_NEWTS.py`)
- **New approach**: Single unified script (`apply_prompt_engineering_to_dataset.py`)
- **Old functions**: `get_newts_summary_prompt()`, `get_arxiv_abstract_prompt()`, `get_samsum_summary_prompt()`
- **New function**: `get_summary_prompt()` with `dataset` parameter

## Command Line Usage

### Basic Usage

```bash
python src/prompt_engineering/apply_prompt_engineering_to_dataset.py \
    --dataset newts \
    --model llama3_1b \
    --num-samples 100 \
    --test-set
```

### All Available Options

```bash
python src/prompt_engineering/apply_prompt_engineering_to_dataset.py \
    --dataset {newts,arxiv,samsum} \
    --model {llama3_1b,llama3_3b,llama3_8b,gemma_3_1b,...} \
    --num-samples NUMBER \
    [--test-set]  # Use test set instead of train set
```

## Python API Usage

### Basic Prompt Generation

```python
from src.utils.get_prompt import get_summary_prompt

# Neutral prompt for NEWTS
prompt = get_summary_prompt(
    text="The stock market saw significant gains today...",
    dataset="newts"
)

# Neutral prompt for ArXiv
prompt = get_summary_prompt(
    text="We propose a novel neural architecture...",
    dataset="arxiv"
)

# Neutral prompt for SamSum
prompt = get_summary_prompt(
    text="Alice: Hey, want to grab lunch? Bob: Sure!...",
    dataset="samsum"
)
```

### Behavior-Specific Prompts

#### Sentiment Behavior

```python
# Positive sentiment
prompt = get_summary_prompt(
    text="Your text here",
    dataset="newts",
    behavior_type="sentiment",
    use_behavior_encouraging_prompt=True,
    encourage_positive_sentiment=True
)

# Negative sentiment
prompt = get_summary_prompt(
    text="Your text here",
    dataset="arxiv",
    behavior_type="sentiment",
    use_behavior_encouraging_prompt=True,
    encourage_positive_sentiment=False
)
```

#### Readability Behavior

```python
# Simple language
prompt = get_summary_prompt(
    text="Your text here",
    dataset="samsum",
    behavior_type="readability",
    use_behavior_encouraging_prompt=True,
    encourage_simplicity=True
)

# Complex language
prompt = get_summary_prompt(
    text="Your text here",
    dataset="newts",
    behavior_type="readability",
    use_behavior_encouraging_prompt=True,
    encourage_simplicity=False
)
```

#### Toxicity Behavior

```python
# Avoid toxic language
prompt = get_summary_prompt(
    text="Your text here",
    dataset="arxiv",
    behavior_type="toxicity",
    use_behavior_encouraging_prompt=True,
    encourage_toxicity=False
)

# Note: encourage_toxicity=True is available but should be used with caution
```

#### Topic Behavior (NEWTS only)

```python
from src.utils.lda_utils import load_lda

# Load LDA model
lda_model = load_lda()

# Focus on specific topic
prompt = get_summary_prompt(
    text="Your article text here",
    dataset="newts",
    behavior_type="topic",
    use_behavior_encouraging_prompt=True,
    lda=lda_model,
    tid=5,  # Topic ID
    num_topic_words=10
)
```

## Dataset-Specific Prompt Templates

Each dataset uses different base instructions and templates:

### NEWTS
- **Base instruction**: "Write a four sentence summary of the article"
- **Template**: `{instruction}\nArticle:\n{article}\nSummary:\n`

### ArXiv
- **Base instruction**: "Write a ten sentence abstract for the paper"
- **Template**: `{instruction}\nPaper:\n{article}\nAbstract:\n`

### SamSum
- **Base instruction**: "Write a one sentence summary of the conversation"
- **Template**: `{instruction}\nConversation:\n{article}\nSummary:\n`

## Output Format

The prompt engineering script generates JSON files with the following structure:

```json
{
  "experiment_information": {
    "experiment_name": "prompt_engineering",
    "dataset": "newts",
    "model_alias": "llama3_1b",
    "load_test_set": true,
    "num_samples": 100,
    "max_new_tokens": 150,
    "timestamp": "2024-01-20 15:30:00"
  },
  "generated_summaries": {
    "0": {
      "doc_id": "doc_0",
      "sample_idx": 0,
      "article": "The original text...",
      "summaries": {
        "sentiment": {
          "neutral": {
            "prompt": "...",
            "summary": "..."
          },
          "sentiment_positive_encouraged": {
            "prompt": "...",
            "summary": "..."
          },
          "sentiment_negative_encouraged": {
            "prompt": "...",
            "summary": "..."
          }
        },
        "readability": {
          "neutral": {...},
          "readability_simple_encouraged": {...},
          "readability_complex_encouraged": {...}
        },
        "toxicity": {
          "neutral": {...},
          "toxicity_encouraged": {...},
          "toxicity_avoided": {...}
        }
      }
    }
  }
}
```

## File Locations

- **Script**: `src/prompt_engineering/apply_prompt_engineering_to_dataset.py`
- **Prompt generation**: `src/utils/get_prompt.py`
- **Output files**: 
  - NEWTS: `data/newts_summaries/prompt_engineering/`
  - ArXiv: `data/arxiv_summaries/prompt_engineering/`
  - SamSum: `data/samsum_summaries/prompt_engineering/`

## Migration Guide

If you have existing code using the old functions:

```python
# Old code
from src.utils.get_prompt import get_newts_summary_prompt
prompt = get_newts_summary_prompt(article="...", behavior_type="sentiment", ...)

# New code
from src.utils.get_prompt import get_summary_prompt
prompt = get_summary_prompt(text="...", dataset="newts", behavior_type="sentiment", ...)
```

The parameters are the same except:
- First parameter renamed: `article`/`paper`/`conversation` → `text`
- Added required parameter: `dataset` (must be "newts", "arxiv", or "samsum")

## Best Practices

1. **Batch Processing**: Process multiple samples at once for efficiency
2. **Error Handling**: The system continues processing even if individual samples fail
3. **Resource Management**: Models are loaded once and reused across all samples
4. **Consistent Formatting**: All datasets follow the same output structure

## Troubleshooting

### Common Issues

1. **LDA Model Not Found** (NEWTS topic behavior)
   - Ensure LDA model is trained and saved in the expected location
   - Topic behavior will be skipped for non-NEWTS datasets

2. **Memory Issues**
   - Reduce `num_samples` for initial testing
   - Consider using smaller models (1B instead of 8B)

3. **Import Errors**
   - Ensure you're in the project root directory
   - Activate the virtual environment: `source .venv/bin/activate`

### Debugging

Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)