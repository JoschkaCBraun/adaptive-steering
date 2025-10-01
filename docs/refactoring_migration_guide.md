# Refactoring Migration Guide

This guide helps you migrate from the old dataset-specific functions to the new unified API.

## Summary of Changes

### 1. Prompt Generation Functions

| Old Function | New Function | Changes |
|-------------|--------------|---------|
| `get_newts_summary_prompt(article, ...)` | `get_summary_prompt(text, dataset="newts", ...)` | - `article` → `text`<br>- Add `dataset="newts"` |
| `get_arxiv_abstract_prompt(paper, ...)` | `get_summary_prompt(text, dataset="arxiv", ...)` | - `paper` → `text`<br>- Add `dataset="arxiv"` |
| `get_samsum_summary_prompt(conversation, ...)` | `get_summary_prompt(text, dataset="samsum", ...)` | - `conversation` → `text`<br>- Add `dataset="samsum"` |

### 2. Prompt Engineering Scripts

| Old Script | New Script | Changes |
|-----------|------------|---------|
| `apply_prompt_engineering_to_NEWTS.py` | `apply_prompt_engineering_to_dataset.py` | Add `--dataset newts` parameter |
| (didn't exist for ArXiv) | `apply_prompt_engineering_to_dataset.py` | Use `--dataset arxiv` |
| (didn't exist for SamSum) | `apply_prompt_engineering_to_dataset.py` | Use `--dataset samsum` |

### 3. Import Changes

```python
# Old imports
from src.utils.get_prompt import get_newts_summary_prompt, get_arxiv_abstract_prompt, get_samsum_summary_prompt
from src.prompt_engineering.apply_prompt_engineering_to_NEWTS import generate_newts_summaries

# New imports
from src.utils.get_prompt import get_summary_prompt
from src.prompt_engineering.apply_prompt_engineering_to_dataset import generate_dataset_summaries
```

## Code Migration Examples

### Example 1: Basic Prompt Generation

```python
# OLD CODE
from src.utils.get_prompt import get_newts_summary_prompt
prompt = get_newts_summary_prompt(article="The economy showed signs of recovery...")

# NEW CODE
from src.utils.get_prompt import get_summary_prompt
prompt = get_summary_prompt(text="The economy showed signs of recovery...", dataset="newts")
```

### Example 2: Sentiment Prompts

```python
# OLD CODE
prompt = get_arxiv_abstract_prompt(
    paper="We propose a novel approach...",
    behavior_type="sentiment",
    use_behavior_encouraging_prompt=True,
    encourage_positive_sentiment=True
)

# NEW CODE
prompt = get_summary_prompt(
    text="We propose a novel approach...",
    dataset="arxiv",
    behavior_type="sentiment",
    use_behavior_encouraging_prompt=True,
    encourage_positive_sentiment=True
)
```

### Example 3: Topic-Focused Prompts (NEWTS)

```python
# OLD CODE
prompt = get_newts_summary_prompt(
    article=article_text,
    behavior_type="topic",
    use_behavior_encouraging_prompt=True,
    lda=lda_model,
    tid=topic_id,
    num_topic_words=10
)

# NEW CODE
prompt = get_summary_prompt(
    text=article_text,
    dataset="newts",
    behavior_type="topic",
    use_behavior_encouraging_prompt=True,
    lda=lda_model,
    tid=topic_id,
    num_topic_words=10
)
```

### Example 4: Using the Prompt Engineering Script

```python
# OLD CODE
from src.prompt_engineering.apply_prompt_engineering_to_NEWTS import generate_newts_summaries

results = generate_newts_summaries(
    config=config,
    model_alias="llama3_1b",
    load_test_set=True,
    num_articles=100
)

# NEW CODE
from src.prompt_engineering.apply_prompt_engineering_to_dataset import generate_dataset_summaries

results = generate_dataset_summaries(
    dataset="newts",  # NEW: specify dataset
    config=config,
    model_alias="llama3_1b",
    load_test_set=True,
    num_samples=100  # RENAMED: num_articles → num_samples
)
```

## Command Line Migration

### Old Commands

```bash
# NEWTS only
python src/prompt_engineering/apply_prompt_engineering_to_NEWTS.py
```

### New Commands

```bash
# NEWTS
python src/prompt_engineering/apply_prompt_engineering_to_dataset.py --dataset newts --model llama3_1b --num-samples 100

# ArXiv (now supported!)
python src/prompt_engineering/apply_prompt_engineering_to_dataset.py --dataset arxiv --model llama3_1b --num-samples 100

# SamSum (now supported!)
python src/prompt_engineering/apply_prompt_engineering_to_dataset.py --dataset samsum --model llama3_1b --num-samples 100
```

## Benefits of the New API

1. **Consistency**: Same function signature for all datasets
2. **Extensibility**: Easy to add new datasets
3. **Maintainability**: Single implementation to maintain
4. **Feature Parity**: All datasets now support all behavior types

## Deprecation Warnings

The old functions still exist but will show deprecation warnings:

```
DeprecationWarning: get_newts_summary_prompt is deprecated. 
Use get_summary_prompt(text=article, dataset='newts', ...) instead.
```

## Quick Reference Card

```python
# Universal prompt generation
from src.utils.get_prompt import get_summary_prompt

# Basic usage
prompt = get_summary_prompt(text="...", dataset="newts|arxiv|samsum")

# With behavior
prompt = get_summary_prompt(
    text="...",
    dataset="newts|arxiv|samsum",
    behavior_type="sentiment|toxicity|readability|topic",
    use_behavior_encouraging_prompt=True,
    # Additional parameters based on behavior type
)

# Universal prompt engineering script
python src/prompt_engineering/apply_prompt_engineering_to_dataset.py \
    --dataset {newts,arxiv,samsum} \
    --model MODEL_NAME \
    --num-samples N \
    [--test-set]
```

## Need Help?

If you encounter any issues during migration:
1. Check that all imports are updated
2. Ensure the `dataset` parameter is provided
3. Verify parameter names (e.g., `article` → `text`)
4. Review the error messages for specific guidance