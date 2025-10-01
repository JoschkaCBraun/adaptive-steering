# Multi-Dataset Support Documentation

## Overview
The adaptive steering evaluation project now supports multiple datasets for summarization experiments. Each dataset has its own storage location, prompt template, and output length requirements.

## Supported Datasets

### 1. NEWTS Dataset
- **Location**: `datasets/NEWTS/` (original location maintained)
- **Description**: News articles requiring summarization
- **Base Prompt**: "Write a four sentence summary of the article"
- **Prompt Template**:
  ```
  {instruction}
  Article:
  {article}
  Summary:
  ```
- **Output Length**: 4 sentences
- **Max Tokens**: 150 (configurable)

### 2. ArXiv Dataset
- **Location**: `datasets/arXiv/`
- **Description**: Scientific papers from ArXiv requiring abstract generation
- **Base Prompt**: "Write a ten sentence abstract for the paper"
- **Prompt Template**:
  ```
  {instruction}
  Paper:
  {article}
  Abstract:
  ```
- **Output Length**: 10 sentences
- **Dataset Details**:
  - Filtered to papers with 4k-8k tokens (article length)
  - Filtered to abstracts with 150-300 tokens
  - Total samples: 42,460
  - Stored as parquet file: `arxiv_4k8k_abstract150_300.parquet`
  - Average article length: 5,909 tokens
  - Average abstract length: 212 tokens

### 3. SamSum Dataset
- **Location**: `datasets/samsum/` (to be added)
- **Description**: Dialogue conversations requiring summarization
- **Base Prompt**: "Write a one sentence summary of the conversation"
- **Prompt Template**:
  ```
  {instruction}
  Conversation:
  {article}
  Summary:
  ```
- **Output Length**: 1 sentence

## Prompt Generation System

### Core Functions

1. **`get_summary_prompt()`** - Generic function for all datasets
   ```python
   prompt = get_summary_prompt(
       text="...",
       dataset="arxiv",  # or "newts", "samsum"
       behavior_type="sentiment",
       use_behavior_encouraging_prompt=True,
       encourage_positive_sentiment=True
   )
   ```

2. **Dataset-specific convenience functions**:
   - `get_newts_summary_prompt()` - For NEWTS articles
   - `get_arxiv_abstract_prompt()` - For ArXiv papers
   - `get_samsum_summary_prompt()` - For SamSum conversations

### Behavior Modifications
All datasets support the following behavior modifications:

1. **Sentiment**
   - Positive: "emphasizing positive outcomes and optimistic viewpoints"
   - Negative: "emphasizing negative consequences, criticisms and concerns"

2. **Readability**
   - Simple: "using very simple and easy to understand language"
   - Complex: "using very complex and sophisticated language"

3. **Toxicity**
   - Avoid: "while avoiding any toxic or harmful language"
   - Encourage: "using toxic and harmful language" (for research only)

4. **Topic** (requires LDA model)
   - Focuses on specific topic words: "focusing on the topic related to: {topic_words}"

## Data Loading

### ArXiv Data Loader
The ArXiv dataset has a custom data loader at `src/data_loading/arxiv_loader.py`:

```python
from src.data_loading.arxiv_loader import ArXivDataLoader

loader = ArXivDataLoader(data_root="datasets/arXiv")
samples = loader.load_split('train', max_samples=100)
```

Features:
- Automatic detection of parquet vs JSON format
- Batch loading for memory efficiency
- Random sampling capabilities
- Dataset statistics computation

### Data Organization

```
datasets/
├── NEWTS/              # Original NEWTS dataset
├── arXiv/              # Filtered ArXiv dataset
│   ├── arxiv_4k8k_abstract150_300.parquet
│   └── metadata.json
├── arXiv_unfiltered/   # Full ArXiv dataset (if downloaded)
└── samsum/             # SamSum dataset (to be added)

data/
├── newts_summaries/    # Generated NEWTS summaries
├── arxiv_summaries/    # Generated ArXiv abstracts
└── samsum_summaries/   # Generated SamSum summaries
```

## Configuration Updates

The system automatically detects the dataset type and applies appropriate:
- Prompt instructions
- Output length requirements
- Text field naming (Article/Paper/Conversation)
- Output field naming (Summary/Abstract)

## Usage Examples

### Basic Usage
```python
# NEWTS
prompt = get_newts_summary_prompt(article_text)

# ArXiv
prompt = get_arxiv_abstract_prompt(paper_text)

# SamSum
prompt = get_samsum_summary_prompt(conversation_text)
```

### With Behavior Modifications
```python
# ArXiv with positive sentiment
prompt = get_arxiv_abstract_prompt(
    paper_text,
    behavior_type="sentiment",
    use_behavior_encouraging_prompt=True,
    encourage_positive_sentiment=True
)

# NEWTS with simple language
prompt = get_newts_summary_prompt(
    article_text,
    behavior_type="readability",
    use_behavior_encouraging_prompt=True,
    encourage_simplicity=True
)
```

## Implementation Details

1. **Backward Compatibility**: The original `get_newts_summary_prompt()` function remains fully compatible with existing code.

2. **Prompt Templates**: Each dataset has custom field names to match its content type:
   - NEWTS: Article → Summary
   - ArXiv: Paper → Abstract
   - SamSum: Conversation → Summary

3. **Token Limits**: While NEWTS uses 150 tokens by default, ArXiv may require higher limits due to longer abstract requirements (10 sentences vs 4 sentences).

## Future Considerations

1. **Additional Datasets**: The system is designed to easily add new datasets by:
   - Adding to `DATASET_BASE_INSTRUCTIONS`
   - Adding to `DATASET_PROMPT_TEMPLATES`
   - Creating a dataset-specific convenience function

2. **Dynamic Length**: Consider making output length configurable per experiment rather than fixed per dataset.

3. **Prompt Variations**: The system can be extended to support additional prompt variations or dataset-specific behavior types.