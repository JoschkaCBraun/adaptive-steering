# Project: Adaptive Steering Evaluation

## Project Overview
This research project evaluates steering vectors for adaptive free-form summarization for WI-IAT 

## Research Paper
Our work "Beyond Multiple Choice: Evaluating Steering Vectors for Adaptive Free-Form Summarization" is documented in `ai_docs/beyond_multiple_choice_paper.md`. We are working on improving this paper by running additional experiments to strengthen our findings and address reviewer feedback. 

## Development Environment
- Machine: MacBook Pro M2 with 64GB RAM
- Python: 3.11.11 (required by project dependencies)
- Package Manager: UV (migration from Poetry complete)
- Models Run: Locally only (no GPU cluster/SLURM)

## Model Configuration
- Primary models: Llama-3.2-1B, Llama-3.2-3B, Llama-3.1-8B
- Gemma 3 family: 1B, 4B, 12B, 27B variants (fully integrated)
- Qwen3 family: 0.6B, 1.7B, 4B, 8B, 14B, 32B
- Large models: Llama 3.3 70B
- Model configs: See `config/model_config.py`

## Datasets
- **NEWTS**: 3,000 samples (2,400 train, 600 test) - news articles
- **SamSum**: 16,369 samples (14,732 train, 818 validation, 819 test) - dialogues
  - Filtered version: 150-300 dialogue tokens, ≥30 summary tokens
- **ArXiv**: 18,255 samples (6,085 each for train/validation/test) - scientific papers
  - Filtered version: 4k-5k article tokens, 200-300 abstract tokens
- Synthetic data for steering vectors in `datasets/`
- Data loaders: `src/data_loading/` (ArXivDataLoader, SamSumDataLoader)
- Dataset documentation: `newts_samsum_arxiv_dataset_documentation.md`

## Research Focus
- Steering behaviors: Readability, Sentiment, Topic, Toxicity
- Evaluation: Intrinsic quality, Extrinsic quality, Topic alignment, Sentiment, Toxicity, Readability
- Baseline: Prompt engineering comparison

## Code Standards
- Follow existing project structure and patterns
- Reuse existing utilities and functions where sensible
- Fast iteration over extensive testing
- Output format: JSON for results (existing pattern)
- File naming: Follow existing timestamp-based naming conventions
- Use unified dataset-agnostic functions (e.g., `get_summary_prompt()` with dataset parameter)
- Prefer single implementation over dataset-specific duplicates

## Experiment Workflow
1. Train steering vectors using existing scripts in `src/train_vectors/`
2. Apply vectors to NEWTS summaries via `src/apply_vectors/`
3. Evaluate using scripts in `src/evaluation/`
4. Plot results using `src/plot/`

## Key Scripts and APIs

### Baseline Generation
- **Vanilla/Baseline Summaries**: `src/generate_vanilla_summaries.py`
  - Generates pure baseline summaries without steering or prompt engineering
  - Supports all models including Gemma 3 family
  - Usage: `python src/generate_vanilla_summaries.py --dataset newts --model gemma_3_1b --num-articles 5 --test-set`
  - Output: JSON files in `data/{dataset}_summaries/vanilla_baseline/`

### Prompt Engineering
- **Unified Script**: `src/prompt_engineering/apply_prompt_engineering_to_dataset.py`
  - Generates summaries with behavior-encouraging prompts for all datasets (NEWTS, ArXiv, SamSum)
  - Also generates neutral summaries for each sample
  - Covers all behavior types: topic, sentiment, toxicity, readability
  - Usage: `python src/prompt_engineering/apply_prompt_engineering_to_dataset.py --dataset arxiv --model llama3_1b --num-samples 100 --test-set`

### Core APIs
- **Prompt Generation**: `get_summary_prompt(text, dataset, behavior_type=None, ...)`
  - Unified function for all datasets
  - Parameters:
    - `text`: The content to summarize
    - `dataset`: "newts", "arxiv", or "samsum"
    - `behavior_type`: "topic", "sentiment", "toxicity", "readability" (optional)
    - Additional behavior-specific parameters

### Documentation
- **Prompt Engineering Guide**: `docs/prompt_engineering_guide.md`
- **Migration Guide**: `docs/refactoring_migration_guide.md`

## Data Analysis Scripts
- **Dataset Statistics**: `src/analyze_all_datasets.py` - Comprehensive dataset analysis
- **Token Distribution**: `src/analyze_token_distribution.py` - Token length analysis
- **Dataset Filtering**: 
  - `src/filter_arxiv_4k5k_200300.py` - ArXiv dataset filtering
  - `src/filter_samsum_dataset.py` - SamSum dataset filtering
- **Dataset Conversion**: `src/convert_samsum_to_parquet.py` - Efficient format conversion

## Key Implementation Notes
- Steering applied at: Layer 8 (1B), Layer 16 (3B), Layer 24 (8B)
- Summary length: 150 tokens max
- Default sample size: 250 articles for experiments
- Steering strength range: Typically -2 to +2

## Git Workflow
- Regular commits and pushes to keep repository synchronized
- No co-author mentions in commits
- Repository: https://github.com/JoschkaCBraun

## Completed Tasks
- ✓ Integrated ArXiv Summarization dataset with custom loader
- ✓ Integrated SamSum dataset with custom loader  
- ✓ Added full Gemma 3 model family support (1B, 4B, 12B, 27B)
- ✓ Added Qwen3 model family support
- ✓ Migrated from Poetry to UV package management
- ✓ Created comprehensive dataset analysis and filtering tools
- ✓ Refactored prompt engineering to unified dataset-agnostic implementation
- ✓ Updated all code to use unified `get_summary_prompt()` function

## Current Focus
- Running experiments across all three datasets (NEWTS, SamSum, ArXiv)
- Evaluating steering vector effectiveness on different text types
- Strengthening findings for WI-IAT paper submission