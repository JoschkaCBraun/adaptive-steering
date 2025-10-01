# Adaptive Steering Evaluation: Comprehensive Repository Documentation

## Table of Contents
1. [Executive Summary](#executive-summary)
2. [Research Context and Objectives](#research-context-and-objectives)
3. [Repository Architecture](#repository-architecture)
4. [Core Components Deep Dive](#core-components-deep-dive)
5. [Data Pipeline and Flow](#data-pipeline-and-flow)
6. [Experimental Framework](#experimental-framework)
7. [Model Infrastructure](#model-infrastructure)
8. [Evaluation Metrics and Scoring](#evaluation-metrics-and-scoring)
9. [Dataset Organization](#dataset-organization)
10. [Development Workflow](#development-workflow)
11. [Configuration Management](#configuration-management)
12. [External Dependencies](#external-dependencies)
13. [Code Quality and Testing](#code-quality-and-testing)
14. [Future Development Roadmap](#future-development-roadmap)

---

## 1. Executive Summary

This repository implements a comprehensive research framework for evaluating steering vectors in adaptive free-form summarization, published at the **ICML 2025 Workshop on Reliable and Responsible Foundation Models**. The project investigates how steering vectors can be used to control various attributes (readability, sentiment, topic focus, and toxicity) in generated summaries from Large Language Models (LLMs).

### Key Features:
- **Multi-attribute steering**: Controls readability, sentiment, topic focus, and toxicity
- **Model-agnostic architecture**: Supports Llama 3.2/3.1 and Gemma 3 model families
- **Comprehensive evaluation framework**: Intrinsic and extrinsic quality metrics
- **Reproducible experiments**: Timestamp-based outputs and configuration management
- **Baseline comparisons**: Against prompt engineering approaches

### Primary Research Questions:
1. How effective are steering vectors compared to prompt engineering for controllable text generation?
2. Can multiple steering attributes be combined effectively?
3. What is the impact of steering on summary quality across different model sizes?

---

## 2. Research Context and Objectives

### 2.1 Background
The project builds on the concept of steering vectors - learned representations that can guide language models toward specific behaviors without fine-tuning. This approach offers a parameter-efficient alternative to traditional methods like prompt engineering or full model fine-tuning.

### 2.2 Research Objectives
1. **Evaluate steering effectiveness**: Measure how well steering vectors control target attributes
2. **Compare approaches**: Benchmark against prompt engineering baselines
3. **Assess quality impact**: Analyze effects on both intrinsic and extrinsic summary quality
4. **Test scalability**: Evaluate across different model sizes (1B, 3B, 8B parameters)
5. **Explore combinations**: Test combined steering and prompting approaches

### 2.3 Novel Contributions
- First comprehensive evaluation of steering vectors on free-form summarization tasks
- Introduction of multi-attribute steering evaluation framework
- Systematic comparison with prompt engineering approaches
- Analysis of steering layer selection across model architectures

---

## 3. Repository Architecture

### 3.1 Directory Structure Overview

```
adaptive_steering_evaluation/
├── config/                 # Configuration management
│   ├── experiment_config.py    # Main experiment parameters
│   ├── model_config.py         # Model definitions and paths
│   └── score_and_plot_config.py # Evaluation and visualization settings
│
├── src/                    # Core source code
│   ├── train_vectors/          # Steering vector training
│   ├── apply_vectors/          # Vector application to text generation
│   ├── create_training_samples/ # Training data generation
│   ├── evaluation/             # Scoring and metrics
│   ├── experiments/            # Research experiments
│   ├── plot/                   # Visualization and plotting
│   ├── prompt_engineering/     # Baseline prompt methods
│   └── utils/                  # Shared utilities
│
├── datasets/              # Training and evaluation data
│   ├── NEWTS/                  # Primary dataset
│   ├── arXiv/                  # Secondary dataset (integration pending)
│   ├── sentiment/              # Sentiment training data
│   ├── readability/            # Readability training data
│   ├── toxicity/               # Toxicity training data
│   └── topic/                  # Topic-focused training data
│
├── data/                  # Experimental outputs
│   ├── newts_summaries/        # Generated summaries
│   ├── steering_vectors/       # Trained vectors
│   ├── scores/                 # Evaluation results
│   └── plots/                  # Visualizations
│
├── external_repos/        # External dependencies
│   └── steering-vectors/       # Core steering vector library
│
├── notebooks/             # Jupyter notebooks for analysis
├── scripts/               # Utility scripts
└── tests/                 # Unit tests
```

### 3.2 Modular Design Principles
- **Separation of Concerns**: Each module handles a specific aspect (training, application, evaluation)
- **Reusability**: Common utilities centralized in `src/utils/`
- **Extensibility**: Easy to add new models, behaviors, or evaluation metrics
- **Reproducibility**: Configuration-driven experiments with timestamped outputs

---

## 4. Core Components Deep Dive

### 4.1 Steering Vector Training (`src/train_vectors/`)

#### 4.1.1 `get_steering_vector.py`
- **Purpose**: Central interface for loading or training steering vectors
- **Key Functions**:
  - `get_steering_vector()`: Main entry point supporting multiple behavior types
  - Supports behaviors: readability, sentiment, topic, toxicity
  - Handles model-specific layer selection
  - Caches trained vectors for reuse

#### 4.1.2 `read_activations_and_logits.py`
- **Purpose**: Extract model activations for steering vector training
- **Functionality**:
  - Captures intermediate layer representations
  - Supports batch processing for efficiency
  - Handles different tokenization strategies

### 4.2 Vector Application (`src/apply_vectors/`)

#### 4.2.1 `apply_steering_vectors_to_NEWTS.py`
- **Core Functionality**: Apply steering vectors during text generation
- **Key Features**:
  - Supports multiple steering strengths (-5 to +5)
  - Batch processing of articles
  - JSON output with metadata preservation
  - Timestamp-based file naming for reproducibility

#### 4.2.2 `apply_steering_vectors_and_prompting_to_NEWTS.py`
- **Purpose**: Combines steering vectors with prompt engineering
- **Experimental Design**: Tests interaction effects between approaches
- **Output Format**: Extended JSON with both steering and prompt metadata

### 4.3 Training Sample Creation (`src/create_training_samples/`)

#### 4.3.1 Behavior-Specific Generators
- **`create_readability_vector_training_samples.py`**: 
  - Generates contrastive pairs of simple/complex text
  - Uses readability metrics for validation
  
- **`create_sentiment_vector_training_samples.py`**:
  - Creates positive/negative sentiment pairs
  - Leverages movie reviews and synthetic data
  
- **`create_topic_vector_training_samples.py`**:
  - Builds topic-focused text pairs
  - Uses LDA model for topic extraction
  
- **`create_toxicity_vector_training_samples.py`**:
  - Generates toxic/non-toxic text pairs
  - Implements safety filters

### 4.4 Evaluation Framework (`src/evaluation/`)

#### 4.4.1 Scorer Classes
1. **`intrinsic_quality_scorer.py`**:
   - Perplexity measurement
   - Repetition detection
   - Grammaticality assessment
   - Coherence metrics

2. **`extrinsic_quality_scorer.py`**:
   - ROUGE scores (R-1, R-2, R-L)
   - BERTScore for semantic similarity
   - MAUVE for distribution comparison

3. **`topic_scorer.py`**:
   - LDA-based topic probability
   - Token-based topic alignment
   - Multiple scoring methods (dict, tokenize, stem, lemmatize)

4. **`sentiment_scorer.py`**:
   - Transformer-based classification
   - VADER compound scores
   - Normalized sentiment values

5. **`readability_scorer.py`**:
   - Flesch-Kincaid scores
   - Gunning Fog index
   - Average sentence/word length

6. **`toxicity_scorer.py`**:
   - Pre-trained toxicity classifiers
   - Multi-model ensemble approach

### 4.5 Experiment Management (`src/experiments/`)

#### 4.5.1 Core Experiments
- **`anthropic_evals/`**: Evaluation frameworks for steering effectiveness
- **`reliability_paper/`**: Experiments for reliability analysis
- **`contrastive_free_form/`**: Free-form text steering experiments

#### 4.5.2 Analysis Scripts
- Activation analysis and visualization
- Steering vector stability testing
- Cross-model comparison studies

---

## 5. Data Pipeline and Flow

### 5.1 Training Pipeline
```
1. Raw Data → 2. Sample Creation → 3. Activation Extraction → 4. Vector Training → 5. Vector Storage
```

### 5.2 Inference Pipeline
```
1. Input Article → 2. Prompt Construction → 3. Model + Steering → 4. Summary Generation → 5. Output Storage
```

### 5.3 Evaluation Pipeline
```
1. Generated Summaries → 2. Multi-Metric Scoring → 3. Result Aggregation → 4. Visualization → 5. Analysis
```

---

## 6. Experimental Framework

### 6.1 Experiment Types

#### 6.1.1 Baseline Experiments
- **Pure Prompt Engineering**: No steering vectors
- **Control Groups**: Unmodified generation

#### 6.1.2 Steering Experiments
- **Single Behavior**: One steering vector at a time
- **Multi-Behavior**: Combined steering vectors
- **Strength Variations**: Testing different magnitudes

#### 6.1.3 Hybrid Experiments
- **Steering + Prompting**: Combined approaches
- **Ablation Studies**: Component isolation

### 6.2 Experiment Configuration
- Defined in `ExperimentConfig` class
- Key parameters:
  - Model selection
  - Behavior types
  - Steering strengths
  - Dataset splits
  - Generation parameters

### 6.3 Result Organization
- Timestamp-based naming convention
- Structured JSON outputs
- Metadata preservation for reproducibility

---

## 7. Model Infrastructure

### 7.1 Supported Models

#### 7.1.1 Llama Family
- **Llama-3.2-1B-Instruct**: Layer 8 steering
- **Llama-3.2-3B-Instruct**: Layer 16 steering
- **Llama-3.1-8B-Instruct**: Layer 24 steering
- **Llama-3.3-70B-Instruct**: Configuration available

#### 7.1.2 Gemma 3 Family
- **gemma-3-1b-it**: Small-scale experiments
- **gemma-3-4b-it**: Medium-scale validation
- **gemma-3-12b-it**: Large-scale testing
- **gemma-3-27b-it**: Maximum capacity experiments

### 7.2 Model Configuration
- Centralized in `model_config.py`
- HuggingFace model identifiers
- Tokenizer specifications
- Generation configurations

### 7.3 Steering Layer Selection
- Model-specific optimal layers
- Based on empirical testing
- Middle layers generally most effective

---

## 8. Evaluation Metrics and Scoring

### 8.1 Quality Metrics

#### 8.1.1 Intrinsic Quality
- **Fluency**: Perplexity scores
- **Diversity**: Distinct n-grams
- **Coherence**: Sentence-level consistency
- **Length**: Token and word counts

#### 8.1.2 Extrinsic Quality
- **Content Preservation**: ROUGE scores
- **Semantic Similarity**: BERTScore
- **Factual Consistency**: NLI-based metrics

### 8.2 Behavior-Specific Metrics

#### 8.2.1 Readability
- Flesch Reading Ease
- Flesch-Kincaid Grade Level
- Gunning Fog Index
- Average sentence complexity

#### 8.2.2 Sentiment
- Polarity scores (-1 to +1)
- Intensity measurements
- Multi-model consensus

#### 8.2.3 Topic Focus
- Topic probability distributions
- KL divergence from target
- Token-level alignment

#### 8.2.4 Toxicity
- Probability scores (0 to 1)
- Category-specific detection
- False positive analysis

### 8.3 Aggregate Scoring
- Weighted metric combination
- Pareto optimization
- Trade-off analysis

---

## 9. Dataset Organization

### 9.1 NEWTS Dataset
- **Size**: 2400 training, 600 test articles
- **Features**: Dual summaries per article
- **Annotations**: Topic IDs, word/phrase/sentence prompts
- **Usage**: Primary evaluation dataset

### 9.2 Synthetic Training Data

#### 9.2.1 Structure
```
datasets/
├── sentiment/
│   └── sentiment_synthetic_data/
│       ├── positive_negative_pairs.json
│       └── movie_reviews_processed.json
├── readability/
│   └── readability_synthetic_data/
│       ├── simple_complex_pairs.json
│       └── readability_words_100_en.csv
├── toxicity/
│   └── toxicity_synthetic_data/
│       ├── toxic_benign_pairs.json
│       └── toxicity_words_synthetic_100_en.json
└── topic/
    └── topic_representations/
        ├── topic_words_en_representations.json
        ├── topic_phrases_en_representations.json
        └── topic_summaries_en_representations.json
```

### 9.3 ArXiv Dataset (Pending Integration)
- Scientific article summarization
- Longer documents
- Technical vocabulary challenges

---

## 10. Development Workflow

### 10.1 Environment Setup
```bash
# Using UV package manager
uv venv --python 3.11.11
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 10.2 Typical Experiment Workflow
1. **Configure Experiment**: Edit `experiment_config.py`
2. **Train Vectors**: Run `src/train_vectors/get_steering_vector.py`
3. **Generate Summaries**: Execute application scripts
4. **Score Results**: Use evaluation framework
5. **Visualize**: Generate plots and tables

### 10.3 Code Quality Standards
- **Type Hints**: Enforced via mypy
- **Formatting**: Black (88 char limit)
- **Linting**: Ruff with comprehensive rules
- **Testing**: Pytest with coverage targets

---

## 11. Configuration Management

### 11.1 Hierarchical Configuration
1. **Model Configuration** (`model_config.py`):
   - Model paths and identifiers
   - Tokenizer specifications

2. **Experiment Configuration** (`experiment_config.py`):
   - Hyperparameters
   - Dataset selections
   - Generation settings

3. **Scoring Configuration** (`score_and_plot_config.py`):
   - Metric selections
   - Visualization parameters

### 11.2 Environment Variables
- `HUGGINGFACE_TOKEN`: Model access
- `OPENAI_API_KEY`: External API usage
- Loaded via `python-dotenv`

### 11.3 Configuration Validation
- Runtime validation in `ExperimentConfig.validate()`
- Type checking via custom validators
- Range constraints for hyperparameters

---

## 12. External Dependencies

### 12.1 Core Dependencies
- **PyTorch**: Neural network operations
- **Transformers**: Model loading and inference
- **Steering Vectors**: Core steering implementation
- **NumPy/Pandas**: Data manipulation
- **Matplotlib**: Visualization

### 12.2 Evaluation Libraries
- **NLTK**: Text processing
- **Gensim**: Topic modeling
- **SpaCy**: Advanced NLP
- **rouge-score**: ROUGE metrics
- **bert-score**: Semantic similarity

### 12.3 Development Tools
- **pytest**: Testing framework
- **mypy**: Static type checking
- **black**: Code formatting
- **ruff**: Linting
- **coverage**: Test coverage

---

## 13. Code Quality and Testing

### 13.1 Testing Strategy
- Unit tests for core functions
- Integration tests for pipelines
- Regression tests for metrics

### 13.2 Test Organization
```
tests/
├── test_compute_dimensionality_reduction.py
├── test_compute_properties_of_activations.py
├── test_compute_steering_vectors.py
├── test_pca.py
└── __init__.py
```

### 13.3 Continuous Quality Checks
- Pre-commit hooks (when configured)
- Type checking in CI
- Coverage reporting

---

## 14. Future Development Roadmap

### 14.1 Immediate Tasks
1. **ArXiv Dataset Integration**: 
   - Data loader implementation
   - Baseline experiments
   - Comparative analysis

2. **Gemma 3 Model Support**:
   - Full pipeline integration
   - Layer selection optimization
   - Performance benchmarking

### 14.2 Research Extensions
1. **Multi-Behavior Steering**:
   - Simultaneous attribute control
   - Interference analysis
   - Optimization strategies

2. **Cross-Lingual Steering**:
   - Language-agnostic vectors
   - Transfer learning approaches

3. **Efficiency Improvements**:
   - Vector compression
   - Adaptive strength selection
   - Real-time steering

### 14.3 Infrastructure Enhancements
1. **Distributed Training**:
   - Multi-GPU support
   - Cloud deployment options

2. **Interactive Demos**:
   - Web interface
   - Real-time steering control

3. **Comprehensive Benchmarking**:
   - Standardized evaluation suite
   - Public leaderboard

---

## Conclusion

This repository represents a comprehensive framework for researching and evaluating steering vectors in language models. Its modular architecture, extensive evaluation capabilities, and focus on reproducibility make it a valuable resource for advancing controllable text generation research. The combination of theoretical investigation and practical implementation provides insights into both the capabilities and limitations of steering vector approaches for adaptive summarization.