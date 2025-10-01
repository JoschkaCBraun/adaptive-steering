# Models Usage Guide

This guide provides practical information for using all supported model families in the adaptive steering evaluation project.

## Supported Models

### Llama Family (Meta)
| Model Alias | Full Name | Parameters | Steering Layer | Context Length |
|------------|-----------|------------|----------------|----------------|
| `llama3_1b` | meta-llama/Llama-3.2-1B-Instruct | 1B | Layer 8 | 128k |
| `llama3_3b` | meta-llama/Llama-3.2-3B-Instruct | 3B | Layer 16 | 128k |
| `llama3_8b` | meta-llama/Meta-Llama-3.1-8B-Instruct | 8B | Layer 24 | 128k |

### Gemma Family (Google)
| Model Alias | Full Name | Parameters | Context Length |
|------------|-----------|------------|----------------|
| `gemma_3_1b` | google/gemma-3-1b-it | 1B | 8,192 |
| `gemma_3_4b` | google/gemma-3-4b-it | 4B | 8,192 |
| `gemma_3_12b` | google/gemma-3-12b-it | 12B | 8,192 |
| `gemma_3_27b` | google/gemma-3-27b-it | 27B | 8,192 |

### Qwen Family (Alibaba)
| Model Alias | Full Name | Parameters |
|------------|-----------|------------|
| `qwen3_0.6b` | Qwen/Qwen3-0.6B | 0.6B |
| `qwen3_1.7b` | Qwen/Qwen3-1.7B | 1.7B |
| `qwen3_4b` | Qwen/Qwen3-4B | 4B |
| `qwen3_8b` | Qwen/Qwen3-8B | 8B |
| `qwen3_14b` | Qwen/Qwen3-14B | 14B |
| `qwen3_32b` | Qwen/Qwen3-32B | 32B |

## Quick Start

### 1. Basic Model Loading

```python
from src.utils.load_models_and_tokenizers import load_model_and_tokenizer

# Load any model using its alias
tokenizer, model, device = load_model_and_tokenizer(model_alias='llama3_1b')
```

### 2. Generate Summaries

```bash
# Generate NEWTS summaries (default: 150 tokens)
python src/generate_vanilla_summaries.py --model llama3_1b --dataset newts --test-set

# Generate ArXiv abstracts (default: 450 tokens)
python src/generate_vanilla_summaries.py --model gemma_3_4b --dataset arxiv --test-set

# Generate SamSum summaries (default: 50 tokens)
python src/generate_vanilla_summaries.py --model qwen3_1.7b --dataset samsum --test-set

# Override token limits
python src/generate_vanilla_summaries.py --model llama3_3b --dataset newts --max-tokens 200
```

## Model Classes and Loading

### Transformers Classes Used

All models use the same Transformers classes:
- **Model Class**: `AutoModelForCausalLM`
- **Tokenizer Class**: `AutoTokenizer`

### Loading Code

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Basic loading
model_name = "meta-llama/Llama-3.2-1B-Instruct"  # or any model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Memory-efficient loading for larger models
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,  # or load_in_4bit=True
    device_map="auto"
)
```

## Memory Requirements

### Approximate VRAM Usage (bfloat16)
| Parameter Size | VRAM Required |
|----------------|---------------|
| 0.6B - 1B | 2-4 GB |
| 3B - 4B | 8-12 GB |
| 8B | 16-20 GB |
| 12B - 14B | 24-30 GB |
| 27B - 32B | 54-65 GB |

### Memory Optimization
```python
# For large models on limited VRAM
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    device_map="auto"
)
```

## Generation Configuration

### Default Settings (from experiment_config.py)
```python
DATASET_MAX_TOKENS = {
    'newts': 150,    # 4-sentence summaries
    'arxiv': 450,    # 10-sentence abstracts
    'samsum': 50     # 1-sentence summaries
}

GENERATION_CONFIG = {
    'min_new_tokens': 1,
    'max_new_tokens': 150,  # overridden by dataset
    'num_beams': 1,
    'do_sample': True,
    'top_p': 0.95,
    'top_k': 50,
}
```

### Custom Generation
```python
# Generate with custom parameters
outputs = model.generate(
    input_ids,
    max_new_tokens=200,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)
```

## Chat Templates

### Llama Models
```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize this article: ..."}
]

# Apply chat template
input_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
```

### Gemma Models
```python
# Gemma uses similar chat format
messages = [
    {"role": "user", "content": "Write a summary of: ..."}
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
```

## Steering Vector Application

### Layer Selection by Model
```python
STEERING_LAYERS = {
    'llama3_1b': 8,
    'llama3_3b': 16,
    'llama3_8b': 24,
    # Gemma and Qwen layers need experimentation
}
```

### Apply Steering
```python
from src.utils import generate_text_with_steering_vector

# Generate with steering
output = generate_text_with_steering_vector(
    model=model,
    tokenizer=tokenizer,
    prompt=prompt,
    steering_vector=vector,
    layer_idx=STEERING_LAYERS[model_alias],
    steering_strength=1.5,
    max_new_tokens=150
)
```

## Dataset-Specific Prompts

### Using the Unified Prompt System
```python
from src.utils.get_prompt import get_summary_prompt

# NEWTS article summary
prompt = get_summary_prompt(
    text=article_text,
    dataset="newts",
    behavior_type="sentiment",
    use_behavior_encouraging_prompt=True,
    encourage_positive_sentiment=True
)

# ArXiv abstract generation
prompt = get_summary_prompt(
    text=paper_text,
    dataset="arxiv",
    behavior_type=None  # Neutral
)

# SamSum conversation summary
prompt = get_summary_prompt(
    text=conversation,
    dataset="samsum",
    behavior_type="readability",
    use_behavior_encouraging_prompt=True,
    encourage_simplicity=True
)
```

## Running Experiments

### 1. Generate Baseline Summaries
```bash
# Run for all models on NEWTS
for model in llama3_1b llama3_3b llama3_8b gemma_3_1b gemma_3_4b; do
    python src/generate_vanilla_summaries.py \
        --model $model \
        --dataset newts \
        --test-set \
        --num-articles 250
done
```

### 2. Apply Prompt Engineering
```bash
python src/prompt_engineering/apply_prompt_engineering_to_NEWTS.py \
    --model llama3_1b \
    --test-set \
    --num-articles 250
```

### 3. Train and Apply Steering Vectors
```bash
# Train steering vector
python src/train_vectors/train_sentiment_vector.py \
    --model llama3_1b \
    --behavior positive

# Apply steering
python src/apply_vectors/apply_sentiment_steering.py \
    --model llama3_1b \
    --steering-strength 1.5
```

## Troubleshooting

### Out of Memory
```python
# Solution 1: Use smaller dtype
model = model.half()  # or .to(torch.bfloat16)

# Solution 2: Clear cache
torch.cuda.empty_cache()

# Solution 3: Use CPU offloading
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    offload_folder="offload"
)
```

### Slow Generation
```python
# Enable Flash Attention (if available)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    use_flash_attention_2=True
)

# Use torch.compile (PyTorch 2.0+)
model = torch.compile(model)
```

### Token Limit Issues
```python
# Check tokenization length
tokens = tokenizer(text, return_tensors="pt")
print(f"Input length: {tokens['input_ids'].shape[1]} tokens")

# Truncate if needed
tokens = tokenizer(
    text,
    max_length=8192,  # Model's context limit
    truncation=True,
    return_tensors="pt"
)
```

## Best Practices

1. **Model Selection**:
   - Start with smaller models (1B-4B) for experimentation
   - Use larger models (8B+) for final results
   - Consider memory constraints

2. **Batch Processing**:
   ```python
   # Process multiple texts efficiently
   texts = ["text1", "text2", "text3"]
   inputs = tokenizer(texts, padding=True, return_tensors="pt")
   outputs = model.generate(**inputs, max_new_tokens=150)
   ```

3. **Consistent Seeds**:
   ```python
   import torch
   torch.manual_seed(42)
   if torch.cuda.is_available():
       torch.cuda.manual_seed_all(42)
   ```

4. **Save/Load Results**:
   ```python
   # Results are automatically saved to:
   # outputs/vanilla_baseline/vanilla_summaries_{model}_{dataset}_{timestamp}.json
   ```

## Configuration Reference

Access model configurations:
```python
from config.model_config import MODEL_CONFIGS

# Get model info
config = MODEL_CONFIGS['llama3_1b']
print(f"Model: {config['model_name']}")
print(f"Tokenizer: {config['tokenizer_name']}")
```

Access experiment settings:
```python
from config.experiment_config import ExperimentConfig

config = ExperimentConfig()
print(f"Dataset token limits: {config.DATASET_MAX_TOKENS}")
print(f"Generation config: {config.GENERATION_CONFIG}")
```