"""
This file contains the configuration for the language models used in the project.
"""
from typing import Dict

MODEL_CONFIGS: Dict[str, Dict[str, str]] = {
    'llama3_1b': {
        'model_name': 'meta-llama/Llama-3.2-1B-Instruct',
        'tokenizer_name': 'meta-llama/Llama-3.2-1B-Instruct',
        'openrouter_name': 'meta-llama/llama-3.2-1b-instruct'
    },
    'llama3_3b': {
        'model_name': 'meta-llama/Llama-3.2-3B-Instruct',
        'tokenizer_name': 'meta-llama/Llama-3.2-3B-Instruct',
        'openrouter_name': 'meta-llama/llama-3.2-3b-instruct'
    },
    'llama3_8b': {
        'model_name': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        'tokenizer_name': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        'openrouter_name': 'meta-llama/llama-3.1-8b-instruct'
    },
    'llama3_70b': {
        'model_name': 'meta-llama/Llama-3.3-70B-Instruct',
        'tokenizer_name': 'meta-llama/Llama-3.3-70B-Instruct',
        'openrouter_name': 'meta-llama/llama-3.3-70b-instruct'
    },
    'gemma_3_1b': {
        'model_name': 'google/gemma-3-1b-it',
        'tokenizer_name': 'google/gemma-3-1b-it',
        'openrouter_name': 'google/gemma-3-1b-it'
    },
    'gemma_3_4b': {
        'model_name': 'google/gemma-3-4b-it',
        'tokenizer_name': 'google/gemma-3-4b-it',
        'openrouter_name': 'google/gemma-3-4b-it'
    },
    'gemma_3_12b': {
        'model_name': 'google/gemma-3-12b-it',
        'tokenizer_name': 'google/gemma-3-12b-it',
        'openrouter_name': 'google/gemma-3-12b-it',
    },
    'gemma_3_27b': {
        'model_name': 'google/gemma-3-27b-it',
        'tokenizer_name': 'google/gemma-3-27b-it',
        'openrouter_name': 'google/gemma-3-27b-it'
    },
    'qwen3_0.6b': {
        'model_name': 'Qwen/Qwen3-0.6B',
        'tokenizer_name': 'Qwen/Qwen3-0.6B',
        'openrouter_name': 'qwen/qwen3-0.6b'
    },
    'qwen3_1.7b': {
        'model_name': 'Qwen/Qwen3-1.7B',
        'tokenizer_name': 'Qwen/Qwen3-1.7B',
        'openrouter_name': 'qwen/qwen3-1.7b'
    },
    'qwen3_4b': {
        'model_name': 'Qwen/Qwen3-4B',
        'tokenizer_name': 'Qwen/Qwen3-4B',
        'openrouter_name': 'qwen/qwen3-4b'
    },
    'qwen3_8b': {
        'model_name': 'Qwen/Qwen3-8B',
        'tokenizer_name': 'Qwen/Qwen3-8B',
        'openrouter_name': 'qwen/qwen3-8b'
    },
    'qwen3_14b': {
        'model_name': 'Qwen/Qwen3-14B',
        'tokenizer_name': 'Qwen/Qwen3-14B',
        'openrouter_name': 'qwen/qwen3-14b',
    },
    'qwen3_32b': {
        'model_name': 'Qwen/Qwen3-32B',
        'tokenizer_name': 'Qwen/Qwen3-32B',
        'openrouter_name': 'qwen/qwen3-32b',
    },
}