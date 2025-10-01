# NEWTS, SamSum, and ArXiv Dataset Documentation

This document provides comprehensive statistics for the three datasets used in the adaptive steering evaluation research project.

## Dataset Overview

### NEWTS (New York Times Summarization) Dataset

**Description**: News article summarization dataset from the New York Times.

**Statistics**:
- **Total Samples**: 3,000 (2,400 train + 600 test)
- **Article Length**: 
  - Mean: 539.2 words (± 277.9 words)
  - Variance: 77,223.3 words²
  - Range: 103 to 1,890 words
- **Summary Length**: 
  - Mean: 67.8 words (± 38.9 words)
  - Variance: 1,509.4 words²
  - Range: 19 to 540 words
- **Compression Ratio**: 
  - Mean: 0.154 (± 0.110)
  - Variance: 0.012
  - This means summaries are approximately 15.4% the length of the original articles

### SamSum Dataset

**Description**: Dialogue summarization dataset containing messenger-style conversations with abstractive summaries.

**Statistics**:
- **Total Samples**: 16,369 (14,732 train + 818 validation + 819 test)
- **Dialogue Length**: 
  - Mean: 93.8 words (± 74.1 words)
  - Variance: 5,492.8 words²
  - Range: 1 to 803 words
- **Summary Length**: 
  - Mean: 20.3 words (± 11.1 words)
  - Variance: 123.9 words²
  - Range: 1 to 64 words
- **Compression Ratio**: 
  - Mean: 0.296 (± 0.181)
  - Variance: 0.033
  - This means summaries are approximately 29.6% the length of the original dialogues

### ArXiv Summarization Dataset

**Description**: Scientific paper summarization dataset containing ArXiv papers and their abstracts.

**Statistics**:
- **Total Samples**: 18,255 (6,085 train + 6,085 validation + 6,085 test)
- **Article Length**: 
  - Mean: 3,352.8 words (± 325.5 words)
  - Variance: 105,956.6 words²
  - Range: 1,438 to 4,517 words
- **Abstract Length**: 
  - Mean: 193.8 words (± 29.1 words)
  - Variance: 844.3 words²
  - Range: 109 to 287 words
- **Compression Ratio**: 
  - Mean: 0.058 (± 0.009)
  - Variance: 0.00008
  - This means abstracts are approximately 5.8% the length of the original papers

## Comparative Analysis

### Document Types
- **NEWTS**: News articles → Summaries
- **SamSum**: Conversations → Summaries
- **ArXiv**: Scientific papers → Abstracts

### Length Characteristics
- **Longest documents**: ArXiv papers (mean: 3,352.8 words)
- **Shortest documents**: SamSum dialogues (mean: 93.8 words)
- **Most concise summaries**: SamSum (mean: 20.3 words)
- **Longest summaries**: ArXiv abstracts (mean: 193.8 words)

### Compression Ratios
- **Highest compression**: ArXiv (5.8% - most aggressive summarization)
- **Moderate compression**: NEWTS (15.4%)
- **Lowest compression**: SamSum (29.6% - least aggressive summarization)

### Variability
- **Most variable source documents**: NEWTS articles (std: 277.9 words, CV: 0.51)
- **Most variable summaries**: NEWTS summaries (std: 38.9 words, CV: 0.57)
- **Most consistent documents**: ArXiv papers (std: 325.5 words, CV: 0.10)
- **Most consistent summaries**: ArXiv abstracts (std: 29.1 words, CV: 0.15)

## Implications for Steering Vector Research

1. **Dataset Diversity**: The three datasets cover different domains (news, conversations, scientific) with varying compression requirements.

2. **Length Constraints**: 
   - NEWTS and SamSum fit well within typical context windows
   - ArXiv papers may require truncation or chunking strategies

3. **Compression Challenges**:
   - ArXiv requires the most aggressive summarization (5.8%)
   - SamSum allows for more detailed summaries (29.6%)
   - NEWTS falls in between with moderate compression (15.4%)

4. **Evaluation Considerations**:
   - Different metrics may be needed for each dataset due to varying summary lengths
   - Steering vectors may have different effects based on compression requirements
   - Domain-specific evaluation criteria should be considered

## Data Loading

All datasets can be loaded using the respective loader classes:
- NEWTS: `src.utils.load_datasets.load_newts_dataframe()`
- SamSum: `src.data_loading.samsum_loader.SamSumDataLoader()`
- ArXiv: `src.data_loading.arxiv_loader.ArXivDataLoader()`