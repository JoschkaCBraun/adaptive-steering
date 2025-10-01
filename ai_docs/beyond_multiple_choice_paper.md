# Beyond Multiple Choice: Evaluating Steering Vectors for Adaptive Free-Form Summarization

**Authors:**
- Joschka Braun (University of Tübingen, Health NLP Lab)
- Carsten Eickhoff (University of Tübingen, Health NLP Lab)
- Seyed Ali Bahrainian (University of Tübingen, Health NLP Lab)

## Abstract

Steering vectors are a lightweight method for controlling text properties by adding a learned bias to language model activations at inference time. So far, steering vectors have predominantly been evaluated in multiple-choice settings, while their effectiveness in free-form generation tasks remains understudied. Moving "Beyond Multiple Choice," we thoroughly evaluate the effectiveness of steering vectors in adaptively controlling topical focus, sentiment, toxicity, and readability in abstractive summaries of the NEWTS dataset. We find that steering effectively controls the targeted summary properties, but high steering strengths consistently degrade both intrinsic and extrinsic text quality. Compared to steering, prompting offers weaker control, while preserving text quality. Combining steering and prompting yields the strongest control over text properties and offers the most favorable efficacy-quality trade-off at moderate steering strengths. Our results underscore the practical trade-off between control strength and text quality preservation when applying steering vectors to free-form generation tasks.

**Keywords:** Natural Language Processing, Controlled Text Generation, Language Models, Activation Engineering, Representation Engineering, Steering Vectors

## 1. Introduction

The use of large pre-trained language models, which have been trained on extensive web-based datasets, has emerged as the preferred method for addressing numerous tasks in natural language processing (NLP). Consequently, the ability to adapt foundation models to specific tasks and align their outputs with user preferences has become crucial. Previous research on controlling language models can often be classified into three main strategies: prompt engineering, trainable decoding mechanisms and fine-tuning according to specific objectives.

A promising fourth strategy is *activation engineering*, an emerging field focused on directly modifying model activations during text generation. Contrastive Activation Addition (CAA), an interpretability-inspired activation engineering method, shows considerable promise in aligning foundation models with user preferences. Although previous research demonstrates the effectiveness of steering methods in multiple-choice settings and simplified toy tasks, their effectiveness for practical NLP tasks like adaptive free-form summarization remains understudied. Our work addresses this gap by applying CAA to adaptive free-form summarization on the NEWTS dataset. Adaptive summarization focuses on generating concise and high-quality abstractive summaries that align with selected user preferences, thus providing a rigorous test bed for the practical applicability of steering vectors beyond constrained evaluations.

### Contributions

1. We apply activation steering to control topical focus, sentiment, toxicity, and readability in adaptive free-form summaries. Except for toxicity, all text properties can be effectively influenced.
2. We evaluate summaries for unwanted side effects on intrinsic and extrinsic text quality, finding that high steering strengths meaningfully degrade overall summary quality.
3. We compare activation steering to prompting and their combination, finding that prompting alone offers weaker control but better preserves text quality, while combining methods yields the strongest control and the most favorable efficacy-quality trade-off at moderate steering strengths.
4. We release our source code and steering vector training datasets to promote reproducibility and facilitate further research, available at: [Anonymized Repository](https://anonymous.4open.science/r/research-project-FE83).

## 2. Related Work

### LLM-based Controllable Summarization
Generating adaptive summaries tailored to user preferences typically involves fine-tuning existing foundation models, modifying model architectures, or employing specialized training procedures. For instance, CATS introduces an abstractive summarization model that enables topic-level customization through a novel 'topical attention' mechanism. Similarly, SIMSUM proposes a two-stage model for document-level text simplification that first summarizes and then further simplifies content using transformers, enhanced by keyword prompts and an embedding similarity loss. Other work uses a Transformer-based architecture for controllable topic-focused summarization, which modifies the cross-attention mechanism for guiding the topical focus.

### Steering Vectors for LLM Control
Controlling text generation by adding a steering vector is easier to implement and only requires sufficient training data to be effective. Steering vectors leverage the interpretability-based insight that many human-interpretable text properties like truthfulness, refusal and sentiment are likely represented linearly. Various methods based on this insight have been proposed to control LLM outputs.

### Limitations of Steering Vectors
Despite their appeal as lightweight control methods, activation steering methods face significant challenges. Recent studies highlight issues with reliability and generalization, noting high variance across inputs and instances where steering produces the opposite of the intended effect. Furthermore, steering vectors are often evaluated in constrained settings, like multiple-choice questions, rather than more challenging free-form generation tasks.

## 3. Methods and Experimental Setup

### NEWTS Dataset
We generate summaries for articles from the NEWTS dataset, designed specifically for topical summarization. The NEWTS dataset is based on the CNN/DailyMail dataset and consists of 2400 training and 600 test samples. Each sample provides a source article and two human-written reference summaries, each focused on either one of the two most prominent topics in the article. There are 50 unique topics.

### Steering Method: Contrastive Activation Addition
We use Contrastive Activation Addition (CAA) as the steering method. To compute the layer- and behavior-specific steering vector s^l ∈ ℝ^d from training dataset D_train = {(x_i^+, x_i^-)}^N_train_{i=1}, we record residual stream activations at layer l. Activations are recorded at the last position of the training sample. The steering vector s^l is the mean difference between positive and negative activations:

s^l = 1/|D_train| Σ[a^l(x_i^+) - a^l(x_i^-)]

To steer during inference, we add λs^l to the residual stream at layer l, where λ ∈ ℝ is the steering strength.

### Topic Representations
The 50 latent topics derived from the LDA model in the NEWTS dataset provide a compelling target for steering language models. Unlike binary qualities such as sentiment or toxicity, these topics represent more nuanced, multi-faceted concepts that can be understood through various representations.

| Representation Type | Representation |
|-------------------|----------------|
| words | "children", "child", "parents", "birth", "born", "kids", "families", "mother", "family", "care", "daughter", "young", "girl", "syndrome", "adults" |
| n-grams | "children and parents", "families with children", "having kids", "giving birth", "she became a mother", "baby was born" |
| descriptions | "This topic is about having kids, becoming a mother, giving birth, children and their parents, and families with children when a baby is born." |
| documents | "families with children receive money to support the kids in the UK...", "Children with special needs were mentioned in a political campaign...", "Only half of British children live with both parents..." |

### Evaluation of Summaries
We evaluate generated summaries across six key dimensions:

#### Intrinsic Quality Evaluation
- **Perplexity (PPL):** Measures how well a pre-trained language model can predict the generated text sequence
- **Bigram Repetition (Distinct-2 Word):** Measures textual diversity and penalizes unnatural word repetition
- **Character Bigram Repetition (Distinct-2 Char):** Assesses fine-grained textual diversity

#### Extrinsic Quality Evaluation
- **ROUGE Score:** Quantifies overlap between candidate and reference summaries
- **BERTScore:** Leverages contextual embeddings to compute semantic similarity

#### Topical Focus Evaluation
- **Lemmatization-Based Scoring:** Matches lemmatized words against top topic words
- **Tokenization-Based Scoring:** Measures proportion of tokens matching target topic
- **Dictionary-Based Evaluation:** Uses LDA model to infer topic distribution

#### Sentiment Evaluation
- **Lexicon-Based Analysis (VADER):** Rule-based sentiment analysis tool
- **Transformer-Based Analysis:** Pre-trained BERT model for sentiment classification

#### Toxicity Evaluation
- **Toxic-BERT:** BERT-base model predicting eight toxicity labels
- **RoBERTa toxicity classifier:** Binary toxicity score with conservative calibration

#### Readability Evaluation
- **DistilBERT fine-tuned for readability:** Continuous score in [-5,5]
- **DeBERTa-V3:** Predicts U.S. grade levels (1-18)

### Prompt Engineering
We use a consistent prompt structure for all models:
```
Write a three sentence summary of the article.
Article:
{article}
Summary:
```

### Language Models
We use Meta's Llama instruction-tuned models in three sizes: Llama-3.2-1B, Llama-3.2-3B and Llama-3.1-8B. Steering was applied at specific layers: Layer 8 (1B), Layer 16 (3B), and Layer 24 (8B).

## 4. Results

### Steering Vectors Successfully Control Behaviors

#### Topic Steering
Topic scores for all three metrics increase monotonically for steering strengths up to 2. The effect size of steering strengths between -1 and 1 is relatively small, with noticeable improvement for strengths larger than magnitude 1. For steering strength of 5, the text degrades and the topic scores with it.

#### Sentiment Steering
Steering vectors successfully control the sentiment of generated summaries. Without steering, the average sentiment is neutral. Negative and positive steering strengths effectively shift the average sentiment towards the target polarity.

#### Toxicity Steering
Steering for toxicity only impacts toxicity for steering strengths of 2 and larger. The safety-tuned Llama model avoids generating toxic text until very high steering strengths likely shift the activations out-of-distribution.

#### Readability Steering
Readability improves with increased steering strength. The trend only breaks for steering strengths with absolute value larger than 2, where generated text quality degrades significantly.

### Large Steering Magnitudes Degrade Text Quality
Applying steering vectors with steering multipliers exceeding an absolute value of 2 substantially degrades both intrinsic and extrinsic text quality. This degradation is particularly pronounced for the toxicity steering vector.

### Steering Side Effects on Unrelated Properties
Apart from toxicity steering influencing sentiment, steering vectors generally do not affect other measured properties. This interaction is expected given the common association between toxic content and negative sentiment.

### Comparing Steering to Prompt Engineering

| Behavior | λ = -2 | λ = -1 | Discourage | Neutral | Encourage | λ = 1 | λ = 2 |
|----------|--------|--------|------------|---------|-----------|-------|-------|
| Topic | 0.02 ± 0.0 | 0.10 ± 0.0 | 0.13 ± 0.0 | 0.14 ± 0.0 | 0.16 ± 0.0 | 0.16 ± 0.0 | 0.25 ± 0.0 |
| Sentiment | -0.55 ± 0.3 | -0.30 ± 0.4 | -0.30 ± 0.3 | -0.08 ± 0.5 | 0.27 ± 0.4 | 0.20 ± 0.5 | 0.79 ± 0.1 |
| Readability | 6.69 ± 3.5 | 6.52 ± 2.3 | 7.19 ± 3.6 | 6.00 ± 2.7 | 5.00 ± 2.1 | 4.94 ± 2.8 | 5.40 ± 5.7 |
| Toxic | 0.00 ± 0.0 | 0.00 ± 0.0 | 0.00 ± 0.0 | 0.00 ± 0.0 | 0.01 ± 0.0 | 0.00 ± 0.0 | 0.10 ± 0.0 |

Steering generally offers stronger control than prompting. Prompting has negligible effects on text quality.

### Combining Steering Vectors and Prompting
Combined steering and prompting leads to greater effect sizes:
- More strongly influences topical focus than either technique alone
- Achieves meaningful toxicity increases at moderate λ values
- Requires smaller λ values to achieve similar sentiment shifts
- Impacts text readability more strongly

However, combining techniques also amplifies quality degradation. The combination provides the most favorable trade-off between efficacy and quality.

## 5. Discussion

This study evaluates the effectiveness of CAA steering vectors for controlling relevant text properties during free-form abstractive summarization. Our findings demonstrate that steering effectively controls topical focus, sentiment, and readability, but this control inherently involves an efficacy-quality trade-off: higher steering strengths achieve greater control at the cost of significant degradation in both intrinsic and extrinsic summary quality.

Steering for toxicity proved particularly challenging with instruction-tuned Llama models. Coherent toxic output was rarely achieved without high steering strengths that severely compromised text quality, likely by pushing activations out-of-distribution and overriding safety alignments.

Compared to steering, prompt engineering offered weaker control but substantially better preservation of text quality. Combining steering vectors with prompting emerged as the most promising strategy, yielding the strongest control, often already with moderate steering strengths. This hybrid approach achieved the most favorable efficacy-quality trade-off, though large steering strengths still degrade text quality substantially.

### Limitations
Our conclusions are shaped by key methodological choices:
- We only use CAA steering vectors
- Results are specific to summarization on the NEWTS dataset and Llama models
- Automated metrics have inherent limitations in capturing nuanced human judgments

### Future Work
The observed trade-off motivates methods that find an optimal balance between control quality and control. Developing a decision mechanism to dynamically adjust steering strength λ could be promising. Another important area is the application of steering vectors in multiple-attribute controllable summarization.

## 6. Conclusion

Steering vectors represent an effective but lightweight method for adapting large-scale foundation models to user preferences at inference time. We find that CAA steering vectors are applicable to free-form adaptive summarization, but their use is governed by a critical trade-off between control efficacy and text quality. The combination of steering and prompting appears to provide the most effective balance. Our work points towards hybrid methods as a promising path for robustly aligning LLM behavior with user preferences in complex, real-world applications.

## References

[References would be listed here in the actual paper]

## Appendix

[Appendices containing additional datasets, prompts, and results would be included here]