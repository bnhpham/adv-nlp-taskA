# Advanced Natural Language Processing WiSe 2026: Adverse Drug Events in Multilingual Social Media Posts

This NLP project investigates the fine-tuning and benchmarking of various LLMs for binary text classification. Presented as a shared task of the course "Advanced Natural Language Processing" at TU Berlin, the challenge is to develop a system that reads a social media post and decides whether it mentions an adverse drug event (ADE) (label 1) or not (label 0). An ADE is a harmful or unwanted effect that a person experiences after taking a drug, e.g., nausea, sleepiness or anxiety. This task involves dealing with high class imbalance and informal language as well as transferability across languages.

## Data

The data were created for Task 1 of the [11th Social Media Mining for Health Applications and Health Real-World Data (#SMM4H-HeaRD)](https://healthlanguageprocessing.org/smm4h-2026/) workshop. The posts come from patient and health forums, drug review sites and X (Twitter). The French were translated from German forum posts, but are distinct from the German training data. ADE posts are rare (2–10 % depending on the language), which is a known challenge in social media pharmacovigilance. To test the transferability of a system to a new language, the test data also contains Persian posts, for which there is no training or development data.

| Language | Source | Train | Dev | Test |
|---|---|---:|---:|---:|
| German (de) | patient forum | 1,482 | 634 | 1,105 |
| French (fr) | patient forum (translated from German) | 976 | 418 | 1,104 |
| English (en) | X | 17,128 | 888 | 11,712 |
| Russian (ru) | drug reviews, X | 10,695 | 2,669 | 9,293 |
| Mandarin (zh) | health forum | 2,248 | 379 | 1,144 |
| Japanese (ja) | X | 14,208 | 3,045 | 3,045 |
| Farsi (fa) | health forums in Iran | – | – | 15,184 |
| **Total** | | **46,737** | **8,033** | **42,587** |

## Models

- **Baseline: n-gram TF-IDF + Logistic Regression**: TF-IDF with character n-grams (2–5), followed by a logistic regression with balanced class weights. It is language-agnostic and trains in just a few minutes.
- **Baseline: GPT-6 Luna Few-Shot**: OpenAI's closed-weight `gpt-6-luna` classifies each post using few-shot prompting. The prompt contains a task description and 12 labelled training posts, one positive and one negative per language. No temperature is set, so the output is not deterministic.
- **Baseline: Qwen3.8-27B Few-Shot**: Alibaba's open-weight `Qwen3.8-27B`, served by [GWDG/KISSKI](https://kisski.gwdg.de/), classifies each post. The same prompt is used as for Luna and decoding is deterministic (temperature 0, fixed seed and thinking mode disabled).
- **XLM-RoBERTa Large (Laptop)**: A multilingual encoder fine-tuned on all languages together, following roughly the setup of [ACSS-PSL at #SMM4H-HeaRD 2025](https://workshop-proceedings.icwsm.org/abstract.php?id=2025_70). On the laptop GPU (NVIDIA GTX 1660 Ti), the word embeddings (256M parameters) are frozen and training runs in FP32 to fit into memory.
- **XLM-RoBERTa Large (Kaggle)**: The Kaggle run (NVIDIA Tesla T4) trains all parameters (560M parameters) using FP16 mixed precision and maximum length of 512 tokens.
- **Hy-MT2-7B + DeBERTa-v3 Large**: Tencent's `Hy-MT2-7B` translates all non-English training and dev posts into English. The English-only `DeBERTa-v3 Large` is then fine-tuned on the original English posts plus the translations and is evaluated on the translated dev and test set.


## Results on the Development Data

F1, precision and recall refer to the positive class (ADE). Fine-tuned models use the threshold 0.5. Always predicting 1 gives an F1 score of 0.12 on the development set.

| Model | Accuracy | Balanced Acc. | Precision | Recall | F1 | F1 de | F1 en | F1 fr | F1 ja | F1 ru | F1 zh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: n-gram TF-IDF + Logistic Regression | 0.911 | 0.817 | 0.390 | 0.709 | 0.503 | 0.494 | 0.552 | 0.427 | 0.338 | 0.510 | 0.744 |
| Baseline: GPT-6-luna Few-Shot | 0.940 | **0.877** | 0.518 | **0.805** | 0.631 | 0.538 | 0.650 | 0.625 | 0.560 | 0.632 | **0.938** |
| Baseline: Qwen3.8-27B Few-Shot | 0.959 | 0.818 | 0.687 | 0.656 | 0.671 | 0.627 | 0.716 | **0.776** | 0.582 | 0.652 | 0.914 |
| XLM-RoBERTa Large (GTX 1660 Ti) | 0.959 | 0.850 | 0.659 | 0.724 | 0.690 | 0.643 | 0.735 | 0.720 | 0.584 | 0.679 | 0.935 |
| XLM-RoBERTa Large (Kaggle)  | 0.963 | 0.849 | 0.699 | 0.719 | 0.709 | 0.600 | 0.760 | **0.776** | 0.623 | 0.699 | 0.933 |
| Hy-MT2-7B + DeBERTa-v3 Large*  | **0.965** | 0.856 | **0.714** | 0.732 | **0.723** | **0.652** | **0.785** | 0.769 | **0.639** | **0.708** | 0.932 |

\* Preliminary results as the models are currently being further trained. Other hyperparameters or seeds might be tested in the near future, so the result might change.

## Results on the Test Data

The models will be evaluated on the test data in January/February 2027.
