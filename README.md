# Tweet Sentiment Analysis with Explainable AI (XAI)

**Notebook by Shaliq Shukoor**

## Overview

This project fine-tunes a **BERTweet** model for tweet sentiment classification (negative / neutral / positive) and then applies three Explainable AI (XAI) methods to interpret what the model is actually looking at when it makes predictions.

## Dataset

Sourced from the [Kaggle Tweet Sentiment Extraction competition](https://www.kaggle.com/competitions/tweet-sentiment-extraction/overview). The original task was extracting sentiment-bearing text spans; here it is adapted into a 3-class sentiment classification problem.

| Split | File |
|-------|------|
| Training | `train.csv` |
| Test | `test.csv` |

The class distribution across negative, neutral, and positive is balanced enough that no heavy resampling was needed.

## Pipeline

1. **Preprocessing** — lowercasing, URL/mention/hashtag/punctuation removal
2. **Data Augmentation** — synonym replacement to double the training set size
3. **Tokenisation** — BERTweet tokenizer, max length 128
4. **Training** — `vinai/bertweet-base` fine-tuned with Hugging Face `Trainer`; class weights applied to improve recall on minority sentiments
5. **Evaluation** — 89% accuracy on the validation set; confusion matrix included in the notebook
6. **Model** — saved as `bert-finetuned/` (zip provided separately; extract before running)

## Explainable AI Methods

Three XAI methods are used to identify which words most influenced each prediction:

| Method | How it works |
|--------|-------------|
| **LIME** | Perturbs the input text and fits a local linear model to approximate the classifier's behaviour around that sample |
| **SHAP** | Computes Shapley values via a `TextClassificationPipeline` wrapper to assign each token a contribution score |
| **Integrated Gradients** | Accumulates gradients from the embedding layer along a straight-line path from a baseline to the actual input; attributions are summed and normalised per token |

### Analysis approach

Each method is applied to two types of instances:

- **True positives** — cases where `actual == predicted`
- **False positives** — cases where `actual != predicted`

### Evaluation

To validate the explanations, the top 2 most influential words identified by each method are removed from the tweet. If the model's predicted class or confidence changes substantially after removal, the method has correctly identified the key driver words.

**Key finding:** On a correctly predicted negative tweet containing the word *"hates"*, all three methods agreed it was the dominant word. After removing the top 2 LIME/SHAP words the prediction shifted to neutral, confirming the explanations. On a misclassified instance, SHAP and LIME pointed to *"miss"* and *"until"* while Integrated Gradients highlighted a special token and *"miss"* — illustrating that methods can diverge, especially on borderline predictions.

## Requirements

```
torch
transformers
shap
lime
captum
pandas
scikit-learn
matplotlib
seaborn
```

Install with:

```bash
pip install shap lime captum transformers torch pandas scikit-learn matplotlib seaborn
```

## Usage

1. Extract `bert-finetuned.zip` into the project directory so that `bert-finetuned/` exists alongside the notebook.
2. Open `XAI_project_textual_final.ipynb` in Jupyter or Google Colab.
3. Run all cells in order. The notebook loads the fine-tuned model, evaluates it on the test set, and then walks through LIME → SHAP → Integrated Gradients explanations for both true and false positive instances.
