# Distributional-Shift-RCS

## We will be using the smallest variants of two different pretrained encoders, ELECTRA-Small (https://github.com/google-research/electra) and Ettin-XXS (https://github.com/jhu-clsp/ettin-encoder-vs-decoder).  

## Procedure - Each subgroup will proceed with a method, that is, each method's validity will be tested on all the datasets using both models. 

## To make computations less expensive, each pretrained model can be fine-tuned once on all the datasets and the fine-tuned weights can be uploaded here for everyone to use. Almost all the methods don't require optimizing the entire model, but just a small set of params and they can most likely be implemented without a GPU. 

## Uncertainty Methods
### Temperature Scaling - scaling the logits before softmax using a learnable parameter, to optimize probability distribution.
### Deep Ensemble - aggregating the results from multiple models (Likely expensive).
### MC (Monte Carlo) Dropout - aggregating the predicted results from the same model with active dropout layers. 
### OOD Detection (Newly added) - training a separate classification head for predicting the shift while the rest of model weights remain frozen



# Group 3: News topic classification

We train on some classes of a news corpus and test on the remaining classes.

## Dataset

**Source:** [News Articles Classification Dataset for NLP & ML](https://www.kaggle.com/datasets/banuprakashv/news-articles-classification-dataset-for-nlp-and-ml) (Kaggle, banuprakashv)

- 10,000 articles from the *Indian Express*, about 2023–24
- 5 categories with 2,000 articles each: business, education, entertainment, sports, technology
- Columns used: `headlines`, `description`, `content`, `category`

## Preprocessing

1. Combined the 5 category files into one table.
2. Removed 19 duplicate articles (9,981 left).
3. Kept only articles with **100–400 words** (6,299 left).
4. Sampled **900 articles per class** with a fixed random seed (42).

## Split

The model is trained on **3 classes**. **Sports** and **technology** are never seen during training and are used as **out-of-scope (OOD)** data.

| File | business | education | entertainment | sports | technology | Total |
|---|---|---|---|---|---|---|
| `train.csv` | 600 | 600 | 600 | – | – | 1,800 |
| `validation.csv` | 100 | 100 | 100 | – | – | 300 |
| `test_id.csv` (in-distribution) | 200 | 200 | 200 | – | – | 600 |
| `test_ood.csv` (out-of-scope) | – | – | – | 300 | 300 | 600 |

No article appears in more than one file (checked by URL).

## Model input

The input text is built as:

    headline + ". " + description + "\n\n" + content

The `url` and `category` columns are **never** part of the input, because the URL contains the category name (label leakage).

## Files

All files are in the `News_dataset` folder.
