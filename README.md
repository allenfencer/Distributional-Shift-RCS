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

We train on some classes of a news corpus and test on the remaining classes (near OOD) and on a different kind of text (far OOD).

## Dataset

**Source:** [News Articles Classification Dataset for NLP & ML](https://www.kaggle.com/datasets/banuprakashv/news-articles-classification-dataset-for-nlp-and-ml) (Kaggle, banuprakashv)

- 10,000 articles from the *Indian Express*, about 2023–24
- 5 categories with 2,000 articles each: business, education, entertainment, sports, technology
- Columns used: `headlines`, `description`, `content`, `category`

**Far OOD:** 600 Amazon product reviews (100–400 words), in the same columns.

## Preprocessing

1. Combined the 5 category files into one table.
2. Removed 19 duplicate articles (9,981 left).
3. Kept only articles with **100–400 words** (6,299 left).
4. Sampled **900 articles per class** with a fixed random seed (42).

## Split

The model is trained on **3 classes**. **Sports** and **technology** are never seen during training (near OOD). **Amazon reviews** are a different kind of text (far OOD).

| File | business | education | entertainment | sports | technology | Amazon reviews | Total |
|---|---|---|---|---|---|---|---|
| `train.csv` | 600 | 600 | 600 | – | – | – | 1,800 |
| `validation.csv` | 100 | 100 | 100 | – | – | – | 300 |
| `test_id.csv` (in-distribution) | 200 | 200 | 200 | – | – | – | 600 |
| `test_ood.csv` (near OOD) | – | – | – | 300 | 300 | – | 600 |
| `test_far_ood.csv` (far OOD) | – | – | – | – | – | 600 | 600 |

No article appears in more than one file (checked by URL).

`OOD_inference.csv` combines the 3 test files into one table (1,800 rows), with columns `inputs` (text) and `OOD` (0 = in-distribution, 1 = near OOD, 2 = far OOD). It is created by the pilot notebook.

## Model input

The input text is built as:

    headline + ". " + description + ". " + content

The `url` and `category` columns are **never** part of the input, because the URL contains the category name (label leakage).

## Folder structure

    data/
      raw/          5 source files, one per category (from Kaggle)
      processed/    train, validation, test_id, test_ood, test_far_ood, OOD_inference
    notebooks/
      01_pilot_deep_ensemble.ipynb
      02_method1_ml_classifiers.ipynb

Model weights (`.pt`, about 67 MB each) are **not** uploaded because of their size. The pilot notebook retrains the 4 ensemble models with fixed seeds, so the result is the same every time.

## Notebooks

### 01 – Pilot: Deep Ensemble
4 Ettin-17m models (seeds 1–4, 3 epochs, lr 2e-5). The entropy of their averaged predictions measures uncertainty.

| Group | Mean entropy |
|---|---|
| 0 – in-distribution | 0.086 |
| 1 – near OOD | 0.598 |
| 2 – far OOD | 0.559 |

The models are much less certain on OOD text. Near and far OOD look about the same to them.

### 02 – Method 1: ML classifiers on embeddings
Ettin vectors (pretrained vs fine-tuned) are passed to MLP, Random Forest, XGBoost and CatBoost (80/20 split, seed 0). Each classifier predicts in-distribution / near OOD / far OOD.

| Classifier | AUROC (pretrained) | AUROC (fine-tuned) | ECE fixed (pretrained) | ECE fixed (fine-tuned) |
|---|---|---|---|---|
| MLP | 0.995 | 0.992 | 0.024 | 0.038 |
| Random Forest | 0.989 | 0.981 | 0.167 | 0.075 |
| XGBoost | 0.992 | 0.987 | 0.032 | 0.036 |
| CatBoost | **0.996** | 0.989 | **0.013** | 0.027 |

The pretrained model is better than the fine-tuned one for every classifier. CatBoost is the best overall.

## Notes

- **ECE bug fixed in the notebook:** part of the ECE loop was indented outside the loop, so only the last bin (confidence 0.9–1.0) was counted, which makes ECE too low. Method 1 reports both the original ECE and the fixed ECE.
- **macOS:** XGBoost and CatBoost are imported before PyTorch, which prevents a crash. It does not change the results.
