# Distributional-Shift-RCS

# Training a small model to "Know when to defer"

## We will be using the Ettin-XXS (https://github.com/jhu-clsp/ettin-encoder-vs-decoder).  

## Datasets

### Training on Amazon reviews and testing with other reviews (IMDB, YELP, Glassdoor)
### Training on some classes of news corpus and testing on the remaining
### Training on some classes of questions asked on Yahoo and testing on remaining classes (https://drive.google.com/file/d/1qnS2nsO2XeKOKhtLBdZO4nQCGOcccpiu/view?usp=sharing)

----------------------------------------------------------------------------------------------

## 1. Objective

To test whether a classifier trained on Ettin embeddings can recognise when a text is in- distribution, near-OOD or far-OOD.

- In-Distribution (ID): the 5 Yahoo Answers topics the model was trained on.

- Near-OOD: the 5 unseen Yahoo Answers topics (same style, different topics).

- Far-OOD: SMS messages from the SMS Spam Collection (a different domain).

We compared embeddings from the pretrained Ettin encoder with embeddings from our fine-tuned encoder.

Link to RQ1: if a model can recognise that an input is OOD, it can defer it instead of giving an unreliable answer.

## 2. Method

- 1. Convert each text into a 256-dimensional embedding (Ettin-17M + masked average pooling).

- 2. Split 2,310 texts: 80% for training, 20% (462 texts) for testing.

- 3. Train four classifiers: MLP, Random Forest, XGBoost, CatBoost.

- 4. Evaluate with Brier score, NLL and AUROC.

```
\# Core idea: embedding -> classifier
emb = model([ids, mask], return_pooled=True) # 256-d vector per text
clf = CatBoostClassifier(random_state=0, verbose=0)
clf.fit(X_train, y_train) # 7 labels
probs = clf.predict_proba(X_test)
# merge the 5 in-domain topics into one group -> ID / Near-OOD / Far-OOD
probs_3 = np.c_[probs[:, :5].sum(1), probs[:, 5:]]
```


## 3. Results

| Classifier | Encoder | Brier ↓ NLL ↓ AUROC ↑ |   |
| --- | --- | --- | --- |
| CatBoost | Pretrained 0.199 | 0.341 | 0.927 |
| CatBoost | Fine-tuned 0.259 | 0.457 | 0.890 |
| MLP | Pretrained 0.239 | 0.417 | 0.920 |
| MLP | Fine-tuned 0.266 | 0.672 | 0.909 |
| XGBoost | Pretrained 0.232 | 0.421 | 0.905 |
| XGBoost | Fine-tuned 0.273 | 0.530 0.894 |   |
| Random Forest Pretrained | 0.288 | 0.504 0.886 |   |
| Random Forest Fine-tuned 0.312 |   | 0.539 | 0.868 |

Best model (CatBoost + pretrained), AUROC per group: ID 0.92 · Near-OOD 0.90 · Far- OOD 0.99

## 4. Key findings

- Pretrained embeddings are better on all metrics, for all four classifiers.

- CatBoost + pretrained is the best configuration.

- Far-OOD is easy (≈ 0.99), near-OOD is harder (≈ 0.90). Near-OOD texts share the same style; only the topic differs.

- Fine-tuning hurts far-OOD detection (0.99 → 0.90–0.97), probably because the encoder becomes specialised on the 5 training topics.

- Compared with the deep ensemble: this method separates near-OOD from far-OOD, which the ensemble’s entropy could not. However, it was trained on OOD examples, while the ensemble saw none.

## 5. Limitations

1. ECE bug (confirmed). The ECE calculation sat outside the loop, so only the last bin (0.9– 1.0) was counted and the values came out too low. Fixed version:


```
for i in range(n_bins):
left, right = bin_edges[i], bin_edges[i + 1]
in_bin = (conf >= left) & (conf <= right) if i == n_bins - 1 \
else (conf >= left) & (conf < right)
count = np.sum(in_bin) # now inside the loop
if count > 0:
ece += (count / n) * abs(acc[in_bin].mean() - conf[in_bin].mean())
```

Brier, NLL and AUROC are not affected. Only ECE needs to be rerun.

- 2. Text length differs. Yahoo texts have at least 20 words (median ≈ 40), SMS only about 12. The far-OOD result may partly reflect length.

## 7. Conclusion

A CatBoost classifier on pretrained Ettin embeddings detects OOD text well (AUROC 0.927), especially far-OOD (0.99), and pretrained embeddings outperform fine-tuned ones on every classifier and reporting the corrected ECE.
