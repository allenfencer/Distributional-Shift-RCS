[Uploading Method_1_OOD_Classifier_on_Ettin_Embeddings.md…]()
# Distributional-Shift-RCS

# Training a small model to "Know when to defer"

## We will be using the Ettin-XXS (https://github.com/jhu-clsp/ettin-encoder-vs-decoder).  

## Datasets

### Training on Amazon reviews and testing with other reviews (IMDB, YELP, Glassdoor)
### Training on some classes of news corpus and testing on the remaining
### Training on some classes of questions asked on Yahoo and testing on remaining classes (https://drive.google.com/file/d/1qnS2nsO2XeKOKhtLBdZO4nQCGOcccpiu/view?usp=sharing)

----------------------------------------------------------------------------------------------

## 📑 Table of Contents

1. [Objective](#1--objective)
2. [Method](#2--method)
3. [Results](#3--results)
4. [Key Findings](#4--key-findings)
5. [Limitations](#5--limitations)
6. [Conclusion](#6--conclusion)

---

## 1. 🎯 Objective

Test whether a classifier trained on **Ettin embeddings** can recognise if a text is in-distribution, near-OOD or far-OOD.

| Group | Description | Source |
| :-- | :-- | :-- |
| 🟢 **In-Distribution (ID)** | The 5 topics the model was trained on | Yahoo Answers |
| 🟡 **Near-OOD** | 5 unseen topics, same style, different subject | Yahoo Answers |
| 🔴 **Far-OOD** | A different domain entirely | SMS Spam Collection |

We compare embeddings from the **pretrained** Ettin encoder with those from our **fine-tuned** encoder.

> [!NOTE]
> **Link to RQ1:** if a model can recognise that an input is OOD, it can *defer* it instead of giving an unreliable answer.

---

## 2. 🧪 Method

```mermaid
flowchart LR
    A[Text] --> B["Ettin-17M<br/>+ masked avg pooling"]
    B --> C["256-d embedding"]
    C --> D["Classifier<br/>MLP · RF · XGBoost · CatBoost"]
    D --> E["7-class probabilities"]
    E --> F["Merge 5 ID topics<br/>→ ID / Near-OOD / Far-OOD"]
```

1. Convert each text into a **256-dimensional embedding** (Ettin-17M + masked average pooling).
2. Split **2,310 texts**: 80 % train, 20 % test (**462 texts**).
3. Train four classifiers: **MLP, Random Forest, XGBoost, CatBoost**.
4. Evaluate with **Brier score**, **NLL** and **AUROC**.

```python
# Core idea: embedding -> classifier
emb = model([ids, mask], return_pooled=True)   # 256-d vector per text
clf = CatBoostClassifier(random_state=0, verbose=0)
clf.fit(X_train, y_train)                      # 7 labels
probs = clf.predict_proba(X_test)

# merge the 5 in-domain topics into one group -> ID / Near-OOD / Far-OOD
probs_3 = np.c_[probs[:, :5].sum(1), probs[:, 5:]]
```

---

## 3. 📊 Results

| Classifier | Encoder | Brier ↓ | NLL ↓ | AUROC ↑ |
| :-- | :-- | :--: | :--: | :--: |
| 🏆 **CatBoost** | **Pretrained** | **0.199** | **0.341** | **0.927** |
| CatBoost | Fine-tuned | 0.259 | 0.457 | 0.890 |
| MLP | Pretrained | 0.239 | 0.417 | 0.920 |
| MLP | Fine-tuned | 0.266 | 0.672 | 0.909 |
| XGBoost | Pretrained | 0.232 | 0.421 | 0.905 |
| XGBoost | Fine-tuned | 0.273 | 0.530 | 0.894 |
| Random Forest | Pretrained | 0.288 | 0.504 | 0.886 |
| Random Forest | Fine-tuned | 0.312 | 0.539 | 0.868 |

### Best model: CatBoost + pretrained, AUROC per group

| 🟢 ID | 🟡 Near-OOD | 🔴 Far-OOD |
| :--: | :--: | :--: |
| **0.92** | **0.90** | **0.99** |

---

## 4. 💡 Key Findings

- ✅ **Pretrained embeddings win on every metric**, for all four classifiers.
- 🏆 **CatBoost + pretrained** is the best configuration.
- 📏 **Far-OOD is easy (≈ 0.99); near-OOD is harder (≈ 0.90).** Near-OOD texts share the same style, only the topic differs.
- 📉 **Fine-tuning hurts far-OOD detection** (0.99 → 0.90–0.97), probably because the encoder specialises on the 5 training topics.
- ⚖️ **Versus the deep ensemble:** this method separates near-OOD from far-OOD, which the ensemble's entropy could not.

> [!WARNING]
> This classifier was trained **with OOD examples**, while the ensemble saw none. The comparison is not like-for-like.

---

## 5. ⚠️ Limitations

### 5.1 ECE bug (confirmed)

The ECE calculation sat **outside** the bin loop, so only the last bin (0.9–1.0) was counted and the values came out too low.

<details>
<summary><b>Show fixed code</b></summary>

```python
for i in range(n_bins):
    left, right = bin_edges[i], bin_edges[i + 1]
    in_bin = (conf >= left) & (conf <= right) if i == n_bins - 1 \
        else (conf >= left) & (conf < right)
    count = np.sum(in_bin)                     # now inside the loop
    if count > 0:
        ece += (count / n) * abs(acc[in_bin].mean() - conf[in_bin].mean())
```

</details>

> [!IMPORTANT]
> Brier, NLL and AUROC are **not affected**. Only ECE needs to be rerun.

### 5.2 Text length differs

| Dataset | Length |
| :-- | :-- |
| Yahoo Answers | ≥ 20 words (median ≈ 40) |
| SMS | ≈ 12 words |

The far-OOD result may partly reflect **length**, not domain.

---

## 6. ✅ Conclusion

A **CatBoost classifier on pretrained Ettin embeddings** detects OOD text well (**AUROC 0.927**), especially far-OOD (**0.99**). Pretrained embeddings outperform fine-tuned ones on every classifier. The corrected ECE will be reported once rerun.
