# Social Media Fraud Detection

An imbalanced classification pipeline for detecting fraudulent social media accounts (90/10 split), combining behavioral feature engineering, pretrained `all-MiniLM-L6-v2` bio embeddings (with in-fold PCA), and a soft-voting ensemble of XGBoost, LightGBM, and CatBoost. Raised fraud recall from **0.17** (baseline) to **0.91** at **0.51** precision and **0.84 PR AUC** using leak-free 5-fold stratified cross-validation and threshold tuning.


## Project Overview

With only 10% fraudulent accounts in a 2,000-row dataset, standard accuracy metrics hide poor minority-class detection (the accuracy paradox). This project replaces accuracy with **PR AUC (Average Precision)**, **Recall (Class 1)**, **Precision (Class 1)**, and **F2-Score**, following a disciplined, leak-free workflow:

* **Single Base DataFrame & Model-Specific Pipelines:** Dropped strictly redundant columns (`username_digit_count`, `has_bio`) and used `ColumnTransformer` to route scaled features to linear models and unscaled counts/ratios to tree-based models.
* **Imbalance Handling & Threshold Tuning:** Applied class weighting (`class_weight="balanced"`, `scale_pos_weight=9`, `auto_class_weights="Balanced"`) and lowered the default `0.50` probability cutoff based on out-of-fold probabilities.
* **Error Analysis & Feature Engineering:** Inspected missed fraud cases to uncover ghost accounts and camouflaged digit-heavy profiles with low activity, leading to behavioral features pruned via Permutation Importance.
* **Bio NLP Upgrade:** Added regex signals and TF-IDF/SVD (`+0.040` PR AUC), then upgraded to pretrained `sentence-transformers/all-MiniLM-L6-v2` embeddings compressed via in-fold `PCA(n_components=12)` (`+0.050` PR AUC).
* **Ensembling:** Combined XGBoost (`0.4`), LightGBM (`0.3`), and CatBoost (`0.3`) in a soft-voting ensemble to reduce fold variance and maximize recall.

---

## Performance Progression

All iterations were evaluated on the exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split.

<div align="center">

<table>
  <thead>
    <tr>
      <th align="left">Stage</th>
      <th align="left">Model</th>
      <th align="left">Mean PR AUC</th>
      <th align="left">Recall (Class 1)</th>
      <th align="left">Precision (Class 1)</th>
      <th align="left">F2 Score</th>
      <th align="left">Threshold</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Baseline</td>
      <td align="left">Logistic Regression (unwtd.)</td>
      <td align="left">—</td>
      <td align="left">0.1700</td>
      <td align="left">—</td>
      <td align="left">—</td>
      <td align="left">0.50</td>
    </tr>
    <tr>
      <td align="left">Weighted CV</td>
      <td align="left">Logistic Regression</td>
      <td align="left">0.4413</td>
      <td align="left">0.6811</td>
      <td align="left">0.2737</td>
      <td align="left">0.5227</td>
      <td align="left">0.50</td>
    </tr>
    <tr>
      <td align="left">Weighted CV</td>
      <td align="left">Random Forest</td>
      <td align="left">0.7317</td>
      <td align="left">0.8137</td>
      <td align="left">0.5061</td>
      <td align="left">0.7255</td>
      <td align="left">0.15</td>
    </tr>
    <tr>
      <td align="left">Feature Eng. v2</td>
      <td align="left">XGBoost</td>
      <td align="left">0.7478</td>
      <td align="left">0.8529</td>
      <td align="left">0.4405</td>
      <td align="left">0.7184</td>
      <td align="left">0.15</td>
    </tr>
    <tr>
      <td align="left">Bio Regex + TF-IDF</td>
      <td align="left">XGBoost</td>
      <td align="left">0.7877</td>
      <td align="left">0.9020</td>
      <td align="left">0.4804</td>
      <td align="left">0.7673</td>
      <td align="left">0.25</td>
    </tr>
    <tr>
      <td align="left">MiniLM (PCA 12)</td>
      <td align="left">XGBoost (<code>xgb_v4</code>)</td>
      <td align="left">0.8377</td>
      <td align="left">0.8971</td>
      <td align="left">0.5083</td>
      <td align="left">0.7781</td>
      <td align="left">0.20</td>
    </tr>
    <tr>
      <td align="left"><b>3-Model Ens.</b></td>
      <td align="left"><b>XGB + LGB + Cat (<code>ens_v4</code>)</b></td>
      <td align="left"><b>0.8397</b></td>
      <td align="left"><b>0.9118</b></td>
      <td align="left"><b>0.5054</b></td>
      <td align="left"><b>0.7855</b></td>
      <td align="left"><b>0.20</b></td>
    </tr>
  </tbody>
</table>

</div>

---

## Final Models

* **Primary Production Model (`ensemble_v4`):** Soft-voting `VotingClassifier` combining `XGBClassifier` (`0.4`), `LGBMClassifier` (`0.3`), and `CatBoostClassifier` (`0.3`) on `num_features_v3` + `all-MiniLM-L6-v2` embeddings (`PCA(12)` fit inside each CV fold).
  * **Mean PR AUC:** `0.8397` (folds: `0.804` – `0.917`)
  * **Recommended Threshold (`0.20`):** `0.9118` Recall | `0.5054` Precision | `0.7855` F2-Score
* **Lightweight Runner-Up (`xgb_v4`):** Regularized `XGBClassifier` on the exact same feature pipeline.
  * **Mean PR AUC:** `0.8377`
  * **Peak F2 (`threshold = 0.40`):** `0.8480` Recall | `0.6179` Precision | `0.7892` F2-Score



## Features Used

* **Core Metadata:** `bio_length`, `postsCount`, `username_digit_ratio`, `username_length`, `following_follower_ratio`, `joinedRecently`, `has_external_url`, `follower_following_ratio`, `followersCount`
* **Engineered Behavioral Features:** `is_ghost_account`, `bio_to_posts_ratio`, `posts_per_network`
* **Bio Text Features:** `bio_has_link_mention`, `bio_has_contact`, `bio_has_promo_words`, `bio_newline_count`
* **Semantic Embeddings:** 384-dim `sentence-transformers/all-MiniLM-L6-v2` vectors reduced to 12 components via in-fold `PCA`


## Data Information

The data was scraped by me manually and also labelled by me. The data is not available publically due to several reasons although you can contact me through any available means on my profile for dataset.
