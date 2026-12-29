# 🚀 Machine Learning Journey

Welcome to my Machine Learning Journey repository! Here, I document my progress, experiments, implementations, and end-to-end projects as I learn machine learning — from foundational Supervised and Unsupervised algorithms to Deep Learning with PyTorch.

---

## 📂 Repository Structure

```text
Machine-learning-journey/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── 01_supervised_learning/
│   ├── 01_regression/
│   │   ├── linear_regression_insurance/
│   │   │   ├── insurance.csv                      # Medical insurance cost dataset (1,338 records)
│   │   │   └── insurance_linear_regression.ipynb  # Multiple Linear Regression & R² evaluation
│   │   ├── decision_tree_regressor.ipynb          # Diabetes Regression, overfitting & pruning
│   │   └── svr_diabetes.ipynb                     # Support Vector Regression (SVR, LinearSVR & GridSearchCV)
│   │
│   ├── 02_classification/
│   │   ├── heart_disease/
│   │   │   ├── 1-heart.csv                        # Heart disease clinical dataset (303 records)
│   │   │   ├── logistic_regression_heart.ipynb    # Logistic Regression & StandardScaler comparison
│   │   │   ├── gaussian_naive_bayes_heart.ipynb   # Probabilistic classification using GaussianNB
│   │   │   └── knn_heart_pipeline.ipynb           # KNN, GridSearchCV & Scikit-Learn Pipelines
│   │   ├── employee_turnover_regularization/
│   │   │   ├── employee_turnover.csv              # Employee attrition dataset (1,350 records)
│   │   │   └── l1_l2_regularization.ipynb         # Logistic Regression with L1 (Lasso) & L2 (Ridge)
│   │   ├── decision_tree_titanic.ipynb            # Titanic Classification, Pre-Pruning & CCP Post-Pruning
│   │   └── svc_iris.ipynb                         # Support Vector Classifier (Kernels & C-tuning)
│   │
│   └── 03_ensemble_learning/
│       ├── random_forest_bagging_titanic.ipynb    # Random Forest (OOB Score) & Bagging on Titanic
│       ├── bagging_svc.ipynb                      # BaggingClassifier with Pipeline(StandardScaler + SVC)
│       ├── bagging_svr.ipynb                      # BaggingRegressor with Pipeline(StandardScaler + SVR)
│       ├── adaboost_classifier.ipynb              # AdaBoostClassifier on synthetic data
│       ├── gradient_boosting.ipynb                # GradientBoostingRegressor & GradientBoostingClassifier
│       └── voting_and_stacking.ipynb              # Heterogeneous Ensembles (Voting & Stacking)
│
├── 02_unsupervised_learning/
│   ├── kmeans_clustering.ipynb                    # K-Means, Elbow Method, KneeLocator & Silhouette Score
│   ├── hierarchical_clustering_iris.ipynb         # Agglomerative Clustering & Ward Dendrogram on Iris
│   ├── dbscan_moons.ipynb                         # Density-based clustering (DBSCAN vs K-Means on moons)
│   ├── pca_iris.ipynb                             # Principal Component Analysis (4D → 2D) on Iris
│   └── anomaly_detection/
│       ├── thyroid_dataset.csv                    # Thyroid medical outlier dataset (6,916 records)
│       ├── dbscan_outliers.ipynb                  # DBSCAN outlier detection on noisy moons
│       └── isolation_forest_thyroid.ipynb         # Isolation Forest anomaly detection & PCA visualization
│
├── 03_deep_learning/
│   ├── 01_pytorch_perceptron.ipynb                # PyTorch CUDA setup & single artificial neuron (nn.Linear)
│   ├── ANN/
│   │   ├── powerplant_data.csv                    # Combined cycle power plant dataset (9,568 records)
│   │   ├── DateFruit_Dataset.csv                  # Date fruit morphological dataset (898 records, 7 classes)
│   │   ├── ANN_Model.pt                           # Saved best PyTorch ANN Regressor weights
│   │   ├── ANN_Regressor.ipynb                    # PyTorch ANN Regression (100 epochs, MSE & LinearRegression comparison)
│   │   └── ANN_Clf.ipynb                          # PyTorch Multi-Class ANN Classifier (CrossEntropyLoss & 92.59% Acc)
│   ├── CNN/
│   │   └── CIFAR.ipynb                            # PyTorch 3-block CNN on CIFAR-10 (CUDA training & 75.63% Acc)
│   └── RNN/
│       ├── IMDB Dataset.csv                       # IMDB 50k movie reviews dataset (49,582 unique)
│       ├── lstm_sentiment.pth                     # Saved PyTorch LSTM state_dict weights (24.07 MB)
│       ├── lstm_vocab.pkl                         # Pickled 48,260-token training vocabulary
│       ├── SentimentAnalysis_RNN.ipynb            # NLP preprocessing, TF-IDF (5k) & PyTorch RNN (86.08% Acc)
│       └── SentimentAnalysis_LSTM.ipynb           # Token vocab (48,260), Packed LSTM, saved weights & 88.38% Acc
│
└── 04_projects/
    ├── house_price_prediction/
    │   ├── HousePricePrediction.csv               # House pricing dataset (2,919 records)
    │   └── house_price_eda_regression.ipynb       # EDA, imputation, IQR outliers & Linear Regression
    ├── iris_species_benchmark/
    │   ├── Iris.csv                               # Iris flower dataset (150 records)
    │   └── iris_pipeline_comparison.ipynb         # Multi-class Pipelines (LogReg, KNN, GaussianNB)
    ├── shopsmart_ecommerce_churn/
    │   ├── shop_smart_ecommerce.csv               # E-commerce sessions dataset (12,330 records)
    │   └── shopsmart_decision_tree.ipynb          # Imbalanced classification, EDA & F1-score tuning
    ├── novagen_health_risk_benchmark/
    │   ├── novagen_dataset.csv                    # Health & lifestyle dataset (9,549 records)
    │   └── novagen_9_model_benchmark.ipynb        # 9-model classification benchmark & leaderboard
    ├── smartcart_customer_segmentation/
    │   ├── smartcart_customers.csv                # Customer personality & spending dataset (2,240 records)
    │   └── smartcart_clustering.ipynb             # End-to-end segmentation: EDA, PCA, K-Means/Agglomerative & Persona Profiling
    ├── DogVsCat_Pred/
    │   └── cat_dog_pred.ipynb                     # 4-block CNN with BatchNorm2d, Dropout & Augmentation (87.51% Acc)
    └── HandwrittenDigitClf/
        ├── cnn_digit.pth                          # Saved MNIST PyTorch CNN weights (1.49 MB)
        ├── CNN.ipynb                              # 3-block PyTorch CNN on MNIST (98.80% Test Acc)
        └── RNN.ipynb                              # Sequence-based PyTorch RNN on MNIST (96.55% Test Acc)
```

---

## 📌 Topics & Implementations

## 01. Supervised Learning

### A. Regression ([`01_regression/`](./01_supervised_learning/01_regression/))

#### 1. Medical Insurance Cost Prediction (Multiple Linear Regression)
- **Folder:** [`linear_regression_insurance/`](./01_supervised_learning/01_regression/linear_regression_insurance/)
- **Notebook:** [`insurance_linear_regression.ipynb`](./01_supervised_learning/01_regression/linear_regression_insurance/insurance_linear_regression.ipynb)
- **Dataset:** `insurance.csv` (1,338 records: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`)
- **Key Steps:** Seaborn EDA (`bmi` vs. `charges` by `smoker`), binary encoding, 80/20 train-test split, `LinearRegression`, and evaluation via $R^2$ and Adjusted $R^2$.

#### 2. Diabetes Progression (Decision Tree Regression & Pruning)
- **Notebook:** [`decision_tree_regressor.ipynb`](./01_supervised_learning/01_regression/decision_tree_regressor.ipynb)
- **Dataset:** Scikit-Learn Diabetes dataset (`load_diabetes`, 10 numerical features)
- **Key Results (70/30 Split):**
  - **Unpruned `DecisionTreeRegressor()`:** Memorized training data (`MSE train: 0.0`, `R² train: 1.0`) and overfit badly (`MSE test: 5970.66`, `R² test: -0.106`).
  - **Pre-Pruned (`max_depth=7`, `min_samples_leaf=20`):** Reduced overfitting and improved generalization (`MSE test: 3177.66`, `R² test: 0.411`). Visualized both trees via `plot_tree()`.

#### 3. Diabetes Progression (Support Vector Regression)
- **Notebook:** [`svr_diabetes.ipynb`](./01_supervised_learning/01_regression/svr_diabetes.ipynb)
- **Dataset:** Scikit-Learn Diabetes dataset (`load_diabetes`, 442 records, 70/30 split) with target standardization (`StandardScaler` on `y`).
- **Key Results:**
  - **Kernel Comparison (`SVR`):** RBF (`Test R²: 0.4884`) ⭐ > Linear (`0.4434`) > Polynomial (`0.2420`).
  - **`GridSearchCV` (5-fold CV):** Best params `C=10, epsilon=0.1, kernel='linear'` → Test $R^2$: **0.4744**.
  - **`LinearSVR` (`C=10, epsilon=0.1`):** Test $R^2$: **0.4746**.

---

### B. Classification ([`02_classification/`](./01_supervised_learning/02_classification/))

#### 1. Heart Disease Classification & Preprocessing ([`heart_disease/`](./01_supervised_learning/02_classification/heart_disease/))
- **Dataset:** `1-heart.csv` (303 records, 14 clinical attributes, 80/20 split, `random_state=42`).
- **Logistic Regression & Standardization ([`logistic_regression_heart.ipynb`](./01_supervised_learning/02_classification/heart_disease/logistic_regression_heart.ipynb)):**
  - Applied `fit_transform()` on `X_train` and `transform()` on `X_test` to prevent data leakage.
  - **Unscaled:** Accuracy: **88.52%** | Precision: 87.88% | Recall: 90.62% | F1: 89.23%
  - **Standardized:** Accuracy: **85.25%** | Precision: 87.10% | Recall: 84.38% | F1: 85.71%
- **Gaussian Naive Bayes ([`gaussian_naive_bayes_heart.ipynb`](./01_supervised_learning/02_classification/heart_disease/gaussian_naive_bayes_heart.ipynb)):**
  - Probabilistic classification (`GaussianNB`): Accuracy: **86.89%** | Precision: **90.00%** | Recall: **84.38%**.
- **KNN, `GridSearchCV` & ML Pipelines ([`knn_heart_pipeline.ipynb`](./01_supervised_learning/02_classification/heart_disease/knn_heart_pipeline.ipynb)):**
  - Tuned $k \in [5, 7, 9, 13]$ on scaled features; **$k = 7$** achieved **91.80%** accuracy (Precision: 93.55%, Recall: 90.62%).
  - Automated 5-fold `GridSearchCV` over 14 $k$ values ([3–31]) optimizing recall, and bundled `StandardScaler` + `KNeighborsClassifier` inside a leakage-free Scikit-Learn `Pipeline` (`knn__n_neighbors = 27`).

#### 2. Employee Turnover Regularization ([`employee_turnover_regularization/`](./01_supervised_learning/02_classification/employee_turnover_regularization/))
- **Notebook:** [`l1_l2_regularization.ipynb`](./01_supervised_learning/02_classification/employee_turnover_regularization/l1_l2_regularization.ipynb)
- **Dataset:** `employee_turnover.csv` (1,350 records, 16 features, 80/20 split)
- **Regularization Comparison:**
  - **Baseline Logistic Regression:** Accuracy: **85.93%** (F1: 0.84)
  - **L1 Lasso (`C=0.5`, `liblinear`):** Accuracy: **87.04%** (F1: **0.86** — ⭐ Top Performer)
  - **L2 Ridge (`C=1.0`):** Accuracy: **85.93%** (F1: 0.84)

#### 3. Titanic Survival (Decision Tree Classification & Pruning)
- **Notebook:** [`decision_tree_titanic.ipynb`](./01_supervised_learning/02_classification/decision_tree_titanic.ipynb)
- **Dataset:** Titanic via Seaborn (891 records, 67/33 split), imputed with `SimpleImputer` and encoded with `LabelEncoder`.
- **Key Results:**
  - **Baseline Decision Tree:** **74.58%** accuracy (overfit).
  - **Pre-Pruning:** Tuned `max_depth` (`81.69%` at depth=3; `82.37%` at depth=8) and `min_samples_split`.
  - **Post-Pruning (Cost Complexity Pruning):** Computed `cost_complexity_pruning_path()` (`best_alpha ≈ 0.00179`, **82.37%** accuracy); built clean final model with `ccp_alpha` + `max_depth=4` (**81.02%**).

#### 4. Iris Species Classification (Support Vector Classifier)
- **Notebook:** [`svc_iris.ipynb`](./01_supervised_learning/02_classification/svc_iris.ipynb)
- **Dataset:** Iris (`load_iris`, 150 records, 67/33 stratified split, `StandardScaler`).
- **Kernel Comparison:** **Linear (`96.00%`, ⭐ Best)** > RBF (`94.00%`) = Sigmoid (`94.00%`) > Polynomial (`90.00%`).
- **Regularization Tuning (`C` in `[0.5, 1, 2, 3, 4, 5]`):** `C = 1, 4, 5` achieved **94.00%**, `C = 0.5, 2, 3` achieved **92.00%**.

---

### C. Ensemble Learning ([`03_ensemble_learning/`](./01_supervised_learning/03_ensemble_learning/))

- **Random Forest & Bagging on Titanic ([`random_forest_bagging_titanic.ipynb`](./01_supervised_learning/03_ensemble_learning/random_forest_bagging_titanic.ipynb)):**
  - Decision Tree (`max_depth=4`): `82.46%` test accuracy (`84.75%` train).
  - Random Forest (`n_estimators=501`, `oob_score=True`, `max_depth=4`): OOB Score **82.18%** | Test Accuracy **81.72%**.
  - Bagging Classifier (`n_estimators=201`): `77.24%` (`DecisionTreeClassifier` base) and `79.85%` (`LogisticRegression` base).
- **Bagging with SVM/SVR ([`bagging_svc.ipynb`](./01_supervised_learning/03_ensemble_learning/bagging_svc.ipynb) & [`bagging_svr.ipynb`](./01_supervised_learning/03_ensemble_learning/bagging_svr.ipynb)):**
  - `BaggingClassifier` + `SVC` on Iris: **92.00%** vs. **94.00%** single `SVC`.
  - `BaggingRegressor` + `SVR` on Diabetes: **0.1655** test $R^2$ vs. **0.4884** single `SVR`.
  - **Key Insight:** Low-variance models like SVM/SVR generally do not benefit from bagging compared to high-variance Decision Trees.
- **AdaBoost Classifier ([`adaboost_classifier.ipynb`](./01_supervised_learning/03_ensemble_learning/adaboost_classifier.ipynb)):**
  - `AdaBoostClassifier(n_estimators=50, learning_rate=1.0)` on synthetic data (1,000 samples, 70/30 split) → Train: **91.57%** | Test: **85.67%**.
- **Gradient Boosting ([`gradient_boosting.ipynb`](./01_supervised_learning/03_ensemble_learning/gradient_boosting.ipynb)):**
  - `GradientBoostingRegressor` (`make_regression`, 2,000 samples): **$R^2 = 0.9616$**.
  - `GradientBoostingClassifier` (`make_classification`, 1,000 samples): **93.00%** accuracy.
- **Heterogeneous Ensembles ([`voting_and_stacking.ipynb`](./01_supervised_learning/03_ensemble_learning/voting_and_stacking.ipynb)):**
  - Combined `LogisticRegression`/`LinearRegression`, `SVC`/`SVR`, and `DecisionTree`:
  - `VotingClassifier`: Train **93.43%** | Test **90.91%**.
  - `StackingClassifier`: Train **97.46%** | Test **95.15%** (⭐ Outperformed Voting).
  - Also implemented `VotingRegressor` and `StackingRegressor`.

---

## 02. Unsupervised Learning ([`02_unsupervised_learning/`](./02_unsupervised_learning/))

- **K-Means Clustering ([`kmeans_clustering.ipynb`](./02_unsupervised_learning/kmeans_clustering.ipynb)):**
  - Clustered 2,000 synthetic 2D blobs (`make_blobs`, 4 centers) and determined optimal $k$ using the **Elbow Method (WCSS)**, automated `kneed.KneeLocator` (**`Best k = 4`**), and **Silhouette Score** ($k = 2 \dots 20$).
- **Hierarchical Clustering ([`hierarchical_clustering_iris.ipynb`](./02_unsupervised_learning/hierarchical_clustering_iris.ipynb)):**
  - Standardized Iris features, plotted a Ward linkage **Dendrogram** (`scipy.cluster.hierarchy.linkage`), and fitted `AgglomerativeClustering(n_clusters=3)`.
- **DBSCAN Clustering ([`dbscan_moons.ipynb`](./02_unsupervised_learning/dbscan_moons.ipynb)):**
  - Compared `KMeans` (`k=4` via `KneeLocator`) vs. `DBSCAN(eps=0.25, min_samples=10)` on standardized `make_moons` (1,000 samples), demonstrating DBSCAN's strength on non-convex crescent clusters.
- **Principal Component Analysis ([`pca_iris.ipynb`](./02_unsupervised_learning/pca_iris.ipynb)):**
  - Reduced standardized Iris data from 4D to 2D via `PCA(n_components=2)`, preserving **95.81%** cumulative variance (`PC1 = 72.96%`, `PC2 = 22.85%`), inspected component loadings, and plotted 2D projections.
- **Anomaly & Outlier Detection ([`anomaly_detection/`](./02_unsupervised_learning/anomaly_detection/)):**
  - [`dbscan_outliers.ipynb`](./02_unsupervised_learning/anomaly_detection/dbscan_outliers.ipynb): Isolated dense clusters from `-1` noise/outlier points using `DBSCAN(eps=0.25, min_samples=4)` on noisy moons (500 samples).
  - [`isolation_forest_thyroid.ipynb`](./02_unsupervised_learning/anomaly_detection/isolation_forest_thyroid.ipynb): Applied `StandardScaler` + `IsolationForest(n_estimators=100, random_state=42)` on `thyroid_dataset.csv` (6,916 records, 21 features) and visualized anomalies vs. inliers in 2D via `PCA`.

---

## 03. Deep Learning ([`03_deep_learning/`](./03_deep_learning/))

- **PyTorch Setup & Single Perceptron ([`01_pytorch_perceptron.ipynb`](./03_deep_learning/01_pytorch_perceptron.ipynb)):**
  - Verified **PyTorch (`2.7.1+cu118`)** with CUDA GPU acceleration (`NVIDIA GeForce RTX 4050 Laptop GPU`).
  - Built a single linear neuron using `nn.Linear(in_features=3, out_features=1)` (`torch.manual_seed(42)`).
  - Ran a forward pass on input tensor `[1.0, 2.0, 3.0]` (`output = 1.5244`) and manually verified $y = W \cdot x + b$ via `neuron.weight @ inputs + neuron.bias`.
- **Artificial Neural Network Regressor ([`ANN/ANN_Regressor.ipynb`](./03_deep_learning/ANN/ANN_Regressor.ipynb)):**
  - **Dataset:** [`powerplant_data.csv`](./03_deep_learning/ANN/powerplant_data.csv) (9,568 records; features: `AT`, `V`, `AP`, `RH`; target: `PE` energy output).
  - **Architecture & Training:** `4 → 6 (ReLU) → 6 (ReLU) → 1 (ReLU)` trained for **100 epochs** (`batch_size=32`, `nn.MSELoss()`, `optim.Adam()`), saving the best model weights to [`ANN_Model.pt`](./03_deep_learning/ANN/ANN_Model.pt) and plotting loss curves.
  - **Evaluation & Benchmark:**
    - **ANN Regressor:** Train MSE: **20.35** | Test MSE: **19.27** | Test $R^2$: **0.9335** (⭐ **Outperformed Linear Regression**)
    - **Linear Regression Baseline:** $R^2$: **0.9244**
- **Artificial Neural Network Multi-Class Classifier ([`ANN/ANN_Clf.ipynb`](./03_deep_learning/ANN/ANN_Clf.ipynb)):**
  - **Dataset:** [`DateFruit_Dataset.csv`](./03_deep_learning/ANN/DateFruit_Dataset.csv) (898 records, 34 morphological/color/texture features across 7 date fruit classes).
  - **Pipeline & Architecture:** `LabelEncoder`, 67/33 split, `StandardScaler`, `DataLoader(batch_size=32)`, and `ANN_Clf(nn.Module)` (`34 → 64 (ReLU) → 64 (ReLU) → 7 Logits`) trained for **100 epochs** with `nn.CrossEntropyLoss()` and `optim.Adam()`.
  - **Performance (`torch.softmax` + `argmax` on 297 test samples):** Test Accuracy: **92.59%** | Macro Avg F1: **0.91** | Weighted Avg F1: **0.93**.
- **Convolutional Neural Networks — CIFAR-10 Image Classification ([`CNN/CIFAR.ipynb`](./03_deep_learning/CNN/CIFAR.ipynb)):**
  - **Dataset & Preprocessing:** CIFAR-10 (10,000 test RGB `32×32` images across 10 classes) loaded via `torchvision.datasets.CIFAR10` and `DataLoader(batch_size=64)` with `ToTensor()` and channel normalization `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.
  - **CNN Architecture (`nn.Module`):**
    - 3 Conv blocks: `Conv2d(3→32)` → `Conv2d(32→64)` → `Conv2d(64→128)` (each `kernel_size=3`, `padding=1`, `ReLU`, and `MaxPool2d(2, 2)`).
    - Classifier head: Flatten (`4×4×128 = 2048`) → `Linear(2048→256)` + `ReLU` → `Linear(256→10)`.
  - **GPU Training & Evaluation:** Trained on CUDA for **10 epochs** (`CrossEntropyLoss`, `Adam`; training loss dropped from `1.2172` → `0.1493`), achieving **75.63%** test accuracy (`7,563 / 10,000` correct) and **1.0481** average test loss, with an Accuracy vs. Error Rate bar chart.
- **Recurrent Neural Networks & NLP — IMDB Sentiment Analysis:**
  - **Dataset:** [`IMDB Dataset.csv`](./03_deep_learning/RNN/IMDB%20Dataset.csv) (50,000 movie reviews; `49,582` unique records after dropping 418 duplicates, zero missing values).
  - **RNN Sentiment Classifier ([`RNN/SentimentAnalysis_RNN.ipynb`](./03_deep_learning/RNN/SentimentAnalysis_RNN.ipynb)):**
    - **NLP Preprocessing & Vectorization:** Lowercasing, regex cleanup (URLs, punctuation, HTML tags), **NLTK** tokenization/stopwords & `PorterStemmer` stemming, `LabelEncoder`, and `TfidfVectorizer(max_features=5000)` with a 67/33 train/test split (`DataLoader`, `batch_size=64`).
    - **PyTorch RNN Architecture & Evaluation:** Custom `RNN(nn.Module)` (`nn.RNN` with `hidden_size=128`, `num_layers=1` + `nn.Linear(128, 1)`) trained for `10` epochs (`BCELoss`, `Adam`, `torch.sigmoid`), achieving **86.08%** test accuracy.
  - **LSTM Sentiment Classifier ([`RNN/SentimentAnalysis_LSTM.ipynb`](./03_deep_learning/RNN/SentimentAnalysis_LSTM.ipynb)):**
    - **Vocabulary, Persistence & Sequence Pipeline:** Built and pickled a `48,260`-token training vocabulary ([`lstm_vocab.pkl`](./03_deep_learning/RNN/lstm_vocab.pkl); `<PAD>: 0`, `<UNK>: 1`, min frequency `>= 2`), encoded reviews after a stratified 67/33 split (`stratify=y`), and batched variable-length reviews via `TextDataset` and `collate_batch` (`pad_sequence`, `batch_size=64`).
    - **Packed PyTorch LSTM & Saved Weights:** `LSTM(nn.Module)` with `nn.Embedding(48260, 128, padding_idx=0)` → `pack_padded_sequence` → `nn.LSTM(128, 128, batch_first=True)` → `nn.Linear(128, 1)`, trained for `10` epochs (`BCEWithLogitsLoss`, `Adam` at `lr=0.001`, `clip_grad_norm_(max_norm=1.0)`; epoch loss dropped `0.5395` → `0.0221`), with weights saved/reloaded via [`lstm_sentiment.pth`](./03_deep_learning/RNN/lstm_sentiment.pth).
    - **Evaluation & Visualization (`16,363` test reviews):** Achieved **88.38% Accuracy**, **88.35% Precision**, **88.53% Recall**, and **88.44% F1 Score** (vs. `86.08%` baseline RNN accuracy), visualized with a Seaborn Confusion Matrix heatmap and evaluation metrics bar chart.

---

## 04. End-to-End Projects ([`04_projects/`](./04_projects/))

### 1. House Price Prediction (Advanced Regression & EDA)
- **Folder:** [`house_price_prediction/`](./04_projects/house_price_prediction/)
- **Notebook:** [`house_price_eda_regression.ipynb`](./04_projects/house_price_prediction/house_price_eda_regression.ipynb)
- **Dataset:** `HousePricePrediction.csv` (2,919 records)
- **Highlights:** Missing value handling (`MSZoning`, `Exterior1st`, `BsmtFinSF2`, `TotalBsmtSF`), IQR outlier analysis, `pd.get_dummies` one-hot encoding, 80/20 split, `LinearRegression` ($R^2 \approx 0.62$, Adjusted $R^2 \approx 0.56$), and actual vs. predicted scatter visualization.

### 2. Iris Species Pipeline Benchmark
- **Folder:** [`iris_species_benchmark/`](./04_projects/iris_species_benchmark/)
- **Notebook:** [`iris_pipeline_comparison.ipynb`](./04_projects/iris_species_benchmark/iris_pipeline_comparison.ipynb)
- **Dataset:** `Iris.csv` (150 records, 3 classes)
- **Highlights:** `LabelEncoder`, stratified 80/20 split (`stratify=y`), and 5-fold `GridSearchCV` + `Pipeline`:
  - **Gaussian Naive Bayes (`GaussianNB`):** **96.67%** accuracy | Macro F1: **0.97** (⭐ Top Performer)
  - **Logistic Regression (`Pipeline` + `StandardScaler`):** **93.33%** accuracy | Macro F1: **0.93**
  - **KNN (`Pipeline` + `GridSearchCV`):** **93.33%** accuracy | Macro F1: **0.93**

### 3. ShopSmart E-Commerce Purchase Prediction (Imbalanced Classification)
- **Folder:** [`shopsmart_ecommerce_churn/`](./04_projects/shopsmart_ecommerce_churn/)
- **Notebook:** [`shopsmart_decision_tree.ipynb`](./04_projects/shopsmart_ecommerce_churn/shopsmart_decision_tree.ipynb)
- **Dataset:** `shop_smart_ecommerce.csv` (12,330 sessions; ~84.53% False vs. ~15.47% True)
- **Highlights:** Full EDA (histograms, countplots, correlation heatmap), stratified 80/20 split, and F1-score tuning across `max_depth` $[2 \dots 10]$: baseline `F1 = 0.512` → optimal **`max_depth = 3`** boosted **`F1 = 0.626`**.

### 4. NovaGen Health Risk Prediction (9-Model Benchmark)
- **Folder:** [`novagen_health_risk_benchmark/`](./04_projects/novagen_health_risk_benchmark/)
- **Notebook:** [`novagen_9_model_benchmark.ipynb`](./04_projects/novagen_health_risk_benchmark/novagen_9_model_benchmark.ipynb)
- **Dataset:** `novagen_dataset.csv` (9,549 records, 22 health/lifestyle features, 67/33 stratified split, `StandardScaler`)
- **Leaderboard (Ranked by Testing Accuracy):**

| Rank | Model | Train Accuracy | Test Accuracy | Macro F1 | Verdict |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 **1** | **Gradient Boosting (`n_estimators=250, lr=0.1, max_depth=3`)** | 94.78% | **94.07%** | **0.94** | **Best Model** — highest accuracy (+3.97% over 2nd) & minimal overfitting |
| 🥈 **2** | **Stacking Classifier (`LR + KNN + RF`)** | 90.68% | **90.10%** | **0.90** | **Best Meta-Ensemble** — improves over all three base models |
| 🥉 **3** | **K-Nearest Neighbors (`n_neighbors=15`)** | 90.62% | **89.82%** | **0.90** | **Best Single Base Model** — strong non-linear local boundary fit |
| 4 | **Voting Classifier (`Hard Voting: LR + KNN + RF`)** | 87.15% | **86.80%** | **0.87** | Solid ensemble gain over `LR`/`RF`, slightly held back by majority vote |
| 5 | **AdaBoost (`n_estimators=50, lr=1.0`)** | 82.84% | **82.39%** | **0.82** | Modest boost over shallow tree, underfits compared to Gradient Boosting |
| 6 | **Random Forest (`n_estimators=301, max_depth=3`)** | 82.80% | **82.30%** | **0.82** | Strong class-1 recall (0.90), constrained by `max_depth=3` |
| 7 | **Logistic Regression (`liblinear`)** | 81.79% | **81.50%** | **0.81** | Stable linear baseline with lowest train-test gap (0.29%) |
| 8 | **Gaussian Naive Bayes (`GaussianNB`)** | 81.07% | **80.43%** | **0.80** | Fast baseline, limited by feature-independence assumption |
| 9 | **Decision Tree (`max_depth=3`)** | 80.96% | **80.20%** | **0.80** | Underfits complex 22-feature interactions due to shallow depth |

### 5. SmartCart Customer Segmentation (PCA, K-Means & Hierarchical Clustering)
- **Folder:** [`smartcart_customer_segmentation/`](./04_projects/smartcart_customer_segmentation/)
- **Notebook:** [`smartcart_clustering.ipynb`](./04_projects/smartcart_customer_segmentation/smartcart_clustering.ipynb)
- **Dataset:** `smartcart_customers.csv` (2,240 customer records, 22 raw features)
- **Highlights:**
  - Mean imputation for 24 missing `Income` entries and domain feature engineering (`Age`, `Cust_Tenure`, `Total_spending`, `Total_child`).
  - Categorical consolidation (`Education` & `Marital_Status`) and pruning to 15 clean columns.
  - **Outlier Detection & Removal:** Visualized distributions with `sns.pairplot` and filtered 4 extreme outliers (`Age < 100`, `Income < 600,000`), reducing rows from `2,240` to `2,236`.
  - **Correlation Analysis, Encoding & Scaling:** Plotted correlation heatmap, applied `OneHotEncoder` (expanding to 18 features), and standardized with `StandardScaler`.
  - **2D & 3D PCA Dimensionality Reduction:** Reduced 18 features to 2D (**34.55%** variance) and 3D (**44.95%** variance).
  - **Optimal $k$ Selection:** Evaluated WCSS (`KneeLocator` → `Best k = 3`) and Silhouette Score ($k = 2 \dots 10$) on a dual-axis comparison plot, selecting **`k = 5`** near the curve intersection.
  - **Customer Segmentation Modeling:** Fitted both **`KMeans(n_clusters=5)`** and **`AgglomerativeClustering(n_clusters=5)`** on 3D `X_pca` and visualized the 5 customer clusters in 3D scatter plots.
  - **Cluster Profiling & Customer Personas:** Visualized cluster sizes (`countplot`) and `Income` vs. `Total_spending` (`scatterplot`), then analyzed `groupby("cluster").mean()` across all 5 segments:
    - **Cluster 0 (Affluent Married Spenders):** High income (`~$73.1k`), highest spend (`~$1,237`), low children (`0.42`), 100% married.
    - **Cluster 1 (Budget-Conscious Singles):** Lower income (`~$36.9k`), low spend (`~$157`), higher web visits (`6.57/mo`), 100% single.
    - **Cluster 2 (Affluent Responsive Singles):** High income (`~$71.0k`), high spend (`~$1,195`), highest campaign response (`32.7%`), 100% single.
    - **Cluster 3 (Low-Income Married Families):** Lowest income (`~$34.7k`), lowest spend (`~$117`), lowest campaign response (`6.2%`), 100% married.
    - **Cluster 4 (Deal-Seeking PostGrad Veterans):** Mid-upper income (`~$55.5k`), moderate spend (`~$636`), highest tenure (`405 days`) & deal purchases (`3.96`), `88.2%` PostGraduate.

### 6. Dogs vs. Cats Image Classification (Regularized PyTorch CNN)
- **Folder:** [`DogVsCat_Pred/`](./04_projects/DogVsCat_Pred/)
- **Notebook:** [`cat_dog_pred.ipynb`](./04_projects/DogVsCat_Pred/cat_dog_pred.ipynb)
- **Dataset:** Microsoft Cats vs. Dogs (`PetImages/`, 24,959 RGB images across 2 classes; stored locally in `Data/PetImages/` and gitignored due to 824 MB size)
- **Highlights:**
  - **Leakage-Free Augmentation & Split:** 80/10/10 split (`19,967` train / `2,495` val / `2,497` test) using separate `ImageFolder` + `Subset` mappings so `RandomHorizontalFlip(p=0.5)` applies strictly to training data while validation/test use clean `Resize((128, 128))`.
  - **4-Block Regularized CNN (`nn.Module`):** `Conv2d(3→32→64→128→256)` with **`BatchNorm2d`**, `ReLU`, and `MaxPool2d(2, 2)`, followed by `Flatten` → `Linear(16384→256)` → `ReLU` → **`Dropout(0.5)`** → `Linear(256→2)`.
  - **CUDA Training & Evaluation (10 Epochs, `CrossEntropyLoss`, `Adam`):**
    - Train loss dropped from `0.5962` → `0.2230`; peak validation accuracy reached **`90.26%`** (Epoch 9).
    - **Final Test Accuracy:** **`87.51%`** (`2,185 / 2,497` correct predictions).

### 7. Handwritten Digit Classification — MNIST (PyTorch CNN & RNN Comparison)
- **Folder:** [`HandwrittenDigitClf/`](./04_projects/HandwrittenDigitClf/)
- **Notebooks:** [`CNN.ipynb`](./04_projects/HandwrittenDigitClf/CNN.ipynb) | [`RNN.ipynb`](./04_projects/HandwrittenDigitClf/RNN.ipynb)
- **Dataset:** PyTorch `torchvision.datasets.MNIST` (`60,000` train / `10,000` test, `28×28` grayscale digits across `10` classes `0–9`; auto-downloaded into gitignored `data/`) normalized with `Normalize((0.5,), (0.5,))` (`batch_size=64`).
- **CNN Model & Persistence ([`CNN.ipynb`](./04_projects/HandwrittenDigitClf/CNN.ipynb)):**
  - **Architecture:** 3 Conv blocks (`Conv2d(1→32)` → `Conv2d(32→64)` → `Conv2d(64→128)` with `kernel_size=3`, `padding=1`, `ReLU`, `MaxPool2d(2, 2)`) → Flatten (`128×3×3 = 1152`) → `Linear(1152→256)` + `ReLU` → `Linear(256→10)`.
  - **Training & Evaluation (10 Epochs, `CrossEntropyLoss`, `Adam`):** Training loss dropped from `0.0399` → `0.0071`; weights saved & reloaded via [`cnn_digit.pth`](./04_projects/HandwrittenDigitClf/cnn_digit.pth). Achieved **98.80% Test Accuracy** (`9,880 / 10,000` correct), **0.9881 Precision**, **0.9880 Recall**, **0.9880 F1 Score**, and **0.0549 Test Loss**, with per-digit `classification_report` and `ConfusionMatrixDisplay`.
- **RNN Digit Classifier ([`RNN.ipynb`](./04_projects/HandwrittenDigitClf/RNN.ipynb)):**
  - **Sequence Formulation & Architecture:** Treats each `28×28` digit image as a sequence of `28` row timesteps (`input_size=28`) fed into `RNN(nn.Module)` (`nn.RNN(28, 128, num_layers=1, batch_first=True)` + `nn.Linear(128, 10)` on the final timestep).
  - **Training & Evaluation (10 Epochs, `CrossEntropyLoss`, `Adam` at `lr=0.001`):** Training loss dropped from `0.8067` → `0.1328`; achieved **96.55% Test Accuracy** (`9,655 / 10,000` correct), **0.9657 Precision**, **0.9655 Recall**, **0.9655 F1 Score**, and **0.1251 Test Loss**, with per-digit `classification_report` and `ConfusionMatrixDisplay` *(CNN leads by `+2.25%` accuracy)*.

---

## 🛠️ Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed.

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/Utkrish26/Machine-leaning-journey.git
   cd Machine-learning-journey
   ```

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. Install required libraries:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

---

## 📈 Learning Roadmap
- [x] Simple & Multiple Linear Regression
- [x] Advanced Linear Regression & Feature Engineering (House Price Prediction)
- [x] Logistic Regression & Binary Classification (Heart Disease Prediction)
- [x] Feature Preprocessing: Standardization with `StandardScaler` (Zero Mean & Unit Variance)
- [x] Regularization Techniques: L1 Lasso & L2 Ridge (Employee Turnover Prediction)
- [x] Naive Bayes Classification (GaussianNB)
- [x] K-Nearest Neighbors (KNN) & Hyperparameter Tuning ($k$)
- [x] Cross-Validation & Grid Search Optimization (`GridSearchCV`)
- [x] Scikit-Learn Pipelines (`Pipeline` with Scaler & Estimator)
- [x] Multi-Class Classification & Stratified Sampling (Iris Flower Prediction)
- [x] Decision Trees & Tree Pruning (Pre-Pruning & Cost Complexity Post-Pruning)
- [x] Decision Tree Regression & Overfitting Control (`max_depth`, `min_samples_leaf`)
- [x] Imbalanced Classification & F1-Score Optimization (ShopSmart E-Commerce)
- [x] Random Forests & Ensemble Learning (Bagging, OOB Score)
- [x] Boosting Algorithms (AdaBoost & Gradient Boosting)
- [x] Heterogeneous Ensembles (Voting & Stacking Classifiers/Regressors)
- [x] Support Vector Machines (SVC & SVR) — Kernels, `LinearSVR`, & `GridSearchCV` Tuning
- [x] End-to-End Multi-Model Benchmarking (NovaGen Health Risk Prediction)
- [x] K-Means Clustering (Elbow Method, `KneeLocator` & Silhouette Score)
- [x] Hierarchical Clustering (Ward Linkage & Dendrograms)
- [x] Density-Based Clustering (`DBSCAN`) & Noise Detection
- [x] Dimensionality Reduction with Principal Component Analysis (`PCA`)
- [x] Anomaly Detection (Isolation Forest + PCA Visualization on Thyroid Dataset)
- [x] Domain Feature Engineering, Outlier Removal, `OneHotEncoder` & 2D/3D PCA (SmartCart Customer Dataset)
- [x] Customer Segmentation Modeling (SmartCart — K-Means & Agglomerative Clustering in 3D PCA)
- [x] Cluster Profiling & Business Persona Insights (SmartCart 5-Segment Analysis)
- [x] Deep Learning Setup & Single Perceptron (`PyTorch`, CUDA & `nn.Linear`)
- [x] PyTorch ANN Architecture & `DataLoader` Pipeline (`ANN_Regressor` on Power Plant Data)
- [x] PyTorch Training Loop, Backpropagation, Model Checkpointing (`ANN_Model.pt`) & Evaluation
- [x] Multi-Class Deep Learning Classification (`CrossEntropyLoss` & Logits on Date Fruit Dataset)
- [x] Convolutional Neural Networks (CNNs) & Computer Vision (PyTorch CIFAR-10 Classification)
- [x] CNN Regularization (`BatchNorm2d`, `Dropout`, Data Augmentation) — Dogs vs. Cats Classifier
- [x] NLP Text Preprocessing & Cleaning Pipeline (Regex, NLTK & `PorterStemmer` on IMDB 50k Reviews)
- [x] Recurrent Neural Networks (PyTorch `nn.RNN` Sentiment Classifier — 86.08% Acc)
- [x] LSTM Sequence Modeling & Vocabulary Embeddings (`nn.Embedding`, `pack_padded_sequence` & `nn.LSTM` — 88.38% Acc)
- [x] Model & Artifact Persistence (`torch.save`/`load_state_dict` & `pickle`) + Handwritten Digit CNN (`98.80%` MNIST Acc)
- [x] Handwritten Digit Sequence Classification with PyTorch RNN (`HandwrittenDigitClf/RNN.ipynb` — 96.55% MNIST Acc)
