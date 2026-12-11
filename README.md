# 🚀 Machine Learning Journey

Welcome to my Machine Learning Journey repository! Here, I document my progress, experiments, implementations, and projects as I learn machine learning from fundamental algorithms to advanced techniques.

---

## 📂 Repository Structure

```text
Machine-Learning-Journey/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── LinearRegression/
│   ├── insurance.csv                # Medical insurance cost dataset
│   └── code.ipynb                   # Implementation of Linear Regression model
│
├── Houseprice Prediction/
│   ├── HousePricePrediction.csv     # House pricing dataset
│   └── Code.ipynb                   # EDA, preprocessing, and Linear Regression
│
├── LogisticRegression/
│   ├── 1-heart.csv                  # Heart disease clinical dataset
│   ├── Code.ipynb                   # Logistic Regression & feature standardization
│   ├── GaussianNaiveBayes.ipynb     # Probabilistic classification using Gaussian NB
│   └── KNN.ipynb                    # KNN classification, GridSearchCV & ML Pipelines
│
├── EmployeePrediction/
│   ├── employee_turnover.csv        # Employee workplace & turnover dataset
│   └── Code.ipynb                   # Logistic Regression with L1 (Lasso) & L2 (Ridge) Regularization
│
├── SpeciesPredictionIrisFlower/
│   ├── Iris.csv                     # Iris flower dataset (3 species)
│   └── code.ipynb                   # Multi-class classification (Logistic Regression, KNN, Naive Bayes)
│
├── DecisionTree/
│   ├── shop_smart_ecommerce.csv     # E-commerce shopper session dataset (12,330 records)
│   ├── DecisionTree_Classifier.ipynb # Titanic Classification, Pre-Pruning & Post-Pruning (CCP)
│   ├── DecisionTree_Regressor.ipynb  # Diabetes Regression, Overfitting Analysis & Pruning
│   └── ShopSmart_E-Commerce.ipynb    # E-Commerce Purchase Prediction, EDA & Imbalanced F1 Tuning
│
├── SVM/
│   ├── svc_implementation.ipynb      # Support Vector Classifier (Kernels & C-parameter tuning)
│   └── SVR_implementation.ipynb      # Support Vector Regression (SVR, LinearSVR & GridSearchCV)
│
├── RandomForest/
│   ├── RF_Classifier.ipynb                  # Random Forest (OOB Score) & Bagging Classifier on Titanic
│   ├── SVC_Bagging.ipynb                    # BaggingClassifier with Pipeline(StandardScaler + SVC)
│   ├── SVR_Bagging.ipynb                    # BaggingRegressor with Pipeline(StandardScaler + SVR)
│   ├── GB_Regg_Classifi_.ipynb              # GradientBoostingRegressor & GradientBoostingClassifier
│   ├── AdaBoost_Classifi.ipynb              # AdaBoostClassifier on synthetic classification data
│   └── Heterogeneous_EnsembleLearning.ipynb # Voting & Stacking (Classifiers and Regressors)
│
├── NovaGen/
│   ├── novagen_dataset.csv                  # Health & lifestyle dataset (9,549 records, 23 columns)
│   └── Code.ipynb                           # 9-model classification benchmark & accuracy comparison
│
├── K-Means Clustering/
│   └── K-Means_Code.ipynb                   # K-Means Clustering, Elbow Method, KneeLocator & Silhouette Score
│
├── HierarchicalClutering/
│   └── HierarchicalClustering.ipynb         # Agglomerative Clustering & Ward Dendrogram on Iris
│
├── DBSCAN_Clustering/
│   └── DBSCAN_Code.ipynb                    # Density-based clustering (DBSCAN vs K-Means on make_moons)
│
├── Anomaly_Detection/
│   ├── thyroid_dataset.csv                  # Thyroid anomaly dataset (6,916 records, 22 columns)
│   ├── DBSCAN.ipynb                         # DBSCAN clustering & outlier detection on noisy moons
│   └── Isolation_Forest.ipynb               # Isolation Forest anomaly detection & PCA visualization
│
├── PCA/
│   └── PCA_iris_dataset.ipynb               # Principal Component Analysis (4D → 2D) on Iris dataset
│
└── SmartCart_Clustering_System/
    ├── smartcart_customers.csv              # Customer personality & spending dataset (2,240 records)
    └── Code.ipynb                           # Data cleaning, feature engineering & preprocessing (WIP)
```

---

## 📌 Projects & Topics Covered

### 1. Medical Insurance Cost Prediction (Linear Regression)
- **Folder:** [`LinearRegression/`](./LinearRegression/)
- **Notebook:** [`code.ipynb`](./LinearRegression/code.ipynb)
- **Dataset:** `insurance.csv` (1,338 records with columns: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`)
- **Objective:** Predict individual medical charges billed by health insurance based on patient attributes.
- **Key Steps:**
  - Exploratory Data Analysis (EDA) using Seaborn scatter plots (`bmi` vs. `charges` colored by `smoker`).
  - Feature selection and categorical mapping (`sex`: female=1, male=0; `smoker`: yes=1, no=0).
  - Train-Test split (80% train, 20% test).
  - Model fitting with Scikit-Learn's `LinearRegression`.
  - Model evaluation using $R^2$ Score and Adjusted $R^2$.

### 2. House Price Prediction (Advanced Regression & EDA)
- **Folder:** [`Houseprice Prediction/`](./Houseprice%20Prediction/)
- **Notebook:** [`Code.ipynb`](./Houseprice%20Prediction/Code.ipynb)
- **Dataset:** `HousePricePrediction.csv` (2,919 records, features including lot area, building type, overall condition, year built, basement area, etc.)
- **Objective:** Predict residential house sale prices based on physical, zoning, and structural features.
- **Key Steps:**
  - In-depth Exploratory Data Analysis & descriptive statistics.
  - Missing value diagnosis and handling (`MSZoning`, `Exterior1st`, `BsmtFinSF2`, `TotalBsmtSF`).
  - Outlier detection using the Interquartile Range (IQR) method on `LotArea` and `SalePrice`.
  - One-hot encoding of categorical features with `pd.get_dummies`.
  - Train-Validation split (80% train, 20% validation).
  - Model fitting with Scikit-Learn's `LinearRegression`.
  - Model evaluation using $R^2$ Score (~0.62) and Adjusted $R^2$ (~0.56).
  - Scatter plot visualization of actual vs. predicted house prices with reference regression line.

### 3. Heart Disease Classification & Algorithm Comparison
- **Folder:** [`LogisticRegression/`](./LogisticRegression/)
- **Dataset:** `1-heart.csv` (303 records, 14 medical features: `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `target`)
- **Objective:** Predict the presence of heart disease (binary classification: 1 = disease, 0 = no disease) using and comparing multiple classification algorithms:

#### A. Logistic Regression & Standardization ([`Code.ipynb`](./LogisticRegression/Code.ipynb))
- Evaluated baseline model on unscaled vs. standardized features (`StandardScaler`).
- Applied `fit_transform()` on `X_train` and `transform()` on `X_test` to prevent data leakage.
- **Unscaled Performance:** Accuracy: ~88.52% | Precision: ~87.88% | Recall: ~90.62% | F1: ~89.23%
- **Standardized Performance:** Accuracy: ~85.25% | Precision: ~87.10% | Recall: ~84.38% | F1: ~85.71%

#### B. Gaussian Naive Bayes ([`GaussianNaiveBayes.ipynb`](./LogisticRegression/GaussianNaiveBayes.ipynb))
- Probabilistic classification assuming feature independence and normal distributions (`GaussianNB`).
- **Performance:** Accuracy: **86.89%** | Precision: **90.00%** | Recall: **84.38%**

#### C. K-Nearest Neighbors (KNN), GridSearchCV & ML Pipelines ([`KNN.ipynb`](./LogisticRegression/KNN.ipynb))
- Feature standardization using `StandardScaler` to ensure unbiased distance measurements.
- Manual tuning across neighbor counts ($k \in [5, 7, 9, 13]$):
  - **$k = 7$:** Accuracy: **91.80%** | Precision: **93.55%** | Recall: **90.62%**
- **Automated Hyperparameter Optimization (`GridSearchCV`):** 5-fold cross-validation searching over 14 candidate values of $k$ ([3 to 31]) optimizing for recall.
- **Scikit-Learn Pipeline (`Pipeline`):** Bundled `StandardScaler` and `KNeighborsClassifier` into a unified pipeline within `GridSearchCV` (`knn__n_neighbors = 27`), ensuring strict isolation and zero leakage across cross-validation folds.

### 4. Employee Turnover Prediction (Regularized Logistic Regression)
- **Folder:** [`EmployeePrediction/`](./EmployeePrediction/)
- **Notebook:** [`Code.ipynb`](./EmployeePrediction/Code.ipynb)
- **Dataset:** `employee_turnover.csv` (1,350 records, 16 features including job satisfaction, monthly income, distance from home, work-life balance, and interaction terms)
- **Objective:** Predict whether an employee will leave the company (`Employee_Turnover`: 1 = leave, 0 = stay).
- **Key Steps & Regularization Comparison:**
  - Missing value audit and feature/target separation.
  - Train-Test split (80% train, 20% test, `random_state=42`).
  - Trained three variants of Logistic Regression:
    1. **Baseline**: Unregularized default Logistic Regression.
    2. **L1 Lasso (`C=0.5`, solver=`liblinear`)**: Encourages coefficient sparsity and feature selection.
    3. **L2 Ridge (`C=1.0`)**: Penalizes large coefficient weights to reduce overfitting.
  - Performance Results:
    - **Baseline Accuracy:** ~85.93% (F1: 0.84 on turnover class)
    - **L1 Lasso Accuracy:** **~87.04%** (F1: **0.86** on turnover class — top performer)
    - **L2 Ridge Accuracy:** ~85.93% (F1: 0.84 on turnover class)
  - Detailed classification reports comparing precision, recall, and F1 across all models.

### 5. Iris Flower Species Prediction (Multi-Class Classification & Pipelines)
- **Folder:** [`SpeciesPredictionIrisFlower/`](./SpeciesPredictionIrisFlower/)
- **Notebook:** [`code.ipynb`](./SpeciesPredictionIrisFlower/code.ipynb)
- **Dataset:** `Iris.csv` (150 records, 4 features: `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, target: `Species`)
- **Objective:** Classify flower species into 3 categories (*Setosa*, *Versicolor*, *Virginica*) and benchmark multiple algorithms using end-to-end ML pipelines.
- **Key Steps & Techniques:**
  - Encoded target categories into numerical labels using `LabelEncoder`.
  - EDA with Seaborn scatter plots examining petal length vs. width across species.
  - Train-Test split (80% train, 20% test) with **Stratified Sampling** (`stratify=y`, `random_state=42`) ensuring identical class proportions across train and test sets.
  - Leveraged `Pipeline` and `GridSearchCV` (5-fold CV) across 3 models:
    1. **Logistic Regression (Pipeline with StandardScaler):** Accuracy: **93.33%** | Macro F1: **0.93**
    2. **KNN (Pipeline + GridSearchCV over $k \in [3, 5, 7, 9]$):** Accuracy: **93.33%** | Macro F1: **0.93**
    3. **Gaussian Naive Bayes (`GaussianNB`):** **Accuracy: 96.67%** | Macro F1: **0.97** (⭐ **Top Performer** — 29/30 correct predictions)
  - Full evaluation with multi-class Confusion Matrices and Classification Reports.

### 6. Titanic Survival Prediction (Decision Tree Classification & Pruning)
- **Folder:** [`DecisionTree/`](./DecisionTree/)
- **Notebook:** [`DecisionTree_Classifier.ipynb`](./DecisionTree/DecisionTree_Classifier.ipynb)
- **Dataset:** Titanic passenger dataset via Seaborn (891 records; features: `pclass`, `sex`, `age`, `embarked`, `fare`, target: `survived`)
- **Objective:** Predict passenger survival (binary classification: 0 = Died, 1 = Survived) using Decision Trees while mastering tree pruning to resolve overfitting.
- **Key Steps & Techniques:**
  - Missing value imputation using `SimpleImputer` (median for `age`, most frequent for `embarked`).
  - Categorical feature encoding using `LabelEncoder` (`sex`, `embarked`).
  - Train-Test split (67% train, 33% test, `random_state=42`).
  - **Baseline Decision Tree:** Default unconstrained model achieving **74.58%** accuracy (exhibiting significant overfitting). Visualized full complex tree with `plot_tree()`.
  - **Pre-Pruning Experiments:**
    - Tuned `max_depth` across $[2, 3, \dots, 10]$, boosting test accuracy to **81.69%** (depth=3) and **82.37%** (depth=8).
    - Tuned `min_samples_split` across $[5, 10, \dots, 30]$ with `max_depth=4` (~81.02% accuracy).
  - **Post-Pruning (Cost Complexity Pruning / CCP):**
    - Extracted effective pruning path alphas via `cost_complexity_pruning_path()`.
    - Trained a spectrum of pruned trees across all candidate `ccp_alphas` to identify the optimal complexity parameter (`best_alpha \approx 0.00179`, test accuracy: **82.37%**).
    - Built a robust, highly interpretable final model combining optimal `ccp_alpha` and `max_depth=4` (test accuracy: **81.02%**).
    - Visualized the final clean, pruned decision tree structure using `plot_tree()`.

### 7. Diabetes Progression Prediction (Decision Tree Regression & Overfitting Control)
- **Folder:** [`DecisionTree/`](./DecisionTree/)
- **Notebook:** [`DecisionTree_Regressor.ipynb`](./DecisionTree/DecisionTree_Regressor.ipynb)
- **Dataset:** Scikit-Learn Diabetes dataset (`load_diabetes`, 10 numerical features, continuous disease progression target)
- **Objective:** Predict continuous disease progression scores using `DecisionTreeRegressor` and address severe overfitting via pre-pruning.
- **Key Steps & Results:**
  - Train-Test split (70% train, 30% test, `random_state=42`).
  - **Unpruned Baseline (`DecisionTreeRegressor()`):**
    - Memorized training data (`MSE train: 0.0`, `R² train: 1.0`) and failed to generalize (`MSE test: 5970.66`, `R² test: -0.106`).
  - **Pre-Pruned Model (`max_depth=7`, `min_samples_leaf=20`):**
    - Dramatically reduced overfitting and improved test generalization (`MSE test: 3177.66`, `R² test: 0.411`).
  - Visualized both unpruned and pruned regression trees using `plot_tree()`.

### 8. ShopSmart E-Commerce Purchase Prediction (Imbalanced Classification & EDA)
- **Folder:** [`DecisionTree/`](./DecisionTree/)
- **Notebook:** [`ShopSmart_E-Commerce.ipynb`](./DecisionTree/ShopSmart_E-Commerce.ipynb)
- **Dataset:** `shop_smart_ecommerce.csv` (12,330 online shopping sessions, 18 features including page durations, bounce/exit rates, page values, traffic type, visitor type, and `Revenue` target)
- **Objective:** Predict whether an online shopping session ends in a purchase (`Revenue`: True/False) on a heavily imbalanced dataset (~84.53% False vs. ~15.47% True).
- **Key Steps & Techniques:**
  - Comprehensive EDA: null/duplicate checks, numerical histograms, categorical countplots, class imbalance analysis, and numerical correlation heatmap.
  - Stratified Train-Test split (80% train, 20% test, `stratify=y`, `random_state=42`) on 10 numerical behavioral features.
  - Evaluated using **F1-Score** (suited for imbalanced classes) instead of raw accuracy.
  - **Baseline Decision Tree:** Achieved `F1 = 0.512`.
  - **Pre-Pruning Hyperparameter Tuning (`max_depth` from 2 to 10):**
    - Optimal depth found at **`max_depth = 3`**, boosting **`F1 Score` to `0.626`**.
  - Plotted the final best-performing tree (`max_depth=3`) with `plot_tree()`.

### 9. Support Vector Machines (Classification & Regression)
- **Folder:** [`SVM/`](./SVM/)

#### A. Iris Species Classification ([`svc_implementation.ipynb`](./SVM/svc_implementation.ipynb))
- **Dataset:** Scikit-Learn Iris dataset (`datasets.load_iris`, 150 records, 4 sepal/petal features, 3 target classes)
- **Objective:** Classify Iris species using Support Vector Classification (`SVC`) while comparing kernel functions and tuning the regularization parameter $C$.
- **Key Steps & Results:**
  - Stratified Train-Test split (67% train, 33% test, `stratify=y`, `random_state=42`).
  - Feature scaling with `StandardScaler` (`fit_transform` on `X_train`, `transform` on `X_test`) — critical for margin-based SVM optimization.
  - **Kernel Comparison:**
    - **Linear (`kernel="linear"`):** **Accuracy: 96.00%** | Macro F1: **0.96** (⭐ **Top Performer**)
    - **RBF (Default):** Accuracy: **94.00%** | Macro F1: **0.94**
    - **Sigmoid (`kernel="sigmoid"`):** Accuracy: **94.00%** | Macro F1: **0.94**
    - **Polynomial (`kernel="poly"`):** Accuracy: **90.00%** | Macro F1: **0.90**
  - **Regularization Tuning (`C` across `[0.5, 1, 2, 3, 4, 5]` with RBF kernel):**
    - `C = 1, 4, 5` achieved **94.00%** accuracy, while `C = 0.5, 2, 3` achieved **92.00%**.

#### B. Diabetes Progression Regression ([`SVR_implementation.ipynb`](./SVM/SVR_implementation.ipynb))
- **Dataset:** Scikit-Learn Diabetes dataset (`datasets.load_diabetes`, 442 records, 10 numerical features)
- **Objective:** Predict continuous disease progression scores using `SVR` and `LinearSVR` with target scaling.
- **Key Steps & Results:**
  - Train-Test split (70% train, 30% test, `random_state=42`) and target standardization (`StandardScaler` on `y`).
  - **Kernel Comparison:**
    - **RBF (Default):** Train $R^2$: **0.6596** | Test $R^2$: **0.4884** (⭐ **Top Performer**)
    - **Linear (`kernel="linear"`):** Train $R^2$: **0.4519** | Test $R^2$: **0.4434**
    - **Polynomial (`kernel="poly"`):** Train $R^2$: **0.5791** | Test $R^2$: **0.2420**
  - **Hyperparameter Tuning (`GridSearchCV`, 5-fold CV over `C`, `kernel`, `epsilon`):**
    - Best parameters: `C=10`, `epsilon=0.1`, `kernel='linear'` → Test $R^2$: **0.4744**.
  - **`LinearSVR` (`C=10`, `epsilon=0.1`, `max_iter=5000`):** Test $R^2$: **0.4746**.

### 10. Ensemble Learning: Random Forest, Bagging, Boosting & Stacking
- **Folder:** [`RandomForest/`](./RandomForest/)

#### A. Random Forest & Bagging Classifier ([`RF_Classifier.ipynb`](./RandomForest/RF_Classifier.ipynb))
- **Dataset:** Titanic dataset via Seaborn (`pclass`, `sex`, `fare`, `embarked`, `age`; target: `survived`), preprocessed with `SimpleImputer` and `LabelEncoder` (70/30 split).
- **Models Compared:**
  - **Decision Tree (`max_depth=4`):** Train Accuracy: `84.75%` | Test Accuracy: `82.46%`.
  - **Random Forest (`n_estimators=501`, `oob_score=True`, `max_depth=4`):** Out-of-Bag (OOB) Score: `82.18%` | Test Accuracy: `81.72%`.
  - **Bagging Classifier (`n_estimators=201`):** `77.24%` test accuracy with `DecisionTreeClassifier` base; `79.85%` with `LogisticRegression` base.

#### B. Bagging with Support Vector Machines ([`SVC_Bagging.ipynb`](./RandomForest/SVC_Bagging.ipynb) & [`SVR_Bagging.ipynb`](./RandomForest/SVR_Bagging.ipynb))
- **SVC Bagging (Iris Dataset):** Wrapped `Pipeline(StandardScaler + SVC)` inside `BaggingClassifier(n_estimators=10)` → **92.00%** test accuracy vs. **94.00%** single `SVC`.
- **SVR Bagging (Diabetes Dataset):** Wrapped `Pipeline(StandardScaler + SVR)` inside `BaggingRegressor(n_estimators=51)` → **0.1655** test $R^2$ vs. **0.4884** single `SVR`.
- **Key Insight:** Unlike high-variance Decision Trees, low-variance models like SVM/SVR generally do not benefit from bagging and may lose performance when trained on bootstrap subsamples.

#### C. Gradient Boosting Regression & Classification ([`GB_Regg_Classifi_.ipynb`](./RandomForest/GB_Regg_Classifi_.ipynb))
- **Gradient Boosting Regressor:** Trained on synthetic regression data (`make_regression`, 2,000 samples, 10 features) with `n_estimators=500`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.8` → **$R^2 = 0.9616$**.
- **Gradient Boosting Classifier:** Trained on synthetic classification data (`make_classification`, 1,000 samples, 20 features) with `learning_rate=0.5`, `n_estimators=250`, `max_depth=3` → **93.00%** accuracy.

#### D. AdaBoost Classification ([`AdaBoost_Classifi.ipynb`](./RandomForest/AdaBoost_Classifi.ipynb))
- **Dataset:** Synthetic classification dataset (`make_classification`, 1,000 samples, 20 features, 70/30 split, `random_state=42`).
- **Model:** `AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42)`.
- **Performance:** Train Accuracy: **91.57%** | Test Accuracy: **85.67%** | Macro F1: **0.86**.

#### E. Heterogeneous Ensembles: Voting & Stacking ([`Heterogeneous_EnsembleLearning.ipynb`](./RandomForest/Heterogeneous_EnsembleLearning.ipynb))
- Combined diverse model families (`LogisticRegression`/`LinearRegression`, `SVC`/`SVR`, and `DecisionTreeClassifier`/`DecisionTreeRegressor` with `max_depth=3`) on synthetic datasets (1,000 samples, 67/33 split):
  - **Voting Classifier (`VotingClassifier`):** Train Accuracy: **93.43%** | Test Accuracy: **90.91%** | Macro F1: **0.91**.
  - **Stacking Classifier (`StackingClassifier`):** Train Accuracy: **97.46%** | Test Accuracy: **95.15%** | Macro F1: **0.95** (⭐ **Outperformed Voting**).
  - **Voting & Stacking Regressors (`VotingRegressor` & `StackingRegressor`):** Ensembled `LinearRegression`, `SVR`, and `DecisionTreeRegressor` for continuous target prediction.

### 11. NovaGen Health Risk Prediction (9-Model Classification Benchmark)
- **Folder:** [`NovaGen/`](./NovaGen/)
- **Notebook:** [`Code.ipynb`](./NovaGen/Code.ipynb)
- **Dataset:** `novagen_dataset.csv` (9,549 records, 22 input features covering vitals, lifestyle, medical history, diet type, and blood group; binary `Target`)
- **Objective:** Benchmark 9 supervised classification and ensemble algorithms on a large health & lifestyle dataset, judging performance by test accuracy, generalization gap, and F1-score.
- **Key Steps:**
  - Verified zero missing values across all 23 columns.
  - Stratified Train-Test split (67% train, 33% test, `stratify=y`, `random_state=42` → 3,152 test samples).
  - Feature standardization with `StandardScaler` (`fit_transform` on `X_train`, `transform` on `X_test`).
- **Model Leaderboard (Ranked by Testing Accuracy):**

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

### 12. K-Means Clustering & Optimal $k$ Selection (Unsupervised Learning)
- **Folder:** [`K-Means Clustering/`](./K-Means%20Clustering/)
- **Notebook:** [`K-Means_Code.ipynb`](./K-Means%20Clustering/K-Means_Code.ipynb)
- **Dataset:** Synthetic 2D isotropic Gaussian blobs (`make_blobs`, 2,000 samples, 2 features, 4 centers, `random_state=42`)
- **Objective:** Perform unsupervised clustering using `KMeans` and identify the optimal cluster count ($k$) using quantitative validation methods.
- **Key Steps & Techniques:**
  - Visualized raw unlabeled feature distributions and clustered assignments via Seaborn scatter plots.
  - Trained `KMeans(n_clusters=4, random_state=42)` using `fit_predict()`.
  - **Elbow Method (WCSS):** Computed Within-Cluster Sum of Squares (`inertia_`) across $k = 1 \dots 20$ and plotted the inertia curve.
  - **Automated Knee Detection (`kneed`):** Applied `KneeLocator(curve='convex', direction='decreasing')` to programmatically pinpoint **`Best k = 4`**.
  - **Silhouette Analysis:** Computed `silhouette_score` across $k = 2 \dots 20$ and plotted the curve to evaluate cluster cohesion and separation.

### 13. Hierarchical Clustering & Dendrogram Analysis
- **Folder:** [`HierarchicalClutering/`](./HierarchicalClutering/)
- **Notebook:** [`HierarchicalClustering.ipynb`](./HierarchicalClutering/HierarchicalClustering.ipynb)
- **Dataset:** Scikit-Learn Iris dataset (`load_iris`, 150 samples, 4 features)
- **Objective:** Group unlabeled Iris samples bottom-up using Agglomerative Hierarchical Clustering and visualize cluster merges with a dendrogram.
- **Key Steps:**
  - Standardized features using `StandardScaler`.
  - Built the hierarchical linkage matrix via SciPy's `linkage(X_scaled, method="ward")` and plotted the full **Dendrogram** (`dendrogram(Z)`).
  - Fitted `AgglomerativeClustering(n_clusters=3)` and visualized the resulting clusters.

### 14. Density-Based Clustering (DBSCAN vs. K-Means)
- **Folder:** [`DBSCAN_Clustering/`](./DBSCAN_Clustering/)
- **Notebook:** [`DBSCAN_Code.ipynb`](./DBSCAN_Clustering/DBSCAN_Code.ipynb)
- **Dataset:** Non-linear interlocking crescents (`make_moons`, 1,000 samples, `noise=0.09`, `random_state=42`)
- **Objective:** Demonstrate why centroid-based K-Means struggles on non-convex shapes and how density-based **DBSCAN** solves it.
- **Key Steps:**
  - Standardized coordinates with `StandardScaler`.
  - Applied `KneeLocator` + `KMeans` (`k = 4`), illustrating how K-Means splits crescent shapes linearly.
  - Applied `DBSCAN(eps=0.25, min_samples=10)` to cleanly separate the two moon clusters and identify boundary noise.

### 15. Anomaly & Outlier Detection
- **Folder:** [`Anomaly_Detection/`](./Anomaly_Detection/)
- **Notebooks & Dataset:**
  - [`DBSCAN.ipynb`](./Anomaly_Detection/DBSCAN.ipynb): Applied `DBSCAN(eps=0.25, min_samples=4)` on standardized `make_moons` (500 samples, `noise=0.1`) to isolate dense clusters from noise points (`-1` outlier label).
  - [`thyroid_dataset.csv`](./Anomaly_Detection/thyroid_dataset.csv) & [`Isolation_Forest.ipynb`](./Anomaly_Detection/Isolation_Forest.ipynb): Applied `StandardScaler` and `IsolationForest(n_estimators=100, random_state=42)` on the 6,916-record thyroid medical dataset (21 features), then projected the results onto 2D space via `PCA` to visualize detected anomalies vs. inliers.

### 16. Principal Component Analysis (Dimensionality Reduction)
- **Folder:** [`PCA/`](./PCA/)
- **Notebook:** [`PCA_iris_dataset.ipynb`](./PCA/PCA_iris_dataset.ipynb)
- **Dataset:** Scikit-Learn Iris dataset (`load_iris`, 150 samples, 4 features)
- **Objective:** Compress 4-dimensional Iris features into 2 orthogonal principal components while maximizing retained variance.
- **Key Steps & Results:**
  - Standardized input features with `StandardScaler` prior to eigendecomposition.
  - Fitted `PCA(n_components=2)` reducing feature shape from `(150, 4)` to `(150, 2)`.
  - **Explained Variance Ratio:** `PC1 = 72.96%` and `PC2 = 22.85%` (**~95.81%** cumulative variance retained in 2D).
  - Inspected principal component loadings (`pca.components_`) and plotted 2D projections colored by species.

### 17. SmartCart Customer Segmentation (Data Cleaning & Feature Engineering)
- **Folder:** [`SmartCart_Clustering_System/`](./SmartCart_Clustering_System/)
- **Notebook:** [`Code.ipynb`](./SmartCart_Clustering_System/Code.ipynb)
- **Dataset:** `smartcart_customers.csv` (2,240 customer records, 22 raw features covering demographics, enrollment dates, category spending, and purchase channels)
- **Objective:** Clean, engineer domain features, and prepare a compact customer dataset for unsupervised segmentation *(clustering stage in progress)*.
- **Key Steps Completed:**
  - **Missing Value Imputation:** Imputed 24 missing `Income` entries using the mean income.
  - **Feature Engineering:**
    - Derived `Age` from `Year_Birth`.
    - Computed `Cust_Tenure` (in days) from `Dt_Customer` relative to the newest customer date.
    - Aggregated `Total_spending` across all 6 product categories (`MntWines` through `MntGoldProds`) and `Total_child` from `Kidhome + Teenhome`.
  - **Categorical Consolidation:** Grouped `Education` into 3 clean tiers (`UnderGraduate`, `Graduate`, `PostGraduate`) and `Marital_Status` into `Married` vs. `Single`.
  - **Dimensional Reduction by Cleanup:** Dropped 11 redundant raw columns (`ID`, `Year_Birth`, `Dt_Customer`, `Kidhome`, `Teenhome`, and individual `Mnt*` columns), producing `cleaned_data` with shape `(2240, 15)`.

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
- [x] Domain Feature Engineering & Data Cleaning (SmartCart Customer Dataset)
- [ ] Customer Segmentation Modeling (SmartCart Clustering)
- [ ] Neural Networks & Deep Learning Basics
