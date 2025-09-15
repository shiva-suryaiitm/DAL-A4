# Advanced Imbalanced Classification using Gaussian Mixture Model (GMM) Oversampling
# Shivasurya C M - PH21B009

## 1. Abstract

This repository provides a comprehensive analysis and implementation of advanced sampling techniques to address the challenges of machine learning on imbalanced datasets. The core of this project, detailed in the Jupyter Notebook `PH21B009_A4.ipynb`, is the application of **Gaussian Mixture Model (GMM)-based oversampling** to synthetically populate a minority class. We systematically evaluate its effectiveness against a baseline model and a hybrid sampling approach combining GMM with Cluster-Based Undersampling (CBU). The results demonstrate that GMM oversampling offers a superior balance between precision and recall, leading to a significantly more robust and reliable classifier.

## 2. The Problem of Class Imbalance

In many real-world classification problems (e.g., fraud detection, medical diagnosis, anomaly detection), the event of interest is rare. This leads to a dataset with a severe class imbalance, where the majority class vastly outnumbers the minority class. A standard classifier trained on such data will often:
-   Achieve deceptively high accuracy by simply predicting the majority class.
-   Exhibit poor performance in identifying the minority class (low recall).
-   Fail to learn the decision boundary effectively, making it practically useless for its intended purpose.

This project tackles this problem by generating high-quality synthetic data for the minority class to create a more balanced and informative training set.

## 3. Methodology

We evaluated three distinct approaches to training a classifier on the imbalanced dataset.

### 3.1. Baseline Model

This model serves as our performance benchmark. A classifier is trained directly on the original, imbalanced dataset without any modification. It is expected to show the typical symptoms of a biased model: high accuracy but low recall and F1-score for the minority class.

### 3.2. GMM Oversampling

This is the primary technique under investigation. Instead of naively duplicating samples or interpolating linearly (like in SMOTE), this method models the underlying probability distribution of the minority class.

The process is as follows:
1.  **Fit a GMM**: A Gaussian Mixture Model is fitted exclusively on the training samples of the minority class. The number of components for the GMM is a crucial hyperparameter, which can be optimized using information criteria like **AIC (Akaike Information Criterion)** or **BIC (Bayesian Information Criterion)** to find the best fit.
2.  **Generate Synthetic Samples**: The fitted GMM now acts as a generative model. We use its `sample()` method to generate new, high-quality synthetic data points. This method ensures that new samples are generated according to the learned cluster populations and their covariance structures, preserving the complex, multi-modal nature of the original data.
3.  **Create a Balanced Dataset**: The newly generated synthetic samples are added to the original training set to balance the class distribution.

### 3.3. Hybrid Approach: GMM + CBU

This method combines both oversampling and undersampling techniques in an attempt to further refine the training data.
-   **Oversampling**: The minority class is oversampled using the GMM-based approach described above.
-   **Undersampling**: The majority class is undersampled using **Cluster-Based Undersampling (CBU)**. CBU works by clustering the majority class samples (e.g., using K-Means) and then removing samples from each cluster. This is often more effective than random undersampling as it can help preserve the underlying distribution of the majority class while reducing its size.

## 4. Experimental Setup

-   **Dataset**: The notebook operates on a dataset with a significant class imbalance.
- Download the **creditcard.csv** and keep it in the same folder as the .ipynb file
-   **Evaluation Metrics**: To get a full picture of performance on an imbalanced problem, we use:
    -   **Accuracy**: Often misleading, but included for completeness.
    -   **Precision**: Measures the correctness of positive predictions (`TP / (TP + FP)`).
    -   **Recall (Sensitivity)**: Measures the model's ability to find all positive samples (`TP / (TP + FN)`). This is often the most critical metric.
    -   **F1-Score**: The harmonic mean of precision and recall (`2 * (Precision * Recall) / (Precision + Recall)`), providing a single score that balances both.

## 5. Results and In-depth Discussion

The final performance metrics on the held-out test set are as follows:

| Method      | Test Acc | Test Precision | Test Recall | Test F1 |
| :---------- | :------- | :------------- | :---------- | :------ |
| **Baseline**| 99.90%   | 83.33%         | 54.05%      | 65.57   |
| **GMM**     | 99.92%   | 77.33%         | **78.38%**  | **77.85** |
| **GMM + CBU**| 99.83%  | 51.26%         | 82.43%      | 63.21   |

### Discussion

1.  **Baseline**: The baseline model's performance is classic for an imbalanced problem. The **99.90% accuracy** is highly misleading, as the model fails to identify nearly half of the positive instances, reflected in the poor **recall of 54.05%**. It has learned to prioritize the majority class.

2.  **GMM**: The GMM oversampling method is a resounding success. It boosts **recall dramatically to 78.38%**. While there is an expected drop in precision, the trade-off is highly favorable, resulting in the best-in-class **F1-score of 77.85**. This indicates that the GMM generated realistic, informative synthetic samples that helped the model learn a much more effective decision boundary.

3.  **GMM + CBU**: The hybrid approach proves to be detrimental. While it pushes recall to its highest point (82.43%), it causes a catastrophic collapse in **precision to 51.26%**. This means nearly half of its positive predictions are wrong. The resulting **F1-score of 63.21** is the worst of the three, indicating a severely imbalanced and unreliable model. The undersampling component (CBU) was likely too aggressive, removing critical majority class samples near the decision boundary and causing the model to over-predict the positive class.

## 6. Conclusion

For this classification task, **GMM-based oversampling is the most effective and robust strategy** for handling class imbalance. It provides a significant boost to the model's ability to detect the minority class while maintaining a strong balance between precision and recall. Hybrid methods that include undersampling, like GMM + CBU, require careful tuning and carry a high risk of degrading overall performance if not implemented correctly.