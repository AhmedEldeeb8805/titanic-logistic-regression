# Titanic Survival Prediction (Logistic Regression from Scratch)

A complete end-to-end **Machine Learning classification project** that predicts passenger survival on the Titanic using **Logistic Regression implemented entirely from scratch** with NumPy (no scikit-learn).

This project was built as a hands-on application of the **Machine Learning Specialization (Andrew Ng)**, focusing on understanding how Logistic Regression works internally rather than relying on black-box Machine Learning libraries.

---

## 📊 Project Overview

| | |
|---|---|
| **Type** | Supervised Learning — Binary Classification |
| **Dataset** | Titanic Dataset |
| **Goal** | Predict whether a passenger survived the Titanic disaster |
| **Approach** | Logistic Regression built from scratch with NumPy |
| **Final Accuracy** | **80.90%** on Test set |
| **Final F1 Score** | **76.06%** on Test set |

---

## 🎯 Why This Project?

Instead of using `scikit-learn`, the core Logistic Regression algorithm was implemented manually.

The project focuses on understanding:

- Logistic Regression predictions
- Sigmoid function
- Binary Cross-Entropy Loss
- Gradient Descent
- Feature Scaling
- Classification metrics
- Confusion Matrix

The goal was to understand **what happens inside Logistic Regression rather than treating it as a black box**.

---

# 🧹 1. Data Cleaning

The following columns were removed:

| Column | Decision | Reason |
|---|---|---|
| `PassengerId` | Dropped | Identifier with no predictive meaning |
| `Name` | Dropped | High-cardinality text feature |
| `Ticket` | Dropped | Complex categorical/text feature |
| `Cabin` | Dropped | Large amount of missing data |
| `Survived` | Separated | Target variable |

The target variable was extracted before preprocessing:

```python
Y = df['Survived'].values
```

## Missing Value Handling

### `Age`

Missing `Age` values were replaced using the mean:

```python
df['Age'] = df['Age'].fillna(df['Age'].mean())
```

### `Embarked`

Missing `Embarked` values were filled using the most frequent category:

```python
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
```

---

# 🔧 2. Feature Engineering & Encoding

## Encoding `Sex`

The `Sex` column was converted into numerical values:

```text
male   → 0
female → 1
```

```python
df['Sex'] = df['Sex'].map({
    'male': 0,
    'female': 1
})
```

## One-Hot Encoding

The `Embarked` feature was converted using One-Hot Encoding:

```python
df = pd.get_dummies(
    df,
    columns=['Embarked'],
    drop_first=True
)
```

---

# ✂️ 3. Train/Test Split

The dataset was divided into:

```text
80% → Training Set
20% → Testing Set
```

A fixed random seed of `42` was used to make the experiment reproducible.

The split was implemented manually using NumPy.

---

# 📏 4. Feature Scaling

Feature scaling was applied because Gradient Descent performs more efficiently when features are on comparable scales.

Standardization was used:

$$
X_{scaled} = \frac{X - \mu}{\sigma}
$$

The mean and standard deviation were calculated using **only the training data** and then applied to the test set.

This prevents **data leakage**.

---

# 🤖 5. Model: Logistic Regression from Scratch

The model first calculates:

$$
z = Xw + b
$$

Then applies the Sigmoid function:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

The Sigmoid output represents the probability of belonging to the positive class.

## Sigmoid Function

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
```

---

# 📉 6. Cost Function — Binary Cross-Entropy

Since this is a binary classification problem, Binary Cross-Entropy (Log Loss) was used.

$$
J(w,b) =
-\frac{1}{m}
\sum_{i=1}^{m}
[
y^{(i)}\log(f_w(x^{(i)}))
+
(1-y^{(i)})\log(1-f_w(x^{(i)}))
]
$$

The cost function was implemented manually.

---

# 📐 7. Gradient Descent

Gradient Descent was implemented manually to optimize the weights and bias.

For each weight:

$$
w_j := w_j - \alpha
\frac{\partial J}{\partial w_j}
$$

For the bias:

$$
b := b - \alpha
\frac{\partial J}{\partial b}
$$

### Training Configuration

| Parameter | Value |
|---|---:|
| Learning Rate (`α`) | `0.1` |
| Iterations | `3000` |
| Initial Weights | `0` |
| Initial Bias | `0` |

---

# 🎯 8. Prediction

A threshold of `0.5` was used:

```text
Probability >= 0.5 → Survived (1)
Probability < 0.5  → Did not survive (0)
```

```python
def prediction(x, w, b):
    probabilities = sigmoid(np.dot(x, w) + b)
    return (probabilities >= 0.5).astype(int)
```

---

# 📈 9. Model Evaluation

Because this is a **binary classification problem**, regression metrics such as RMSE and R² were not used.

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Final Results

| Metric | Train | Test |
|---|---:|---:|
| **Accuracy** | 80.22% | **80.90%** |
| Precision | — | **78.26%** |
| Recall | — | **73.97%** |
| F1 Score | — | **76.06%** |

---

# 🔍 10. Confusion Matrix

The final model produced:

```text
TP = 54
TN = 90
FP = 15
FN = 19
```

| | Predicted: Not Survived | Predicted: Survived |
|---|---:|---:|
| **Actual: Not Survived** | TN = 90 | FP = 15 |
| **Actual: Survived** | FN = 19 | TP = 54 |

### Interpretation

- **TP = 54:** Survivors correctly identified
- **TN = 90:** Non-survivors correctly identified
- **FP = 15:** Non-survivors incorrectly predicted as survivors
- **FN = 19:** Survivors incorrectly predicted as non-survivors

---

# 🧠 11. Model Analysis

The training and testing accuracy were:

```text
Train Accuracy = 80.22%
Test Accuracy  = 80.90%
```

The very small difference between the training and testing results suggests that the model does **not show significant overfitting**.

The model generalizes reasonably well to unseen data.

---

# 📚 12. Key Lessons Learned

1. **Classification requires different evaluation metrics.** Accuracy, Precision, Recall, F1 Score, and Confusion Matrix are more appropriate than regression metrics such as RMSE and R².

2. **Data leakage must be avoided.** Feature scaling should be calculated using the training data only.

3. **Logistic Regression is a probabilistic classifier.** The model first produces a probability using the Sigmoid function and then applies a classification threshold.

4. **Gradient Descent is the optimization mechanism.** The model repeatedly updates `w` and `b` to minimize Binary Cross-Entropy.

5. **Building algorithms from scratch improves understanding.** Implementing the algorithm manually provides a deeper understanding of the mathematics and training process.

---

# 🛠️ Tech Stack

- Python
- NumPy — numerical computation and Logistic Regression implementation
- Pandas — data loading and preprocessing

### Intentionally Not Used

- Scikit-learn
- TensorFlow
- PyTorch

---

# 🚀 How to Run

The project is organized as a simple Python script.

```bash
# Clone the repository
git clone https://github.com/AhmedEldeeb8805/titanic-logistic-regression.git

# Navigate to the project folder
cd LOGISTIC_REG

# Run the project
python data.py
```

Make sure `train.csv` is in the same directory as `data.py`.

---

# 📁 Project Structure

```text
LOGISTIC_REG/
│
├── data.py
├── README.md
└── train.csv
```

### File Description

| File | Description |
|---|---|
| `data.py` | Main Python script containing data preprocessing, Logistic Regression, Gradient Descent, prediction, and evaluation |
| `train.csv` | Titanic training dataset |
| `README.md` | Project documentation |

---

# 🚀 Future Improvements

Possible improvements include:

- Feature Engineering
- Creating `FamilySize`
- Creating an `IsAlone` feature
- Hyperparameter tuning
- Testing different classification thresholds
- Regularization
- ROC Curve and AUC
- Cross-Validation
- Comparing with other classification algorithms
- Comparing the from-scratch implementation with Scikit-learn

---

# 🏁 Conclusion

This project demonstrates an end-to-end **Titanic Survival Classification pipeline** using Logistic Regression implemented completely from scratch.

Final results:

```text
Test Accuracy → 80.90%
Precision      → 78.26%
Recall         → 73.97%
F1 Score       → 76.06%
```

The main objective was not simply to achieve the highest possible accuracy, but to understand the complete process behind a classification model — from data preprocessing and feature scaling to Sigmoid activation, Binary Cross-Entropy, Gradient Descent, prediction, and evaluation.
