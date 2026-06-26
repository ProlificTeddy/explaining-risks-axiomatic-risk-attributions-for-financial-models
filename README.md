# Explaining Risks: Axiomatic Risk Attributions for Financial Models

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2506.06653v1-b31b1b.svg)](https://arxiv.org/pdf/2506.06653v1)

## Overview

This repository contains the implementation of the paper **[Explaining Risks: Axiomatic Risk Attributions for Financial Models](https://arxiv.org/pdf/2506.06653v1)** by Dangxing Chen. The paper introduces a novel methodology for risk attribution in financial models by extending the Shapley value framework, a widely-used approach for fair contribution allocation in cooperative game theory.

### Core Idea

In the financial domain, understanding and explaining risk is as critical as interpreting mean predictions. However, many machine learning models operate as black boxes, making it difficult to attribute risk fairly to individual features. This paper proposes an axiomatic approach to risk attribution, leveraging the Shapley value framework to fairly allocate risk contributions among features. The method ensures that the risk contributions satisfy key properties such as:

1. **Efficiency**: The sum of individual feature attributions equals the total risk.
2. **Symmetry**: Features contributing equally to the risk receive the same attribution.
3. **Dummy**: Features that do not affect the model's risk receive zero attribution.
4. **Additivity**: Attributions are additive across multiple risk functions.

The proposed method is demonstrated through both theoretical analysis and empirical examples, showcasing its effectiveness in explaining and interpreting risk in financial models.

---

## How It Works

The implementation builds on the Shapley value framework to compute risk attributions for a given model and dataset. Here's a high-level overview of the process:

1. **Input**:
   - A trained machine learning model that predicts financial outcomes.
   - A dataset containing the features used by the model.
   - A risk function that measures the uncertainty or variability of the model's predictions (e.g., variance, Value-at-Risk).

2. **Shapley Value Extension**:
   - The Shapley value is extended to allocate risk contributions among features. This is done by computing the marginal contribution of each feature to the risk across all possible feature subsets.
   - The algorithm iterates over all possible subsets of features, calculating the difference in risk with and without each feature.

3. **Output**:
   - A set of risk attributions for each feature, satisfying the axioms of fairness (efficiency, symmetry, dummy, and additivity).

4. **Visualization**:
   - The implementation includes tools to visualize the risk attributions, making it easier to interpret the results.

---

## Installation

To run the implementation, ensure you have Python 3.8 or higher installed. Clone this repository and install the required dependencies:

```bash
git clone https://github.com/your-username/axiomatic-risk-attributions.git
cd axiomatic-risk-attributions
pip install -r requirements.txt
```

---

## Usage

The main implementation is provided in the `implementation.py` script. Below is a step-by-step guide to using the script:

### 1. Prepare Your Data and Model
Ensure you have a trained machine learning model and a dataset. The dataset should be a pandas DataFrame, and the model should implement a `predict` method.

### 2. Define a Risk Function
Define a custom risk function that takes the model's predictions as input and outputs a scalar risk value. For example:

```python
def variance_risk(predictions):
    return np.var(predictions)
```

### 3. Run the Script
Use the `implementation.py` script to compute risk attributions. Here's an example:

```python
import pandas as pd
from implementation import compute_risk_attributions

# Load your dataset
data = pd.read_csv('your_dataset.csv')

# Load your trained model
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Define your risk function
def variance_risk(predictions):
    return np.var(predictions)

# Compute risk attributions
attributions = compute_risk_attributions(model, data, variance_risk)

# Print results
print(attributions)
```

### 4. Visualize Results
The script includes a utility to visualize the risk attributions as a bar plot:

```python
from implementation import plot_risk_attributions

plot_risk_attributions(attributions)
```

---

## Example

Here’s a complete example using synthetic data:

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from implementation import compute_risk_attributions, plot_risk_attributions

# Generate synthetic data
np.random.seed(42)
X = pd.DataFrame({
    'feature_1': np.random.normal(0, 1, 100),
    'feature_2': np.random.normal(0, 1, 100),
    'feature_3': np.random.normal(0, 1, 100)
})
y = X['feature_1'] * 2 + X['feature_2'] * -1 + np.random.normal(0, 0.1, 100)

# Train a model
model = RandomForestRegressor()
model.fit(X, y)

# Define a risk function
def variance_risk(predictions):
    return np.var(predictions)

# Compute risk attributions
attributions = compute_risk_attributions(model, X, variance_risk)

# Print and visualize results
print(attributions)
plot_risk_attributions(attributions)
```

---

## Results

The implementation outputs a dictionary where each key corresponds to a feature, and the value is its risk attribution. For example:

```
{'feature_1': 0.45, 'feature_2': 0.35, 'feature_3': 0.20}
```

The bar plot provides a visual representation of these attributions, making it easier to communicate insights to stakeholders.

---

## Contributing

Contributions are welcome! If you have any suggestions, bug reports, or feature requests, feel free to open an issue or submit a pull request.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- This repository implements the ideas presented in the paper **[Explaining Risks: Axiomatic Risk Attributions for Financial Models](https://arxiv.org/pdf/2506.06653v1)** by Dangxing Chen.
- Special thanks to the open-source community for providing tools and inspiration for this implementation.

---

Happy coding! 🚀