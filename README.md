# House Price Prediction Project

A complete machine learning pipeline for predicting house prices using the Ames Housing dataset. This project demonstrates data exploration, preprocessing, model training, and comprehensive performance analysis of 6 different regression algorithms.

##  Dataset

**Ames Housing Dataset** (2,930 properties)
- **Features**: 82 attributes (81 predictors + 1 target)
- **Target**: SalePrice (USD, range: $12.8K - $755K)
- **Types**: 38 numeric, 43 categorical features

### Data Quality
- Missing values cleaned: 27 features
- Categorical features encoded: 43
- Train/Test split: 80/20 (2,344 train, 586 test samples)

##  Project Overview

### 1. Exploratory Data Analysis (EDA)
- Dataset shape and basic statistics
- Missing value analysis
- Target variable distribution (SalePrice)
- Feature correlations (Top 15 features identified)
- Relationships between top predictors and price
- Categorical feature insights

### 2. Data Preprocessing
- Missing value imputation (median for numeric, mode for categorical)
- Categorical encoding (Label Encoding for 43 features)
- Feature scaling (StandardScaler normalization)
- Train/test split (80/20 with random_state=42)

### 3. Model Training & Evaluation

**6 Regression Models Trained:**

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| **XGBoost**  | 0.9305 | $23,611 | $14,413 |
| Gradient Boosting | 0.9289 | $23,876 | $14,726 |
| Random Forest | 0.9150 | $26,254 | $16,049 |
| Lasso | 0.8636 | $33,457 | $20,739 |
| Ridge | 0.8631 | $33,473 | $20,781 |
| Linear Regression | 0.8589 | $33,879 | $21,105 |

### 4. Model Analysis
- **Overfitting Assessment**: Train vs Test comparison
- **Generalization Gap**: XGBoost (5.4%) - excellent generalization
- **Feature Importance**: Top predictors identified for all tree models
- **Prediction Accuracy**: ~75% of predictions within ±10% of actual price

##  Key Findings

### Top 5 Predictors
1. **Overall Quality Rating** - Strong correlation (0.80)
2. **Ground Living Area** - High correlation (0.71)
3. **Garage Cars** - Good correlation (0.65)
4. **Garage Area** - Good correlation (0.64)
5. **Total Basement SF** - Good correlation (0.63)

### Model Performance
- **Best Model**: XGBoost
- **Variance Explained**: 93.05% of price variation
- **Average Prediction Error**: ±$14,413 (±7.6% of mean price)
- **No Overfitting**: Generalization gap only 5.4%

### Insights
✓ Tree-based models significantly outperform linear models  
✓ Feature scaling benefits linear models but not needed for tree models  
✓ Quality metrics are strong price drivers  
✓ Neighborhood and building characteristics matter  

## 🚀 Installation & Usage

### Prerequisites
- Python 3.8+
- Jupyter Notebook OR JupyterLab

### Setup
```bash
# Clone repository
git clone <your-repo-url>
cd "2House price prediction project"

# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook "Data cleaning/about_data.ipynb"
```

### Data Requirements
Place `AmesHousing.csv` in the `Data/` directory:
```
2House price prediction project/
├── Data/
│   ├── AmesHousing.csv          # Dataset (required)
│   └── data_description.txt     # Feature descriptions
├── Data cleaning/
│   └── about_data.ipynb         # Main analysis notebook
├── requirements.txt
└── README.md
```

## 📁 Project Structure

```
2House price prediction project/
├── Data/
│   ├── AmesHousing.csv          # Ames Housing dataset
│   └── data_description.txt     # Feature documentation
├── Data cleaning/
│   └── about_data.ipynb         # Complete ML pipeline
├── requirements.txt              # Python dependencies
└── README.md                      # This file
```

##  Notebook Sections

1. **Data Loading & Exploration** - Understand the dataset
2. **Data Preprocessing** - Clean, encode, scale features
3. **Model Training** - Train 6 different algorithms
4. **Model Comparison** - 4-panel performance visualization
5. **Best Model Analysis** - Detailed predictions & residuals
6. **Feature Importance** - Top 15 features per model
7. **Overfitting Analysis** - Train vs Test comparison
8. **Ensemble Summary** - Top 3 tree models detailed comparison

## Key Takeaways

### For Prediction
- **Use XGBoost** for production house price predictions
- Achieves **93% variance explanation**
- Predictions accurate to **±$14,413** on average

### For Understanding Prices
- **Quality matters most** (overall rating is #1 predictor)
- **Size is important** (living area, garage, basement)
- **Location affects price** (neighborhood category)
- **Condition & age relevant** (year built significant)

### For Model Selection
- Tree-based models > Linear models (+3-4% R²)
- Ensemble methods provide best generalization
- Feature scaling unnecessary for tree models
- No overfitting issues detected

##  Future Improvements

- Hyperparameter tuning (GridSearchCV/RandomizedSearchCV)
- Cross-validation for more robust evaluation
- Feature engineering (polynomial features, interactions)
- Ensemble voting/stacking of top 2-3 models
- Model persistence (save best model with joblib/pickle)
- REST API for production predictions

##  Notes

- All metrics reported on **test set** (20% hold-out)
- Random seed fixed at 42 for reproducibility
- StandardScaler applied for linear models only
- LabelEncoder used for categorical variables
- No log transformation applied to target variable

## Author

Created as a machine learning portfolio project demonstrating:
- EDA & data preprocessing
- Multiple model implementations
- Model evaluation & comparison
- Professional visualization
- Clear documentation

##  License

This project uses the publicly available Ames Housing dataset.

---

**Questions?** Check the notebook cells for detailed comments and explanations.
