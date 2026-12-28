import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Step 2: Create sample dataset
data = {
    "Age": [25, 30, 35, 40, 45, 50, 28, 32, 38, 42],
    "Height": [1.65, 1.70, 1.75, 1.80, 1.68, 1.72, 1.60, 1.78, 1.82, 1.75],
    "Weight": [60, 65, 70, 80, 75, 78, 55, 72, 85, 200],
    "Income": [30000, 40000, 50000, 60000, 70000, 80000, 35000, 45000, 55000, 1000000],
}

df = pd.DataFrame(data)
print("=" * 60)
print("Original Dataset:")
print("=" * 60)
print(df)


# Step 3: Define custom transformer
class CustomFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, handle_outliers=True):
        self.handle_outliers = handle_outliers

    def fit(self, X, y=None):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        q1 = X[numeric_cols].quantile(0.25)
        q3 = X[numeric_cols].quantile(0.75)
        iqr = q3 - q1
        self.lower_limit_ = q1 - 1.5 * iqr
        self.upper_limit_ = q3 + 1.5 * iqr
        self.numeric_cols_ = numeric_cols
        return self

    def transform(self, X):
        X = X.copy()

        # Custom feature 1: BMI
        X["BMI"] = X["Weight"] / (X["Height"] ** 2)

        # Custom feature 2: Income per Age
        X["Income_per_Age"] = X["Income"] / X["Age"]

        # Custom feature 3: Age per Income
        X["Age_per_Income"] = X["Age"] / X["Income"]

        # Outlier handling
        if self.handle_outliers:
            for col in self.numeric_cols_:
                X[col] = X[col].clip(
                    lower=self.lower_limit_[col],
                    upper=self.upper_limit_[col],
                )

        return X


# Step 6: Create pipeline
pipeline = Pipeline([
    ("custom_features", CustomFeatureTransformer(handle_outliers=True)),
    ("scaler", StandardScaler()),
])

# Step 7: Execute pipeline
processed_data = pipeline.fit_transform(df)

# Step 8: Get feature names (after custom transformer)
custom_df = pipeline.named_steps["custom_features"].transform(df)
feature_names = custom_df.columns

# Step 9: Convert processed data to DataFrame
processed_df = pd.DataFrame(processed_data, columns=feature_names)

# Step 10: Display final result
print("\n" + "=" * 60)
print("Final processed dataset")
print("=" * 60)
print(processed_df.round(2))

# Step 11: Print pipeline
print("\n" + "=" * 60)
print("Pipeline")
print("=" * 60)
print(pipeline)

