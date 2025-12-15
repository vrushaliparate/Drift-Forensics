import pandas as pd
import numpy as np


def safe_divide(a, b):
    """
    Safely divide two numbers, returning 0 if denominator is 0
    """
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b!=0)


def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize numerical features in the dataset
    """
    df_normalized = df.copy()
    
    # Identify numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        col_min = df[col].min()
        col_max = df[col].max()
        
        # Avoid division by zero
        if col_max - col_min != 0:
            df_normalized[col] = (df[col] - col_min) / (col_max - col_min)
    
    return df_normalized


def detect_data_types(df: pd.DataFrame) -> dict:
    """
    Detect data types for each column in the dataframe
    """
    data_types = {}
    
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            data_types[col] = 'numerical'
        elif pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == 'object':
            data_types[col] = 'categorical'
        else:
            data_types[col] = 'unknown'
    
    return data_types


def remove_outliers(df: pd.DataFrame, columns: list, method: str = 'iqr') -> pd.DataFrame:
    """
    Remove outliers from specified columns using specified method
    """
    df_cleaned = df.copy()
    
    for col in columns:
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_cleaned = df_cleaned[(df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)]
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            df_cleaned = df_cleaned[z_scores < 3]  # 3 standard deviations
    
    return df_cleaned