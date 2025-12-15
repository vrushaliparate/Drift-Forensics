from typing import Tuple, Dict, Any, List

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import requests


class DataLoaderAgent:
    def __init__(self, config):
        self.config = config
        self.label_encoders = {}
    
    def load_adult_income_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load the Adult Income dataset from UCI and create baseline and test datasets
        """
        # Define column names for the dataset
        column_names = [
            "age", "workclass", "fnlwgt", "education", "education-num", 
            "marital-status", "occupation", "relationship", "race", "sex", 
            "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
        ]
        
        # Load the dataset
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
        df = pd.read_csv(
            url,
            names=column_names,
            na_values=" ?", 
            skipinitialspace=True
        )
        
        # Drop rows with missing values
        df = df.dropna()
        
        # Encode categorical variables
        categorical_columns = df.select_dtypes(include='object').columns
        for col in categorical_columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le
        
        # Split into baseline and test datasets
        baseline_data, test_data = train_test_split(
            df, 
            test_size=self.config.test_size, 
            random_state=self.config.random_state
        )
        
        # If drift simulation is enabled, modify test data to simulate drift
        if self.config.drift_simulation:
            test_data = self.simulate_drift(test_data)
        
        return baseline_data, test_data
    
    def simulate_drift(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Simulate data drift in the test dataset
        """
        df_drifted = df.copy()
        
        # Modify some numerical features to simulate drift
        if 'age' in df.columns:
            df_drifted['age'] = df_drifted['age'] + np.random.normal(
                loc=5, scale=3, size=len(df_drifted)
            )
            # Ensure values stay within reasonable bounds
            df_drifted['age'] = np.clip(df_drifted['age'], 17, 90)
        
        if 'hours-per-week' in df.columns:
            df_drifted['hours-per-week'] = df_drifted['hours-per-week'] + np.random.normal(
                loc=2, scale=2, size=len(df_drifted)
            )
            # Ensure values stay within reasonable bounds
            df_drifted['hours-per-week'] = np.clip(df_drifted['hours-per-week'], 1, 99)
        
        # Modify a categorical feature to simulate distribution change
        if 'education-num' in df.columns:
            # Slightly change the distribution of education levels
            unique_vals = df_drifted['education-num'].unique()
            # Randomly shift some values to simulate distributional change
            n_to_change = int(len(df_drifted) * self.config.drift_magnitude)
            idx_to_change = np.random.choice(df_drifted.index, n_to_change, replace=False)
            df_drifted.loc[idx_to_change, 'education-num'] = np.random.choice(
                unique_vals, size=n_to_change
            )
        
        return df_drifted
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Additional preprocessing steps if needed
        """
        # For now, just return the dataframe
        # Additional preprocessing can be added here
        return df