import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency


def calculate_psi(base_proportions: np.array, test_proportions: np.array) -> float:
    """
    Calculate Population Stability Index between two distributions
    """
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    base_proportions = np.clip(base_proportions, epsilon, 1.0 - epsilon)
    test_proportions = np.clip(test_proportions, epsilon, 1.0 - epsilon)
    
    psi_values = (test_proportions - base_proportions) * np.log(test_proportions / base_proportions)
    total_psi = np.sum(psi_values)
    
    return total_psi


def jensen_shannon_divergence(p: np.array, q: np.array) -> float:
    """
    Calculate Jensen-Shannon divergence between two probability distributions
    """
    # Normalize the distributions
    p = p / p.sum()
    q = q / q.sum()
    
    # Calculate average distribution
    m = 0.5 * (p + q)
    
    # Calculate Kullback-Leibler divergence
    kl_pm = np.sum(p * np.log(p / m + 1e-10))  # Adding small value to prevent log(0)
    kl_qm = np.sum(q * np.log(q / m + 1e-10))
    
    # Jensen-Shannon divergence
    js_div = 0.5 * kl_pm + 0.5 * kl_qm
    
    return js_div


def kolmogorov_smirnov_test(base_sample: pd.Series, test_sample: pd.Series) -> dict:
    """
    Perform Kolmogorov-Smirnov test for numerical features
    """
    statistic, p_value = ks_2samp(base_sample, test_sample)
    
    return {
        'statistic': statistic,
        'p_value': p_value,
        'drift_detected': p_value < 0.05
    }


def chi_square_test(base_series: pd.Series, test_series: pd.Series) -> dict:
    """
    Perform Chi-square test for categorical features
    """
    # Create contingency table
    contingency_table = pd.crosstab(base_series, test_series)
    statistic, p_value, dof, expected = chi2_contingency(contingency_table)
    
    return {
        'statistic': statistic,
        'p_value': p_value,
        'degrees_of_freedom': dof,
        'drift_detected': p_value < 0.05
    }