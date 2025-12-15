from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from scipy.stats import ks_2samp, chi2_contingency, wasserstein_distance, energy_distance
from sklearn.metrics.pairwise import rbf_kernel
from utils.drift_metrics import calculate_psi, jensen_shannon_divergence
from config.settings import DriftConfig


class DriftDetectionAgent:
    def __init__(self, config: DriftConfig):
        self.config = config
    
    def detect_drift(self, baseline: pd.DataFrame, test: pd.DataFrame) -> Dict:
        """
        Main method to detect drift using multiple methods
        """
        results = {}
        
        # Separate numerical and categorical features
        numerical_features = baseline.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = baseline.select_dtypes(include=['object']).columns.tolist()
        
        # Remove the target variable if it exists in features
        if 'income' in numerical_features:
            numerical_features.remove('income')
        if 'income' in categorical_features:
            categorical_features.remove('income')
        
        # Perform statistical drift detection
        if self.config.statistical_tests:
            results['statistical_results'] = self._detect_statistical_drift(
                baseline, test, numerical_features, categorical_features
            )
        
        # Perform classifier-based drift detection
        if self.config.classifier_drift:
            results['classifier_result'] = self._detect_classifier_drift(baseline, test)

        # Perform advanced statistical drift detection
        if hasattr(self.config, 'enable_advanced_stats') and self.config.enable_advanced_stats:
            results['advanced_statistical_results'] = self._detect_statistical_advanced(
                baseline, test, numerical_features
            )
        
        return results
    
    def _compute_mmd(self, x: np.ndarray, y: np.ndarray, gamma: float = 1.0) -> float:
        """
        Compute Maximum Mean Discrepancy (MMD) using RBF kernel
        """
        # subsample if too large to avoid OOM
        if len(x) > 1000:
            x = x[np.random.choice(len(x), 1000, replace=False)]
        if len(y) > 1000:
            y = y[np.random.choice(len(y), 1000, replace=False)]
            
        xx = rbf_kernel(x, x, gamma=gamma)
        yy = rbf_kernel(y, y, gamma=gamma)
        xy = rbf_kernel(x, y, gamma=gamma)
        
        return xx.mean() + yy.mean() - 2 * xy.mean()

    def _detect_statistical_advanced(
        self, 
        baseline: pd.DataFrame, 
        test: pd.DataFrame, 
        numerical_features: List[str]
    ) -> Dict:
        """
        Detect drift using advanced statistical metrics (PSI, JS, Wasserstein, MMD, Energy)
        """
        advanced_report = {}
        
        for col in numerical_features:
            if col in baseline.columns and col in test.columns:
                # Get clean numpy arrays
                base_vals = baseline[col].dropna().values
                test_vals = test[col].dropna().values
                
                # Reshape for MMD/sklearn
                base_r = base_vals.reshape(-1, 1)
                test_r = test_vals.reshape(-1, 1)
                
                # Wasserstein
                wd = wasserstein_distance(base_vals, test_vals)
                
                # Energy Distance
                ed = energy_distance(base_vals, test_vals)
                
                # PSI and JS
                try:
                    # Simple binning for PSI (10 bins)
                    # Use bin edges from baseline to ensure consistent bins
                    bins = np.histogram_bin_edges(base_vals, bins=10)
                    # Add -inf and +inf to handle outliers in test
                    bins[0] = -np.inf
                    bins[-1] = np.inf
                    
                    base_hist, _ = np.histogram(base_vals, bins=bins, density=False)
                    test_hist, _ = np.histogram(test_vals, bins=bins, density=False)
                    
                    # Normalize to proportions
                    base_prop = base_hist / len(base_vals)
                    test_prop = test_hist / len(test_vals)
                    
                    psi_val = calculate_psi(base_prop, test_prop)
                    js_val = jensen_shannon_divergence(base_prop, test_prop)
                except Exception as e:
                    print(f"Error calculating PSI/JS for {col}: {e}")
                    psi_val = 0.0
                    js_val = 0.0

                # MMD
                mmd_val = self._compute_mmd(base_r, test_r)
                
                # Determine drift based on PSI or JS thresholds
                psi_drift = psi_val > getattr(self.config, 'psi_threshold', 0.2)
                js_drift = js_val > getattr(self.config, 'js_threshold', 0.1)
                
                advanced_report[col] = {
                    "wasserstein_distance": wd,
                    "energy_distance": ed,
                    "psi": psi_val,
                    "js_divergence": js_val,
                    "mmd": mmd_val,
                    "drifted_advanced": psi_drift or js_drift
                }
                
        return advanced_report
    
    def _detect_statistical_drift(
        self, 
        baseline: pd.DataFrame, 
        test: pd.DataFrame, 
        numerical_features: List[str], 
        categorical_features: List[str]
    ) -> Dict:
        """
        Detect drift using statistical tests
        """
        drift_report = {}

        # Numerical features: KS test
        for col in numerical_features:
            if col in baseline.columns and col in test.columns:
                stat, p_value = ks_2samp(baseline[col], test[col])
                drift_report[col] = {
                    "type": "numerical",
                    "p_value": p_value,
                    "statistic": stat,
                    "drifted": p_value < self.config.ks_alpha,
                    "baseline_stats": {
                        "mean": baseline[col].mean(),
                        "std": baseline[col].std(),
                        "median": baseline[col].median()
                    },
                    "test_stats": {
                        "mean": test[col].mean(),
                        "std": test[col].std(),
                        "median": test[col].median()
                    }
                }

        # Categorical features: Chi-square test
        for col in categorical_features:
            if col in baseline.columns and col in test.columns:
                # Create contingency table
                baseline_counts = baseline[col].value_counts()
                test_counts = test[col].value_counts()
                
                # Align categories
                all_categories = set(baseline_counts.index) | set(test_counts.index)
                baseline_aligned = [baseline_counts.get(cat, 0) for cat in all_categories]
                test_aligned = [test_counts.get(cat, 0) for cat in all_categories]
                
                # Perform chi-square test
                stat, p_value, dof, expected = chi2_contingency([baseline_aligned, test_aligned])
                
                drift_report[col] = {
                    "type": "categorical",
                    "p_value": p_value,
                    "statistic": stat,
                    "degrees_of_freedom": dof,
                    "drifted": p_value < self.config.chi2_alpha,
                    "baseline_counts": dict(baseline[col].value_counts()),
                    "test_counts": dict(test[col].value_counts())
                }

        return drift_report
    
    def _detect_classifier_drift(self, baseline: pd.DataFrame, test: pd.DataFrame) -> Dict:
        """
        Detect drift using a classifier to distinguish between datasets
        """
        # Prepare data for classification
        baseline_labeled = baseline.copy()
        baseline_labeled['is_test'] = 0
        test_labeled = test.copy()
        test_labeled['is_test'] = 1
        
        combined = pd.concat([baseline_labeled, test_labeled]).sample(frac=1, random_state=42)
        X = combined.drop('is_test', axis=1)
        y = combined['is_test']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train classifier based on config
        if self.config.model_type == 'random_forest':
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
        elif self.config.model_type == 'xgboost':
            clf = xgb.XGBClassifier(random_state=42)
        else:
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
        
        clf.fit(X_train, y_train)
        
        # Evaluate classifier
        train_accuracy = clf.score(X_train, y_train)
        test_accuracy = clf.score(X_test, y_test)
        
        # Calculate AUC
        y_pred_proba = clf.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        # Determine if drift exists based on classifier performance
        drift_detected = test_accuracy > self.config.classifier_threshold
        
        return {
            "classifier_accuracy": test_accuracy,
            "train_accuracy": train_accuracy,
            "auc_score": auc_score,
            "drift_detected": drift_detected,
            "model_used": self.config.model_type,
            "feature_importance": dict(zip(X.columns, clf.feature_importances_))
        }
    
    def combine_results(self, statistical_results: Dict, classifier_result: Dict) -> Dict:
        """
        Combine results from different drift detection methods
        """
        # Count how many features show drift
        drifted_features = [
            feat for feat, result in statistical_results.items() 
            if result.get('drifted', False)
        ]
        
        return {
            'statistical_results': statistical_results,
            'classifier_result': classifier_result,
            'total_features': len(statistical_results),
            'drifted_features_count': len(drifted_features),
            'drift_detected': classifier_result.get('drift_detected', False) or len(drifted_features) > 0,
            'advanced_drift_detected': any(res.get('drifted_advanced', False) for res in statistical_results.values()) if 'drifted_advanced' in str(statistical_results) else False
        }