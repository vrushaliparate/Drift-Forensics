from typing import Dict, List
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap
try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
from config.settings import AnalysisConfig


class DriftAnalysisAgent:
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.model = None
        self.explainer = None
        self.shap_values = None
    
    def analyze_drift_features(self, baseline: pd.DataFrame, test: pd.DataFrame) -> Dict:
        """
        Analyze which features contribute most to drift using SHAP
        """
        # Prepare combined dataset for training classifier that distinguishes datasets
        baseline_labeled = baseline.copy()
        baseline_labeled['is_test'] = 0
        test_labeled = test.copy()
        test_labeled['is_test'] = 1
        
        combined = pd.concat([baseline_labeled, test_labeled]).sample(frac=1, random_state=42)
        X = combined.drop('is_test', axis=1)
        y = combined['is_test']
        
        # Train model for SHAP analysis
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.model.fit(X_train, y_train)
        
        # Compute SHAP values
        try:
            self.explainer = shap.TreeExplainer(self.model)
            shap_values = self.explainer.shap_values(X_test)

        except Exception as e:
            print(f"CRITICAL ERROR in SHAP analysis: {e}")
            import traceback
            traceback.print_exc()
            return {
                'feature_importance': pd.DataFrame(),
                'top_drifted_features': pd.DataFrame(),
                'shap_values': None,
                'expected_value': 0,
                'error': str(e)
            }

        # SHAP can return different formats depending on the model and task
        if isinstance(shap_values, list):
            # For binary classification, SHAP returns a list of arrays for each class
            # Use the SHAP values for the positive class (class 1)
            shap_values_array = shap_values[1]
        elif len(shap_values.shape) == 3:
            # If shape is (samples, features, classes), take class 1
            shap_values_array = shap_values[:, :, 1]
        else:
            # Otherwise, use the values as they are (regression or binary with single output)
            shap_values_array = shap_values

        self.shap_values = shap_values_array

        # Calculate feature importance based on SHAP values
        mean_abs_shap_values = np.mean(np.abs(shap_values_array), axis=0)
        
        # Ensure mean_abs_shap_values is 1-dimensional matching features
        if mean_abs_shap_values.ndim > 1:
            mean_abs_shap_values = mean_abs_shap_values.flatten()
            
        feature_importance = pd.DataFrame({
            'feature': X_test.columns.tolist(),
            'mean_abs_shap': mean_abs_shap_values
        }).sort_values(by='mean_abs_shap', ascending=False)
        
        # Get top features contributing to drift
        top_features = feature_importance.head(self.config.top_features_count)
        
        return {
            'feature_importance': feature_importance,
            'top_drifted_features': top_features,
            'shap_values': shap_values,
            'expected_value': self.explainer.expected_value
        }
    
    def get_drift_contributions(self, baseline: pd.DataFrame, test: pd.DataFrame) -> Dict:
        """
        Quantify how much each feature contributes to the drift
        """
        if self.shap_values is None:
            # Run analysis first if not done
            self.analyze_drift_features(baseline, test)
        
        # Prepare combined dataset to map SHAP values correctly
        baseline_labeled = baseline.copy()
        baseline_labeled['is_test'] = 0
        test_labeled = test.copy()
        test_labeled['is_test'] = 1
        
        combined = pd.concat([baseline_labeled, test_labeled]).sample(frac=1, random_state=42)
        X_combined = combined.drop('is_test', axis=1)
        y_combined = combined['is_test']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, y_combined, test_size=0.2, random_state=42
        )
        
        # Calculate SHAP-based feature contributions
        baseline_idx = y_test[y_test == 0].index
        test_idx = y_test[y_test == 1].index
        
        baseline_shap = self.shap_values[y_test.values == 0] if len(self.shap_values.shape) == 2 else self.shap_values[:, y_test.values == 0]
        test_shap = self.shap_values[y_test.values == 1] if len(self.shap_values.shape) == 2 else self.shap_values[:, y_test.values == 1]
        
        # Calculate average absolute SHAP values for each group
        baseline_mean_abs_shap = np.mean(np.abs(baseline_shap), axis=0)
        test_mean_abs_shap = np.mean(np.abs(test_shap), axis=0)
        
        # Calculate the difference as the drift contribution
        drift_contribution = test_mean_abs_shap - baseline_mean_abs_shap
        
        drift_contributions_df = pd.DataFrame({
            'feature': X_test.columns,
            'baseline_shap_importance': baseline_mean_abs_shap,
            'test_shap_importance': test_mean_abs_shap,
            'drift_contribution': drift_contribution,
            'abs_drift_contribution': np.abs(drift_contribution)
        }).sort_values(by='abs_drift_contribution', ascending=False)
        
        return {
            'feature_drift_contributions': drift_contributions_df,
            'total_drift_magnitude': np.sum(np.abs(drift_contribution))
        }
    
    def rank_features_by_drift_impact(self, drift_contributions: pd.DataFrame) -> pd.DataFrame:
        """
        Rank features based on their contribution to drift
        """
        return drift_contributions.sort_values(by='abs_drift_contribution', ascending=False)

    def explain_with_lime(self, baseline: pd.DataFrame, test: pd.DataFrame, top_features: List[str] = None) -> Dict:
        """
        Explain drift using LIME on instances that are most 'test-like' according to the classifier
        """
        if not LIME_AVAILABLE or not getattr(self.config, 'enable_lime', False):
            return {"error": "LIME not available or disabled"}
            
        results = {}
        try:
            # We use the same classifier model trained in analyze_drift_features
            # If not available, we need to retrain (omitted for brevity, assuming analyze called first)
            if self.model is None:
                return {"error": "Model not trained. Call analyze_drift_features first."}
                
            # Create LIME explainer on baseline data (training data for the drift classifier)
            # We need X_train which was used to fit self.model.
            # Re-creating X and y from baseline/test to be safe
            baseline_labeled = baseline.copy()
            baseline_labeled['is_test'] = 0
            test_labeled = test.copy()
            test_labeled['is_test'] = 1
            combined = pd.concat([baseline_labeled, test_labeled]).sample(frac=1, random_state=42)
            X = combined.drop('is_test', axis=1)
            y = combined['is_test']
            
            # Identify categorical features for LIME
            categorical_features = [i for i, col in enumerate(X.columns) 
                                if X[col].dtype == 'object' or len(X[col].unique()) < 10]
            
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X.values,
                feature_names=X.columns.tolist(),
                class_names=['baseline', 'test'],
                categorical_features=categorical_features,
                mode='classification'
            )
            
            # Explain a few instances from the TEST set that are most confidently predicted as Test
            # (i.e. highly drifted instances)
            # Find high prob test instances
            X_test_only = test.sample(min(len(test), 100), random_state=42) # Sample test data
            probs = self.model.predict_proba(X_test_only)
            # Sort by probability of class 1 (Test)
            top_drift_indices = np.argsort(probs[:, 1])[-3:] # Top 3 drift instances
            
            lime_explanations = []
            for idx in top_drift_indices:
                # Get the instance
                instance = X_test_only.iloc[idx]
                exp = explainer.explain_instance(
                    instance.values, 
                    self.model.predict_proba, 
                    num_features=5
                )
                lime_explanations.append(exp.as_list())
                
            results['lime_explanations'] = lime_explanations
            
        except Exception as e:
            print(f"Error in LIME explanation: {e}")
            results['error'] = str(e)
            
        return results

    def explain_with_counterfactuals(self, baseline: pd.DataFrame, test: pd.DataFrame, top_feature: str) -> Dict:
        """
        Simple counterfactual analysis: "How much would {top_feature} need to change to make test look like baseline?"
        """
        if not getattr(self.config, 'enable_counterfactuals', False):
            return {}
            
        results = {}
        try:
            # Simple heuristic: Compare means and suggest shift
            if top_feature in baseline.columns and top_feature in test.columns:
                if pd.api.types.is_numeric_dtype(baseline[top_feature]):
                    base_mean = baseline[top_feature].mean()
                    test_mean = test[top_feature].mean()
                    diff = base_mean - test_mean
                    
                    results['counterfactual_suggestion'] = (
                        f"To match the baseline distribution, the average value of '{top_feature}' "
                        f"in the test set would need to shift by {diff:.4f}."
                    )
                else:
                    results['counterfactual_suggestion'] = "Counterfactuals for categorical features not yet implemented."
        except Exception as e:
             results['error'] = str(e)
             
        return results