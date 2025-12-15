from typing import Dict, List
import pandas as pd
import numpy as np
from datetime import datetime
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config.settings import ReasoningConfig


# Templates for different types of drift explanations
DRIFT_EXPLANATION_TEMPLATES = {
    'numerical_shift': [
        "Feature '{feature}' exhibits a statistically significant shift ({stat_type}) with p-value {p_value:.4f}. "
        "The distribution changed from baseline mean {baseline_mean:.3f} (std {baseline_std:.3f}) to "
        "test mean {test_mean:.3f} (std {test_std:.3f}), indicating potential changes in data collection "
        "process or underlying population characteristics.",
        
        "A notable change in '{feature}' values suggests possible drift in the data generating process. "
        "The mean value changed by {diff_percent:.1f}% ({baseline_mean:.3f} → {test_mean:.3f}), "
        "which may impact model performance if this feature is important for predictions."
    ],
    
    'categorical_distribution_change': [
        "The distribution of categories in feature '{feature}' significantly differs between baseline "
        "and test data (Chi-square p-value: {p_value:.4f}). Specifically, the proportion of '{dominant_cat}' "
        "changed from {baseline_prop:.3f} to {test_prop:.3f}, suggesting possible bias or "
        "distribution shift in the data source.",
        
        "Category distribution for '{feature}' shows evidence of drift. The frequency of key categories "
        "has changed, with '{category}' shifting from {baseline_freq:.1f}% to {test_freq:.1f}% of values. "
        "This could reflect changes in the population or data collection methodology."
    ],
    
    'high_classifier_performance': [
        "The binary classifier achieved {accuracy:.3f} accuracy in distinguishing between baseline "
        "and test datasets, significantly above the random expectation of 0.5. This confirms the "
        "presence of multivariate drift affecting multiple features simultaneously.",
        
        "With classifier accuracy of {accuracy:.3f}, the model can reliably differentiate between "
        "baseline and test data, indicating substantial distributional differences across multiple "
        "dimensions that may impact model reliability."
    ],


    'advanced_shift': [
        "Advanced statistical metrics confirm drift in '{feature}':\n"
        "- PSI: {psi:.4f} ({psi_severity})\n"
        "- Wasserstein Distance: {wd:.4f}\n"
        "- Jensen-Shannon Divergence: {js:.4f}\n"
        "- MMD: {mmd:.4f}\n"
        "These metrics provide a robust confirmation of distribution shift beyond standard tests.",
        
        "Detailed drift analysis for '{feature}':\n"
        "The Population Stability Index (PSI) is {psi:.4f}, indicating {psi_severity} shift. "
        "Wasserstein distance of {wd:.4f} and Energy distance of {ed:.4f} further quantify the magnitude of this drift."
    ]
}


class ExplanationGenerator:
    def __init__(self, template_config=None):
        self.templates = DRIFT_EXPLANATION_TEMPLATES
        self.template_config = template_config or {}
    
    def generate_numerical_explanation(self, feature_name: str, baseline_stats: Dict, 
                                      test_stats: Dict, statistical_result: Dict) -> str:
        """
        Generate explanation for numerical feature drift
        """
        baseline_mean = baseline_stats.get('mean', 0)
        baseline_std = baseline_stats.get('std', 0)
        test_mean = test_stats.get('mean', 0)
        test_std = test_stats.get('std', 0)
        p_value = statistical_result.get('p_value', 1.0)
        stat_type = statistical_result.get('stat_type', 'KS-statistic')
        
        # Calculate percentage difference
        if baseline_mean != 0:
            diff_percent = ((test_mean - baseline_mean) / abs(baseline_mean)) * 100
        else:
            diff_percent = float('inf') if test_mean > 0 else 0
        
        # Select appropriate template
        template = self.templates['numerical_shift'][0]
        
        explanation = template.format(
            feature=feature_name,
            stat_type=stat_type,
            p_value=p_value,
            baseline_mean=baseline_mean,
            baseline_std=baseline_std,
            test_mean=test_mean,
            test_std=test_std,
            diff_percent=abs(diff_percent)
        )
        
        return explanation
    
    def generate_categorical_explanation(self, feature_name: str, baseline_counts: Dict, 
                                        test_counts: Dict, statistical_result: Dict) -> str:
        """
        Generate explanation for categorical feature drift
        """
        p_value = statistical_result.get('p_value', 1.0)
        
        # Find dominant categories
        baseline_total = sum(baseline_counts.values())
        test_total = sum(test_counts.values())
        
        # Find the category with the largest change
        max_change_cat = ""
        max_change_val = 0
        baseline_props = {k: v/baseline_total for k, v in baseline_counts.items()}
        test_props = {k: v/test_total for k, v in test_counts.items()}
        
        for cat in set(list(baseline_props.keys()) + list(test_props.keys())):
            baseline_prop = baseline_props.get(cat, 0)
            test_prop = test_props.get(cat, 0)
            change = abs(test_prop - baseline_prop)
            if change > max_change_val:
                max_change_val = change
                max_change_cat = cat
        
        baseline_prop = baseline_props.get(max_change_cat, 0)
        test_prop = test_props.get(max_change_cat, 0)
        
        # Format counts to percentages
        baseline_freq = baseline_prop * 100
        test_freq = test_prop * 100
        
        # Select appropriate template
        template = self.templates['categorical_distribution_change'][0]
        
        explanation = template.format(
            feature=feature_name,
            p_value=p_value,
            dominant_cat=max_change_cat,
            baseline_prop=baseline_prop,
            test_prop=test_prop,
            category=max_change_cat,
            baseline_freq=baseline_freq,
            test_freq=test_freq
        )
        
        return explanation
    
    def generate_advanced_explanation(self, feature_name: str, advanced_result: Dict) -> str:
        """
        Generate explanation for advanced statistical drift
        """
        psi = advanced_result.get('psi', 0.0)
        wd = advanced_result.get('wasserstein_distance', 0.0)
        js = advanced_result.get('js_divergence', 0.0)
        mmd = advanced_result.get('mmd', 0.0)
        ed = advanced_result.get('energy_distance', 0.0)
        
        psi_severity = "significant" if psi > 0.2 else "moderate" if psi > 0.1 else "negligible"
        
        template = self.templates['advanced_shift'][0]
        
        explanation = template.format(
            feature=feature_name,
            psi=psi,
            psi_severity=psi_severity,
            wd=wd,
            js=js,
            mmd=mmd,
            ed=ed
        )
        
        return explanation


class LocalLLMReasoner:
    def __init__(self, model_name: str = "facebook/opt-350m"):
        """
        Initialize local LLM for generating explanations
        """
        # Only initialize if the configuration allows it
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        
        # Since we're setting use_local_llm to False initially, we won't initialize the LLM
        # This can be initialized later when needed
        pass
        
    def generate_explanation(self, drift_data: Dict, max_length: int = 200) -> str:
        """
        Generate detailed explanation using local LLM
        For now, return a placeholder since LLM is not initialized
        """
        return "LLM-based explanation would appear here when enabled"


class HybridReasoner:
    def __init__(self, config: ReasoningConfig):
        self.config = config
        self.explanation_generator = ExplanationGenerator()
        self.llm_reasoner = LocalLLMReasoner(config.llm_model_name) if config.use_local_llm else None
    
    def generate_explanation(self, drift_report: Dict) -> str:
        """
        Generate comprehensive explanation combining template and LLM approaches
        """
        # First, get template-based explanations for each drifted feature
        template_explanations = []
        
        drifted_results = drift_report.get('statistical_results', {})
        for feature, results in drifted_results.items():
            if results.get('drifted', False):
                if results['type'] == 'numerical':
                    baseline_stats = results.get('baseline_stats', {})
                    test_stats = results.get('test_stats', {})
                    
                    explanation = self.explanation_generator.generate_numerical_explanation(
                        feature, baseline_stats, test_stats, results
                    )
                    template_explanations.append(explanation)
                    
                elif results['type'] == 'categorical':
                    baseline_counts = results.get('baseline_counts', {})
                    test_counts = results.get('test_counts', {})
                    
                    explanation = self.explanation_generator.generate_categorical_explanation(
                        feature, baseline_counts, test_counts, results
                    )
                    explanation = self.explanation_generator.generate_categorical_explanation(
                        feature, baseline_counts, test_counts, results
                    )
                    template_explanations.append(explanation)
        
        # Add advanced statistical explanations
        advanced_results = drift_report.get('advanced_statistical_results', {})
        for feature, results in advanced_results.items():
            if results.get('drifted_advanced', False):
                explanation = self.explanation_generator.generate_advanced_explanation(feature, results)
                template_explanations.append(explanation)
        
        # Generate multivariate explanation if classifier detected drift
        multivariate_explanation = ""
        classifier_result = drift_report.get('classifier_result', {})
        if classifier_result.get('drift_detected', False):
            accuracy = classifier_result.get('classifier_accuracy', 0.5)
            template = DRIFT_EXPLANATION_TEMPLATES['high_classifier_performance'][0]
            multivariate_explanation = template.format(accuracy=accuracy)
        
        # Combine template explanations
        combined_explanation = "\n\n".join(template_explanations)
        if multivariate_explanation:
            combined_explanation += f"\n\n{multivariate_explanation}"
        
        # If LLM is enabled, enhance the explanation
        if self.config.use_local_llm and self.llm_reasoner:
            # For now, just return the template-based explanation
            # LLM integration will happen in future enhancements
            pass
        
        return combined_explanation


class ReasoningAgent:
    def __init__(self, config: ReasoningConfig):
        self.config = config
        self.hybrid_reasoner = HybridReasoner(config)
    
    def generate_explanation(self, drift_report: Dict) -> str:
        """
        Main method to generate comprehensive explanation of drift
        """
        return self.hybrid_reasoner.generate_explanation(drift_report)
    
    def create_recommendations(self, drift_report: Dict) -> List[str]:
        """
        Provide actionable recommendations based on drift findings
        """
        recommendations = []
        
        # Check for specific types of drift
        drifted_results = drift_report.get('statistical_results', {})
        
        # Count drifted features
        num_drifted = sum(1 for v in drifted_results.values() if v.get('drifted', False))
        total_features = len(drifted_results)
        
        if num_drifted > total_features * 0.3:  # More than 30% of features drifted
            recommendations.append(
                "Significant data drift detected across multiple features. "
                "Consider retraining the model with recent data to ensure performance."
            )
        elif num_drifted > 0:
            recommendations.append(
                f"Drift detected in {num_drifted} out of {total_features} features. "
                "Review the impacted features and consider targeted model updates."
            )
        
        # Check classifier accuracy for multivariate drift
        classifier_result = drift_report.get('classifier_result', {})
        if classifier_result.get('drift_detected', False):
            recommendations.append(
                f"Multivariate drift detected (classifier accuracy: {classifier_result['classifier_accuracy']:.3f}). "
                "The relationship between features may have changed, potentially requiring model retraining."
            )
        
        # Specific recommendations for top features
        top_drifted = drift_report.get('top_drifted_features', pd.DataFrame())
        if not top_drifted.empty:
            for feature in top_drifted.head(3)['feature']:
                recommendations.append(
                    f"Feature '{feature}' significantly contributed to drift. "
                    f"Investigate data collection processes for this feature."
                )
        
        # Data quality recommendations
        recommendations.append(
            "Implement ongoing monitoring to catch future drift early. "
            "Consider setting up alerts for significant changes in data distribution."
        )
        
        return recommendations
    
    def format_output(self, drift_report: Dict, baseline_data: pd.DataFrame, test_data: pd.DataFrame) -> Dict:
        """
        Format results for end-user consumption
        """
        formatted_output = {
            'timestamp': datetime.now().isoformat(),
            'drift_detected': drift_report.get('drift_detected', False),
            'explanation': self.generate_explanation(drift_report),
            'recommendations': self.create_recommendations(drift_report),
            'summary_statistics': {
                'total_features': len(drift_report.get('statistical_results', {})),
                'drifted_features_count': sum(1 for v in drift_report.get('statistical_results', {}).values() 
                                            if v.get('drifted', False)),
                'classifier_accuracy': drift_report.get('classifier_result', {}).get('classifier_accuracy', 0.5)
            },
            'top_drifted_features': drift_report.get('top_drifted_features', pd.DataFrame())
        }
        
        return formatted_output