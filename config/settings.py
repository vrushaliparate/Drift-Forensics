from pydantic import BaseModel
from typing import Optional, Dict, Any


class DataConfig(BaseModel):
    """Configuration for data loading and preprocessing"""
    data_source: str = "uci_adult"
    test_size: float = 0.3
    random_state: int = 42
    drift_simulation: bool = True
    drift_features: Optional[list] = None
    drift_magnitude: float = 0.1


class DriftConfig(BaseModel):
    """Configuration for drift detection methods"""
    statistical_tests: bool = True
    classifier_drift: bool = True
    enable_advanced_stats: bool = True
    ks_alpha: float = 0.05
    chi2_alpha: float = 0.05
    psi_threshold: float = 0.2
    js_threshold: float = 0.1
    classifier_threshold: float = 0.6
    model_type: str = "random_forest"  # random_forest, xgboost


class AnalysisConfig(BaseModel):
    """Configuration for drift analysis"""
    shap_analysis: bool = True
    enable_lime: bool = True
    enable_counterfactuals: bool = True
    shap_model_type: str = "random_forest"
    shap_explainer_method: str = "tree"
    top_features_count: int = 10


class ReasoningConfig(BaseModel):
    """Configuration for reasoning and explanation"""
    use_local_llm: bool = False  # Default to False to avoid model downloads during initial setup
    llm_model_name: str = "facebook/opt-350m"
    template_explanations: bool = True
    explanation_quality: str = "high"  # high, medium, low


class VisualizationConfig(BaseModel):
    """Configuration for visualization"""
    plot_format: str = "html"  # html, png, pdf
    interactive_plots: bool = True
    feature_limit: int = 20
    color_palette: str = "default"