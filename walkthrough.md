# Drift Forensics Enhancement Walkthrough

This document outlines the enhancements made to the Drift Forensics system to improve drift detection, explainability, and error handling.

## 1. Advanced Drift Detection
We integrated advanced statistical metrics into `DriftDetectionAgent` to provide robust drift confirmation beyond simple KS tests.
-   **Population Stability Index (PSI)**: Measures the shift in population distribution.
-   **Jensen-Shannon Divergence**: Quantifies the similarity between two probability distributions.
-   **Wasserstein Distance (Earth Mover's Distance)**: Measures the work needed to transform one distribution into another.
-   **Maximum Mean Discrepancy (MMD)**: A kernel-based statistical test to determine if two samples are drawn from different distributions.

## 2. Advanced Explanations & LIME
We enhanced `DriftAnalysisAgent` to provide deeper insights into *why* drift is occurring.
-   **LIME (Local Interpretable Model-agnostic Explanations)**: Explains individual drifted instances by approximating the model locally.
-   **Counterfactual Analysis**: Suggests how feature values would need to change to match the baseline distribution.
-   **Robust Error Handling**: Added `try-except` blocks around SHAP and LIME calculations to ensure the pipeline continues even if one analysis fails.

## 3. Research-Grade Visualization & Reporting
We completely overhauled `utils/visualization.py` to produce publication-ready outputs and a comprehensive narrative report.

### New Visualizations
All plots are generated in both **Interactive HTML** (Plotly) and **Static PNG** (Matplotlib) formats to support both browser exploration and PDF reporting.
-   **Radar Chart**: Compares PSI, Wasserstein, Jensen-Shannon, and MMD metrics for top features in a single view.
-   **3D/2D PCA Projection**: visualizes the global "Latent Space" shift between Baseline and Test datasets.
-   **Temporal Drift Evolution**: Simulates how drift evolves over time-batches (simulated 10 batches).
-   **LIME Explanation Grid**: A grid of local explanations for the top most drifted instances.
-   **Counterfactual Shift Overlay**: Histogram showing Original vs Counterfactual (corrected) distributions.

### Enhanced PDF Report
The PDF report is now a professional, detailed document featuring:
-   **Embedded Visualizations**: Static PNG charts are automatically inserted into the PDF.
-   **Narrative Explanations**: Concise definitions of statistical metrics (PSI, Wasserstein) for non-technical stakeholders.
-   **Detailed Tables**: Styled tables for top drifting features with SHAP impact and interpretation.
-   **Actionable Insights**: Clear recommendations rooted in the analysis.

## 4. Directory Structure
The system now organizes outputs cleanly:
```
results/
└── <timestamp>/
    ├── report.pdf               # Comprehensive PDF Report
    └── visualizations/          # All generated charts
        ├── drift_radar_chart.html
        ├── drift_radar_static.png
        ├── pca_projection_3d.html
        ├── pca_projection_static.png
        ├── ... (other plots)
```

## 5. Verification
A `debug_main.py` script was created and successfully executed to verify the full pipeline on a subsample of data. It confirmed:
1.  All advanced metrics are calculated.
2.  LIME and Counterfactuals run without error.
3.  `visualizations/` directory is populated with HTML and PNG files.
4.  `report.pdf` is generated with embedded charts and detailed text.

To view the interactive plots, simply open the `.html` files in any web browser.
