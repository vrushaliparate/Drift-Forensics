from typing import Dict, List
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib import colors
import io
import os


class DriftVisualization:
    def __init__(self):
        self.figures = {}
    
    def _save_figure(self, fig, output_dir: str, name: str):
        """
        Helper to save figure as HTML and PNG
        """
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Save HTML (Interactive)
        fig.write_html(os.path.join(output_dir, f"{name}.html"))
        
        # Save PNG (Static)
        # requires kaleido or orca. If not available, we might fail.
        # We'll try/except it.
        try:
            fig.write_image(os.path.join(output_dir, f"{name}.png"))
        except Exception as e:
            print(f"Warning: Could not save PNG for {name}: {e}")

    def create_feature_drift_plot(self, drift_results: Dict, output_dir: str = None):
        """
        Creates visualization for drifted features
        """
        # Prepare data for visualization
        features = []
        p_values = []
        drift_status = []
        
        for feature, result in drift_results.items():
            features.append(feature)
            p_values.append(result.get('p_value', 1.0))
            drift_status.append(result.get('drifted', False))
        
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'Feature': features,
            'P_Value': p_values,
            'Drift_Detected': drift_status
        })
        
        # Sort by p-value (most significant drift first)
        df = df.sort_values('P_Value')
        
        # Create horizontal bar chart
        fig = px.bar(df, 
                     x='P_Value', 
                     y='Feature', 
                     color='Drift_Detected',
                     orientation='h',
                     title='Feature-wise Drift Detection',
                     color_discrete_map={True: 'red', False: 'lightblue'})
        
        # Add significance line at α=0.05
        fig.add_vline(x=0.05, line_dash="dash", line_color="red", 
                      annotation_text="α=0.05", annotation_position="top right")
        
        if output_dir:
            self._save_figure(fig, output_dir, "feature_drift")
            
        self.figures['feature_drift'] = fig
        return fig

    def create_psi_plot(self, psi_scores: Dict[str, float], output_dir: str = None):
        """
        Creates visualization for Population Stability Index (PSI)
        """
        if not psi_scores:
            return None
            
        features = list(psi_scores.keys())
        scores = list(psi_scores.values())
        
        df = pd.DataFrame({'Feature': features, 'PSI': scores})
        df = df.sort_values('PSI', ascending=True)
        
        # Color coding for PSI severity
        # < 0.1: No change (Green)
        # 0.1 - 0.2: Minor change (Yellow)
        # > 0.2: Significant change (Red)
        def get_color(psi):
            if psi < 0.1: return 'green'
            elif psi < 0.2: return 'yellow'
            else: return 'red'
            
        df['Color'] = df['PSI'].apply(get_color)
        
        fig = px.bar(df, x='PSI', y='Feature', orientation='h',
                     title='Population Stability Index (PSI) by Feature',
                     color='Color',
                     color_discrete_map={'green': 'lightgreen', 'yellow': 'yellow', 'red': 'red'})
        
        # Add thresholds
        fig.add_vline(x=0.1, line_dash="dash", line_color="green", annotation_text="0.1", annotation_position="top right")
        fig.add_vline(x=0.2, line_dash="dash", line_color="red", annotation_text="0.2", annotation_position="top right")
        
        if output_dir:
            self._save_figure(fig, output_dir, "psi_scores")
            
        self.figures['psi_scores'] = fig
        return fig
    
    def create_distribution_comparison(self, baseline_data: pd.DataFrame, 
                                     test_data: pd.DataFrame, 
                                     feature_list: List[str] = None,
                                     output_dir: str = None):
        """
        Creates side-by-side distribution plots for comparison
        """
        if feature_list is None:
            # Select numerical features for visualization
            numerical_features = baseline_data.select_dtypes(include=[np.number]).columns[:4].tolist()
            feature_list = numerical_features
        
        n_features = min(len(feature_list), 4)
        if n_features == 0:
            return None
        
        fig = make_subplots(
            rows=n_features//2 + (n_features % 2), cols=2,
            subplot_titles=[f'Distribution: {feat}' for feat in feature_list]
        )
        
        row, col = 1, 1
        for i, feature in enumerate(feature_list[:n_features]):
            if feature in baseline_data.columns and feature in test_data.columns:
                # Add baseline histogram
                fig.add_trace(
                    go.Histogram(x=baseline_data[feature], name=f'{feature} (Baseline)', opacity=0.7),
                    row=row, col=col
                )
                # Add test histogram
                fig.add_trace(
                    go.Histogram(x=test_data[feature], name=f'{feature} (Test)', opacity=0.7),
                    row=row, col=col
                )
                
                col = col + 1 if col < 2 else 1
                row = row + 1 if col == 1 else row
        
        fig.update_layout(height=300*n_features//2, showlegend=True,
                         title_text="Distribution Comparison: Baseline vs Test")
        
        if output_dir:
            self._save_figure(fig, output_dir, "distribution_comparison")
            
        self.figures['distribution_comparison'] = fig
        return fig
    
    def create_shap_plot(self, shap_values: np.ndarray, feature_names: List[str], 
                        max_display: int = 10, output_dir: str = None):
        """
        Creates SHAP importance plot
        """
        # Calculate mean absolute SHAP values
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        
        # Create DataFrame and sort
        shap_df = pd.DataFrame({
            'feature': feature_names,
            'mean_abs_shap': mean_abs_shap
        }).sort_values('mean_abs_shap', ascending=True)  # Ascending for horizontal bar chart
        
        # Get top features
        top_shap = shap_df.tail(max_display)
        
        fig = px.bar(top_shap, 
                     x='mean_abs_shap', 
                     y='feature',
                     orientation='h',
                     title='Top Features Contributing to Drift (SHAP Values)')
        
        if output_dir:
            self._save_figure(fig, output_dir, "shap_impact")
            
        self.figures['shap_impact'] = fig
        return fig
    
    def create_overall_drift_summary(self, classifier_accuracy: float, output_dir: str = None):
        """
        Creates a summary visualization of overall drift
        """
        fig = go.Figure()
        
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=classifier_accuracy,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Overall Drift Severity"},
            gauge={
                'axis': {'range': [None, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.5], 'color': "lightgreen"},
                    {'range': [0.5, 0.7], 'color': "yellow"},
                    {'range': [0.7, 1], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.6
                }
            }
        ))
        
        if output_dir:
            self._save_figure(fig, output_dir, "overall_summary")
            
        if output_dir:
            self._save_figure(fig, output_dir, "overall_summary")
            
        self.figures['overall_summary'] = fig
        return fig

    def create_radar_chart(self, drift_report: Dict, output_dir: str = None):
        """
        Creates a radar chart comparing different drift metrics for top features
        """
        advanced_results = drift_report.get('advanced_statistical_results', {})
        if not advanced_results:
            return None

        # Select top 3 features by PSI
        sorted_features = sorted(advanced_results.items(), key=lambda x: x[1].get('psi', 0), reverse=True)[:3]
        
        categories = ['PSI', 'Wasserstein', 'Jensen-Shannon', 'MMD']
        
        fig = go.Figure()

        for feature, metrics in sorted_features:
            values = [
                metrics.get('psi', 0),
                metrics.get('wasserstein_distance', 0),
                metrics.get('js_divergence', 0),
                metrics.get('mmd', 0)
            ]
            
            # Normalize for visualization if needed, but raw usage is okay for now
            # Close the polygon
            values.append(values[0])
            cats = categories + [categories[0]]
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=cats,
                fill='toself',
                name=feature
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                visible=True,
                range=[0, max(1.0, max([m.get('psi', 0) for f, m in sorted_features]))] # Dynamic range
                )),
            showlegend=True,
            title="Multi-Metric Drift Comparison (Radar Chart)"
        )
        
        if output_dir:
            self._save_figure(fig, output_dir, "drift_radar_chart")
            
            # Matplotlib version for PDF
            try:
                plt.figure(figsize=(8, 8))
                # Radar requires complex implementation in mpl, simplified bar chart for PDF
                plt.clf()
                width = 0.2
                x = np.arange(len(categories))
                
                for i, (feature, metrics) in enumerate(sorted_features):
                    values = [
                        metrics.get('psi', 0),
                        metrics.get('wasserstein_distance', 0),
                        metrics.get('js_divergence', 0),
                        metrics.get('mmd', 0)
                    ]
                    plt.bar(x + i*width, values, width, label=feature)
                
                plt.xlabel('Metrics')
                plt.ylabel('Score')
                plt.title('Multi-Metric Comparison')
                plt.xticks(x + width, categories)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "drift_radar_static.png"))
                plt.close()
            except Exception as e:
                print(f"Error saving static radar: {e}")

        return fig

    def create_pca3d_plot(self, baseline: pd.DataFrame, test: pd.DataFrame, output_dir: str = None):
        """
        Creates a 3D PCA plot to visualize the latent space drift
        """
        # Downsample for performance
        bas_sample = baseline.sample(min(len(baseline), 1000), random_state=42)
        tst_sample = test.sample(min(len(test), 1000), random_state=42)
        
        # Only numeric
        num_cols = baseline.select_dtypes(include=[np.number]).columns
        
        # Scale
        scaler = StandardScaler()
        b_scaled = scaler.fit_transform(bas_sample[num_cols].dropna())
        t_scaled = scaler.transform(tst_sample[num_cols].dropna())
        
        # PCA
        pca = PCA(n_components=3)
        combined = np.vstack([b_scaled, t_scaled])
        pca_res = pca.fit_transform(combined)
        
        b_pca = pca_res[:len(b_scaled)]
        t_pca = pca_res[len(b_scaled):]
        
        df_pca = pd.DataFrame(pca_res, columns=['PC1', 'PC2', 'PC3'])
        df_pca['Dataset'] = ['Baseline'] * len(b_scaled) + ['Test'] * len(t_scaled)
        
        fig = px.scatter_3d(df_pca, x='PC1', y='PC2', z='PC3', color='Dataset',
                            title='3D PCA Projection: Baseline vs Test',
                            opacity=0.6)
                            
        if output_dir:
            self._save_figure(fig, output_dir, "pca_projection_3d")
            
            # 2D Static for PDF
            try:
                plt.figure(figsize=(10, 6))
                sns.scatterplot(x=df_pca['PC1'], y=df_pca['PC2'], hue=df_pca['Dataset'], alpha=0.6)
                plt.title("Latent Space Projection (PCA 2D)")
                plt.savefig(os.path.join(output_dir, "pca_projection_static.png"))
                plt.close()
            except Exception as e:
                print(f"Error static PCA: {e}")
                
        return fig

    def create_temporal_drift_plot(self, baseline: pd.DataFrame, test: pd.DataFrame, output_dir: str = None):
        """
        Simulates temporal drift by batching the test data
        """
        # Batch test data into 10 chunks
        n_chunks = 10
        chunks = np.array_split(test, n_chunks)
        
        drift_scores = []
        batch_ids = []
        
        # We'll use Wasserstein distance on the top feature as a proxy for "Overall Drift"
        # Find top numeric feature
        num_cols = baseline.select_dtypes(include=[np.number]).columns
        if len(num_cols) == 0: return None
        
        # Just pick the first one or one with high variance for demo
        target_col = num_cols[0] 
        base_vals = baseline[target_col].dropna()
        
        from scipy.stats import wasserstein_distance
        
        for i, chunk in enumerate(chunks):
            chunk_vals = chunk[target_col].dropna()
            wd = wasserstein_distance(base_vals, chunk_vals)
            drift_scores.append(wd)
            batch_ids.append(f"Batch {i+1}")
            
        fig = px.line(x=batch_ids, y=drift_scores, markers=True,
                      title=f'Simulated Temporal Drift Evolution ({target_col})',
                      labels={'x': 'Time Batch', 'y': 'Wasserstein Distance'})
                      
        if output_dir:
            self._save_figure(fig, output_dir, "temporal_drift_evolution")
            
            # Static
            try:
                plt.figure(figsize=(10, 5))
                plt.plot(batch_ids, drift_scores, marker='o', linestyle='-')
                plt.title(f'Temporal Drift Trend ({target_col})')
                plt.xlabel("Batch")
                plt.ylabel("Wasserstein Distance")
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.savefig(os.path.join(output_dir, "temporal_drift_static.png"))
                plt.close()
            except Exception as e:
                 print(f"Error static temporal: {e}")

        return fig

    def create_lime_grid(self, lime_results: List, output_dir: str = None):
        """
        Creates a visualization of LIME explanations
        """
        if not lime_results or not isinstance(lime_results, list):
            return None
            
        # Limit to top 4 for grid
        explanations = lime_results[:4]
        n_exps = len(explanations)
        
        # Plotly Grid? LIME outputs list of (feature, weight) tuples
        # Let's make a subplot bar chart
        rows = 2
        cols = 2
        
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"Instance {i+1} Explanation" for i in range(n_exps)])
        
        row, col = 1, 1
        for i, exp in enumerate(explanations):
            # exp is list of (feature_cond, weight)
            feats = [e[0] for e in exp]
            weights = [e[1] for e in exp]
            
            fig.add_trace(go.Bar(x=weights, y=feats, orientation='h', name=f"Inst {i+1}"), row=row, col=col)
            
            col += 1
            if col > cols:
                col = 1
                row += 1
                
        fig.update_layout(height=600, title_text="LIME Local Explanations (Top Drifted Instances)")
        
        if output_dir:
            self._save_figure(fig, output_dir, "lime_explanation_grid")
            
            # Matplotlib Static
            try:
                fig_mpl, axes = plt.subplots(rows, cols, figsize=(12, 8))
                axes = axes.flatten()
                
                for i, exp in enumerate(explanations):
                    if i >= len(axes): break
                    feats = [e[0] for e in exp]
                    weights = [e[1] for e in exp]
                    
                    # Sort for better viewing
                    y_pos = np.arange(len(feats))
                    axes[i].barh(y_pos, weights)
                    axes[i].set_yticks(y_pos)
                    axes[i].set_yticklabels(feats, fontsize=8)
                    axes[i].set_title(f"Instance {i+1}")
                    axes[i].axvline(0, color='k', linestyle='-', linewidth=0.5)

                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "lime_grid_static.png"))
                plt.close()
            except Exception as e:
                 print(f"Error static LIME: {e}")
                 
        return fig

    def create_counterfactual_plot(self, baseline: pd.DataFrame, test: pd.DataFrame, feature: str, shift: float, output_dir: str = None):
        """
        Visualizes the 'Before vs After' counterfactual shift
        """
        if feature not in baseline.columns or feature not in test.columns:
            return None
            
        base_vals = baseline[feature].dropna()
        test_vals = test[feature].dropna()
        
        # Apply shift to test
        # If shift suggests adding X to match baseline, we apply it
        # Note: shift passed should be (Baseline Mean - Test Mean) usually
        shifted_test = test_vals + shift
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=base_vals, name='Baseline', opacity=0.5))
        fig.add_trace(go.Histogram(x=test_vals, name='Original Test', opacity=0.5))
        fig.add_trace(go.Histogram(x=shifted_test, name='Shifted Test (Counterfactual)', opacity=0.5))
        
        fig.update_layout(barmode='overlay', title=f"Counterfactual Shift Analysis: {feature}")
        
        if output_dir:
            self._save_figure(fig, output_dir, "counterfactual_shift")
            
            # Matplotlib
            try:
                plt.figure(figsize=(10, 6))
                sns.kdeplot(base_vals, label='Baseline', fill=True, alpha=0.3)
                sns.kdeplot(test_vals, label='Original Test', fill=True, alpha=0.3)
                sns.kdeplot(shifted_test, label='Counterfactual Test', fill=True, alpha=0.3, linestyle='--')
                plt.title(f"Counterfactual Shift: {feature}")
                plt.legend()
                plt.savefig(os.path.join(output_dir, "counterfactual_static.png"))
                plt.close()
            except Exception as e:
                 print(f"Error static counterfactual: {e}")
                 
        return fig


class PDFReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.styles.add(ParagraphStyle(name='Justify', alignment=TA_JUSTIFY))
        self.styles.add(ParagraphStyle(name='Center', alignment=TA_CENTER))

    def generate_report(self, drift_report: Dict, output_path: str = None, vis_dir: str = None):
        """
        Generate a comprehensive, research-grade PDF report
        """
        if output_path:
            doc = SimpleDocTemplate(output_path, pagesize=letter)
        else:
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
        
        story = []
        
        # --- Title Page ---
        story.append(Spacer(1, 60))
        story.append(Paragraph("Data Drift Forensics Report", self.styles['Title']))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"Analysis Date: {datetime.now().strftime('%B %d, %Y')}", self.styles['Heading2']))
        story.append(Spacer(1, 50))
        story.append(Paragraph("Executive Compliance & Research Summary", self.styles['Heading2']))
        
        drift_status = "CRITICAL DRIFT DETECTED" if drift_report.get('drift_detected', False) else "No Significant Drift Detected"
        drift_color = "red" if drift_report.get('drift_detected', False) else "green"
        
        story.append(Paragraph(f'<font color="{drift_color}"><b>{drift_status}</b></font>', self.styles['Title']))
        story.append(Spacer(1, 20))
        
        intro_text = """
        This report presents a detailed forensic analysis of data distribution shifts between the baseline
        (reference) dataset and the current test dataset. The purpose of this analysis is to identify statistical
        deviations that may compromise machine learning model integrity, regulatory compliance, or downstream
        business logic. Advanced metrics including Population Stability Index (PSI), Wasserstein Distance,
        and Maximum Mean Discrepancy (MMD) were utilized to provide a robust, multi-faceted validation of data consistency.
        """
        story.append(Paragraph(intro_text, self.styles['Justify']))
        story.append(PageBreak())
        
        # --- Detailed Analysis Section ---
        story.append(Paragraph("1. Comprehensive Drift Analysis", self.styles['Heading1']))
        story.append(Paragraph("1.1 Statistical Metric Overview", self.styles['Heading2']))
        
        stat_text = """
        We employed a battery of statistical tests to detect drift. The Population Stability Index (PSI) measures the 
        magnitude of distributional shift. Jensen-Shannon divergence provides a symmetric score of similarity between 
        probability distributions. Wasserstein Distance (Earth Mover's Distance) quantifies the physical cost of transforming 
        the baseline distribution into the test distribution.
        """
        story.append(Paragraph(stat_text, self.styles['Justify']))
        story.append(Spacer(1, 12))
        
        # Insert Radar Chart if available
        if vis_dir:
            radar_path = os.path.join(vis_dir, "drift_radar_static.png")
            if os.path.exists(radar_path):
                story.append(Image(radar_path, width=400, height=300))
                story.append(Paragraph("<b>Figure 1:</b> Multi-metric drift comparison across top features.", self.styles['Center']))
                story.append(Spacer(1, 20))

        # --- Top Drifted Features ---
        story.append(Paragraph("1.2 Top Drifted Features Analysis", self.styles['Heading2']))
        story.append(Paragraph("""
        The following features exhibited the most significant divergence from the baseline. 
        High drift scores indicate deep structural changes in the data generation process.
        """, self.styles['Justify']))
        story.append(Spacer(1, 12))

        top_features_df = drift_report.get('top_drifted_features', pd.DataFrame())
        if not top_features_df.empty:
            top_features = top_features_df.head(5)
            table_data = [['Feature', 'SHAP Impact', 'Interpretation']]
            for _, row in top_features.iterrows():
                feat_name = str(row['feature'])
                shap_val = f"{row['mean_abs_shap']:.4f}"
                interp = "High Impact" if row['mean_abs_shap'] > 0.05 else "Moderate Impact"
                table_data.append([feat_name, shap_val, interp])
            
            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(t)
        
        story.append(Spacer(1, 20))

        # --- Visual Evidence ---
        story.append(Paragraph("2. Visual Evidence & Latent Space", self.styles['Heading1']))
        story.append(Paragraph("""
        To visualize the global structure of the data shift, we projected the high-dimensional feature space 
        down to 2 dimensions using Principal Component Analysis (PCA). Distinct separation between the 
        'Baseline' and 'Test' clusters indicates a fundamental Covariate Shift.
        """, self.styles['Justify']))
        story.append(Spacer(1, 12))
        
        if vis_dir:
            pca_path = os.path.join(vis_dir, "pca_projection_static.png")
            if os.path.exists(pca_path):
                story.append(Image(pca_path, width=500, height=300))
                story.append(Paragraph("<b>Figure 2:</b> Latent Space Projection (PCA) showing dataset separation.", self.styles['Center']))
                story.append(Spacer(1, 20))
                
        story.append(Paragraph("2.1 Temporal Drift Evolution", self.styles['Heading2']))
        story.append(Paragraph("""
        By simulating time-ordered batches from the test data, we observe the trajectory of drift. 
        A rising trend indicates progressive degradation of data quality, while sharp spikes suggest 
        sudden anomalies or system failures.
        """, self.styles['Justify']))
        story.append(Spacer(1, 12))
        
        if vis_dir:
            temp_path = os.path.join(vis_dir, "temporal_drift_static.png")
            if os.path.exists(temp_path):
                story.append(Image(temp_path, width=500, height=250))
                story.append(Paragraph("<b>Figure 3:</b> Temporal Drift Evolution over simulated batches.", self.styles['Center']))

        story.append(PageBreak())

        # --- Explanations & Recommendations ---
        story.append(Paragraph("3. Detailed Explanations & Action Plan", self.styles['Heading1']))
        
        explanation = drift_report.get('explanation', 'No detailed explanation available.')
        # Clean up explanation newlines for PDF
        explanation = explanation.replace("\n", "<br/>")
        story.append(Paragraph(explanation, self.styles['Normal']))
        story.append(Spacer(1, 20))
        
        story.append(Paragraph("Recommendations", self.styles['Heading2']))
        recommendations = drift_report.get('recommendations', [])
        for rec in recommendations:
            story.append(Paragraph(f"• {rec}", self.styles['Normal']))
            story.append(Spacer(1, 6))

        # Build
        doc.build(story)
        
        if output_path:
            return f"PDF report saved to {output_path}"
        else:
            pdf_value = buffer.getvalue()
            buffer.close()
            return pdf_value