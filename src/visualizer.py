"""
Visualizer — Student Academic Performance Prediction
=====================================================
Generates a premium, 12-panel dark-themed dashboard summarizing
model performance, data distributions, and feature relationships.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def generate_dashboard(results, X_test, y_test, X, df, best_name, output_dir="."):
    """
    Generate and save a premium, 12-panel dark-themed visualization dashboard.

    Parameters
    ----------
    results : dict
        Metrics and predictions from all models.
    X_test : pd.DataFrame
        Engineered test features.
    y_test : pd.Series
        Test target labels.
    X : pd.DataFrame
        Entire engineered feature matrix (without target).
    df : pd.DataFrame
        Engineered dataset with 'final_score' included.
    best_name : str
        Name of the best-performing model.
    output_dir : str
        Directory to save the dashboard image.
    """
    print("[6/7] Generating Premium Evaluation Dashboard...\n")

    best_result = results[best_name]
    
    # Initialize figure
    fig = plt.figure(figsize=(20, 24))
    fig.patch.set_facecolor('#0f1117')

    # Styling helper for dark mode theme
    def style_ax(ax, title):
        ax.set_facecolor('#1a1d2e')
        ax.set_title(title, color='white', fontsize=13, fontweight='bold', pad=12)
        ax.tick_params(colors='#aaaaaa', labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor('#333344')
        ax.xaxis.label.set_color('#aaaaaa')
        ax.yaxis.label.set_color('#aaaaaa')
        ax.grid(True, color='#2a2d3d', linestyle='--', alpha=0.5)

    names = list(results.keys())

    # ── 1. Score Distribution (Histogram) ──
    ax1 = fig.add_subplot(4, 3, 1)
    ax1.hist(df['final_score'], bins=30, color='#6c63ff', edgecolor='#0f1117', alpha=0.85)
    style_ax(ax1, 'Final Score Distribution')
    ax1.set_xlabel('Final Score')
    ax1.set_ylabel('Count')

    # ── 2. Correlation Heatmap ──
    ax2 = fig.add_subplot(4, 3, 2)
    # Filter numeric features to make heatmap cleaner
    corr_cols = [
        'attendance_pct', 'assignment_avg', 'internal_exam1', 'internal_exam2',
        'study_hours_day', 'class_participation', 'previous_gpa', 'library_visits',
        'num_backlogs', 'academic_index', 'study_efficiency', 'engagement_score',
        'exam_trend', 'final_score'
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr_mat = df[corr_cols].corr()
    
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(
        corr_mat, mask=mask, cmap=cmap, center=0, ax=ax2,
        linewidths=0.3, cbar_kws={'shrink': 0.7},
        annot=False, square=True
    )
    style_ax(ax2, 'Feature Correlation Heatmap')

    # ── 3. Model Comparison (R² Score) ──
    ax3 = fig.add_subplot(4, 3, 3)
    r2s = [results[n]['R2'] for n in names]
    colors = ['#ff6b6b' if n == best_name else '#6c63ff' for n in names]
    bars = ax3.barh(names, r2s, color=colors, edgecolor='#333344')
    ax3.set_xlim(0, 1.05)
    for bar, val in zip(bars, r2s):
        ax3.text(
            val + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', color='white', fontsize=9, fontweight='bold'
        )
    style_ax(ax3, 'Model Comparison — Test R2 Score')
    ax3.set_xlabel('R2 Score (higher = better)')

    # ── 4. Actual vs Predicted ──
    ax4 = fig.add_subplot(4, 3, 4)
    ax4.scatter(y_test, best_result['y_pred'], alpha=0.6, color='#00d4ff', s=20, edgecolors='none')
    mn, mx = y_test.min(), y_test.max()
    ax4.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Fit')
    style_ax(ax4, f'{best_name} — Actual vs Predicted')
    ax4.set_xlabel('Actual Score')
    ax4.set_ylabel('Predicted Score')
    ax4.legend(facecolor='#1a1d2e', labelcolor='white', fontsize=9, loc='upper left')

    # ── 5. Residuals Plot ──
    ax5 = fig.add_subplot(4, 3, 5)
    residuals = y_test - best_result['y_pred']
    ax5.scatter(best_result['y_pred'], residuals, alpha=0.6, color='#ffd93d', s=20, edgecolors='none')
    ax5.axhline(0, color='red', linestyle='--', lw=2)
    style_ax(ax5, 'Residual Plot (Homoscedasticity)')
    ax5.set_xlabel('Predicted Score')
    ax5.set_ylabel('Residual')

    # ── 6. Model Comparison (RMSE) ──
    ax6 = fig.add_subplot(4, 3, 6)
    rmses = [results[n]['RMSE'] for n in names]
    colors6 = ['#ff6b6b' if n == best_name else '#a29bfe' for n in names]
    bars6 = ax6.barh(names, rmses, color=colors6, edgecolor='#333344')
    ax6.set_xlim(0, max(rmses) * 1.15)
    for bar, val in zip(bars6, rmses):
        ax6.text(
            val + 0.1, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}', va='center', color='white', fontsize=9, fontweight='bold'
        )
    style_ax(ax6, 'Model Comparison — Test RMSE')
    ax6.set_xlabel('RMSE (lower = better)')

    # ── 7. Feature Importances (Random Forest or Gradient Boosting) ──
    ax7 = fig.add_subplot(4, 3, 7)
    # Use Gradient Boosting or Random Forest feature importances
    model_key = 'Gradient Boosting' if 'Gradient Boosting' in results else 'Random Forest'
    rf_model = results[model_key]['model']
    
    if hasattr(rf_model, 'feature_importances_'):
        importances = rf_model.feature_importances_
        feat_names = X.columns.tolist()
        feat_df = pd.DataFrame({'feature': feat_names, 'importance': importances})
        feat_df = feat_df.sort_values('importance', ascending=True).tail(10)
        ax7.barh(feat_df['feature'], feat_df['importance'], color='#55efc4', edgecolor='#333344')
        style_ax(ax7, f'Feature Importance ({model_key})')
        ax7.set_xlabel('Relative Importance')
    else:
        style_ax(ax7, 'Feature Importance')
        ax7.text(0.5, 0.5, 'No Feature Importance available', ha='center', va='center', color='white')

    # ── 8. Attendance vs Score ──
    ax8 = fig.add_subplot(4, 3, 8)
    ax8.scatter(df['attendance_pct'], df['final_score'], alpha=0.4, color='#fd79a8', s=15, edgecolors='none')
    # Trend line
    m, b = np.polyfit(df['attendance_pct'], df['final_score'], 1)
    x_line = np.linspace(df['attendance_pct'].min(), df['attendance_pct'].max(), 100)
    ax8.plot(x_line, m*x_line + b, color='white', lw=2, linestyle='-')
    style_ax(ax8, 'Attendance % vs Final Score')
    ax8.set_xlabel('Attendance %')
    ax8.set_ylabel('Final Score')

    # ── 9. Cross-Validation R2 Scores ──
    ax9 = fig.add_subplot(4, 3, 9)
    cv_r2s = [results[n]['CV_R2'] for n in names]
    bars9 = ax9.bar(range(len(names)), cv_r2s, color='#74b9ff', edgecolor='#333344', width=0.6)
    ax9.set_xticks(range(len(names)))
    ax9.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
    ax9.set_ylim(0, 1.05)
    for bar, val in zip(bars9, cv_r2s):
        ax9.text(
            bar.get_x() + bar.get_width()/2, val + 0.01,
            f'{val:.3f}', ha='center', va='bottom', color='white', fontsize=8, fontweight='bold'
        )
    style_ax(ax9, '5-Fold CV R2 Comparison')
    ax9.set_ylabel('Mean CV R2 Score')

    # ── 10. Study Hours vs Score ──
    ax10 = fig.add_subplot(4, 3, 10)
    ax10.scatter(df['study_hours_day'], df['final_score'], alpha=0.4, color='#a29bfe', s=15, edgecolors='none')
    m10, b10 = np.polyfit(df['study_hours_day'], df['final_score'], 1)
    x_line10 = np.linspace(df['study_hours_day'].min(), df['study_hours_day'].max(), 100)
    ax10.plot(x_line10, m10*x_line10 + b10, color='white', lw=2)
    style_ax(ax10, 'Study Hours/Day vs Final Score')
    ax10.set_xlabel('Study Hours per Day')
    ax10.set_ylabel('Final Score')

    # ── 11. Previous GPA vs Score ──
    ax11 = fig.add_subplot(4, 3, 11)
    ax11.scatter(df['previous_gpa'], df['final_score'], alpha=0.4, color='#fdcb6e', s=15, edgecolors='none')
    m11, b11 = np.polyfit(df['previous_gpa'], df['final_score'], 1)
    x_line11 = np.linspace(df['previous_gpa'].min(), df['previous_gpa'].max(), 100)
    ax11.plot(x_line11, m11*x_line11 + b11, color='white', lw=2)
    style_ax(ax11, 'Previous GPA vs Final Score')
    ax11.set_xlabel('Previous GPA')
    ax11.set_ylabel('Final Score')

    # ── 12. Performance Band Distribution ──
    ax12 = fig.add_subplot(4, 3, 12)
    bins = [0, 40, 55, 70, 85, 100]
    labels = ['Fail', 'Poor', 'Average', 'Good', 'Excellent']
    df_copy = df.copy()
    df_copy['perf_band'] = pd.cut(df_copy['final_score'], bins=bins, labels=labels, include_lowest=True)
    counts = df_copy['perf_band'].value_counts().reindex(labels)
    band_colors = ['#ff7675', '#fdcb6e', '#74b9ff', '#55efc4', '#6c63ff']
    
    ax12.bar(labels, counts.values, color=band_colors, edgecolor='#333344', width=0.6)
    for i, v in enumerate(counts.values):
        ax12.text(i, v + 2, str(v), ha='center', color='white', fontsize=9, fontweight='bold')
    style_ax(ax12, 'Student Performance Bands')
    ax12.set_xlabel('Performance Band')
    ax12.set_ylabel('Count')

    plt.suptitle('Student Academic Performance — ML Prediction Dashboard (v2.0)',
                 color='white', fontsize=18, fontweight='bold', y=0.99)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'student_performance_dashboard.png')
    plt.savefig(
        out_path, dpi=150, bbox_inches='tight',
        facecolor='#0f1117', edgecolor='none'
    )
    plt.close()
    print(f"   [OK] Premium dashboard generated and saved to: {out_path}\n")
