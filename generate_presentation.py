"""
PPT Presentation Generator -- Student Academic Performance Prediction
======================================================================
Generates a professional 15-slide PowerPoint presentation with:
    1. Title Slide
    2. Problem Statement
    3. Objectives
    4. Dataset Description
    5. Methodology
    6. Data Preprocessing
    7. EDA (Exploratory Data Analysis)
    8. Feature Engineering
    9. Models Used
    10. Results
    11. Comparative Analysis
    12. Fairness Audit
    13. Demo Screenshots
    14. Conclusion
    15. Future Scope
"""

import os
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Color Palette ──
DARK_BG = RGBColor(15, 17, 23)        # #0f1117
CARD_BG = RGBColor(26, 29, 46)        # #1a1d2e
ACCENT_BLUE = RGBColor(30, 60, 120)   # #1e3c78
LIGHT_BLUE = RGBColor(96, 165, 250)   # #60a5fa
PURPLE = RGBColor(167, 139, 250)      # #a78bfa
PINK = RGBColor(236, 72, 153)         # #ec4899
GREEN = RGBColor(34, 197, 94)         # #22c55e
YELLOW = RGBColor(234, 179, 8)        # #eab308
ORANGE = RGBColor(249, 115, 22)       # #f97316
RED = RGBColor(239, 68, 68)           # #ef4444
WHITE = RGBColor(255, 255, 255)
LIGHT_GRAY = RGBColor(200, 200, 210)
MID_GRAY = RGBColor(148, 163, 184)    # #94a3b8
DARK_TEXT = RGBColor(30, 30, 40)
TABLE_HEADER_BG = RGBColor(30, 60, 120)
TABLE_ROW_EVEN = RGBColor(230, 238, 250)
TABLE_ROW_ODD = RGBColor(255, 255, 255)


def set_slide_bg(slide, color):
    """Set the background color of a slide."""
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_accent_bar(slide, left=0, top=0, width=None, height=Inches(0.06), color=LIGHT_BLUE):
    """Add a thin accent bar/line to the slide."""
    if width is None:
        width = Inches(10)
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def add_gradient_rect(slide, left, top, width, height, color1, color2=None):
    """Add a colored rectangle (solid fill for simplicity)."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color1
    shape.line.fill.background()
    return shape


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 font_color=WHITE, bold=False, alignment=PP_ALIGN.LEFT,
                 font_name='Calibri'):
    """Add a text box to the slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = font_color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return txBox


def add_bullet_list(slide, left, top, width, height, items, font_size=16,
                    font_color=LIGHT_GRAY, bullet_color=LIGHT_BLUE, font_name='Calibri'):
    """Add a bullet list to the slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        # Use bullet character
        p.text = f"\u2022  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = font_color
        p.font.name = font_name
        p.space_after = Pt(6)

    return txBox


def add_table(slide, left, top, width, rows, cols, headers, data):
    """Add a formatted table to the slide."""
    row_height = Inches(0.38)
    table_height = row_height * (rows)
    table_shape = slide.shapes.add_table(rows, cols, left, top, width, table_height)
    table = table_shape.table

    # Set column widths proportionally
    col_width = int(width / cols)
    for i in range(cols):
        table.columns[i].width = col_width

    # Header row
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = TABLE_HEADER_BG
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.size = Pt(12)
            paragraph.font.color.rgb = WHITE
            paragraph.font.bold = True
            paragraph.font.name = 'Calibri'
            paragraph.alignment = PP_ALIGN.CENTER

    # Data rows
    for i, row_data in enumerate(data):
        for j, cell_text in enumerate(row_data):
            cell = table.cell(i + 1, j)
            cell.text = str(cell_text)
            cell.fill.solid()
            cell.fill.fore_color.rgb = TABLE_ROW_EVEN if i % 2 == 0 else TABLE_ROW_ODD
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(11)
                paragraph.font.color.rgb = DARK_TEXT
                paragraph.font.name = 'Calibri'
                paragraph.alignment = PP_ALIGN.CENTER

    return table_shape


def add_metric_card(slide, left, top, width, height, value, label, value_color=LIGHT_BLUE):
    """Add a styled metric card."""
    # Card background
    card = add_gradient_rect(slide, left, top, width, height, CARD_BG)

    # Value
    add_text_box(slide, left, top + Inches(0.15), width, Inches(0.5),
                 str(value), font_size=28, font_color=value_color, bold=True,
                 alignment=PP_ALIGN.CENTER)

    # Label
    add_text_box(slide, left, top + Inches(0.65), width, Inches(0.3),
                 label, font_size=11, font_color=MID_GRAY, bold=False,
                 alignment=PP_ALIGN.CENTER)


def add_slide_number(slide, number, total=15):
    """Add slide number at bottom right."""
    add_text_box(slide, Inches(8.8), Inches(7.1), Inches(1), Inches(0.3),
                 f'{number}/{total}', font_size=10, font_color=MID_GRAY,
                 alignment=PP_ALIGN.RIGHT)


def generate_presentation():
    """Generate the full PowerPoint presentation."""
    print("=" * 65)
    print("  Generating PowerPoint Presentation...")
    print("=" * 65 + "\n")

    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    total_slides = 15

    # ══════════════════════════════════════════════════════════════
    # SLIDE 1: TITLE SLIDE
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    set_slide_bg(slide, DARK_BG)

    # Top accent bar
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.08), LIGHT_BLUE)

    # Title
    add_text_box(slide, Inches(0.8), Inches(1.5), Inches(8.4), Inches(1),
                 'Student Academic Performance', font_size=36, font_color=WHITE,
                 bold=True, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(0.8), Inches(2.3), Inches(8.4), Inches(0.8),
                 'Prediction System', font_size=36, font_color=LIGHT_BLUE,
                 bold=True, alignment=PP_ALIGN.CENTER)

    # Subtitle
    add_text_box(slide, Inches(1.5), Inches(3.5), Inches(7), Inches(0.5),
                 'Machine Learning Project Presentation', font_size=18,
                 font_color=MID_GRAY, alignment=PP_ALIGN.CENTER)

    # Accent line
    add_accent_bar(slide, Inches(3.5), Inches(4.2), Inches(3), Inches(0.04), PURPLE)

    # Info
    add_text_box(slide, Inches(1.5), Inches(4.8), Inches(7), Inches(0.4),
                 f'Date: {time.strftime("%B %d, %Y")}', font_size=14,
                 font_color=MID_GRAY, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.5), Inches(5.3), Inches(7), Inches(0.4),
                 'Best Model: Ridge Regression | R\u00b2 = 0.9460 | RMSE = 2.33',
                 font_size=14, font_color=LIGHT_BLUE, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.5), Inches(5.8), Inches(7), Inches(0.4),
                 'Dataset: 1000 Students | 13 Features | 6 Models Compared',
                 font_size=13, font_color=MID_GRAY, alignment=PP_ALIGN.CENTER)

    # Bottom bar
    add_accent_bar(slide, Inches(0), Inches(7.42), Inches(10), Inches(0.08), PURPLE)
    add_slide_number(slide, 1, total_slides)
    print("   [OK] Slide 1: Title Slide")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 2: PROBLEM STATEMENT
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Problem Statement', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(2.5), Inches(0.04), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(1.3), Inches(8.5), Inches(1.2),
                 'Educational institutions struggle to identify students at risk of academic '
                 'failure before final examinations. Traditional manual monitoring is subjective, '
                 'inconsistent, and does not scale across large student populations.',
                 font_size=16, font_color=LIGHT_GRAY)

    add_text_box(slide, Inches(0.6), Inches(2.6), Inches(8), Inches(0.5),
                 'Key Challenges:', font_size=18, font_color=LIGHT_BLUE, bold=True)

    challenges = [
        'Single-variable indicators (e.g., attendance alone) are insufficient predictors',
        'Faculty-based monitoring is subjective and does not scale',
        'No data-driven system for early identification of at-risk students',
        'Need for equitable predictions across gender and department groups',
    ]
    add_bullet_list(slide, Inches(0.6), Inches(3.2), Inches(8.5), Inches(3),
                    challenges, font_size=15, font_color=LIGHT_GRAY)

    # Info card
    add_gradient_rect(slide, Inches(0.6), Inches(5.6), Inches(8.5), Inches(1.2), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(5.7), Inches(8.2), Inches(1),
                 'Goal: Build a machine learning system that predicts student final exam scores '
                 '(0-100) from multi-dimensional academic indicators, enabling proactive '
                 'intervention with R\u00b2 \u2265 0.85 and RMSE \u2264 6.0 points.',
                 font_size=14, font_color=YELLOW)

    add_slide_number(slide, 2, total_slides)
    print("   [OK] Slide 2: Problem Statement")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 3: OBJECTIVES
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Objectives', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(2), Inches(0.04), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(1.3), Inches(8), Inches(0.5),
                 'Primary Objective', font_size=20, font_color=LIGHT_BLUE, bold=True)
    add_text_box(slide, Inches(0.6), Inches(1.9), Inches(8.5), Inches(0.8),
                 'Predict a student\'s final exam score (continuous, 0-100) from observable '
                 'academic indicators using supervised regression techniques.',
                 font_size=15, font_color=LIGHT_GRAY)

    add_text_box(slide, Inches(0.6), Inches(2.8), Inches(8), Inches(0.5),
                 'Secondary Objectives', font_size=20, font_color=LIGHT_BLUE, bold=True)

    objectives = [
        'Identify the most important predictors of academic performance',
        'Compare 6 regression algorithms with GridSearchCV hyperparameter tuning',
        'Segment students into performance bands (Fail / Poor / Average / Good / Excellent)',
        'Conduct fairness audit across gender and department subgroups',
        'Build a reusable, serialized ML pipeline for deployment',
        'Create an interactive Streamlit web app for real-time predictions',
    ]
    add_bullet_list(slide, Inches(0.6), Inches(3.4), Inches(8.5), Inches(3.5),
                    objectives, font_size=14, font_color=LIGHT_GRAY)

    add_slide_number(slide, 3, total_slides)
    print("   [OK] Slide 3: Objectives")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 4: DATASET DESCRIPTION
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Dataset Description', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(3), Inches(0.04), LIGHT_BLUE)

    # Metric cards row
    card_w = Inches(2)
    card_h = Inches(1)
    card_y = Inches(1.3)
    cards = [
        ('1,000', 'Students', LIGHT_BLUE),
        ('13', 'Raw Features', PURPLE),
        ('11', 'Engineered Features', GREEN),
        ('~5%', 'Missing Values', YELLOW),
    ]
    for i, (val, label, color) in enumerate(cards):
        add_metric_card(slide, Inches(0.6 + i * 2.3), card_y, card_w, card_h, val, label, color)

    # Feature table
    add_text_box(slide, Inches(0.6), Inches(2.7), Inches(8), Inches(0.4),
                 'Key Features:', font_size=16, font_color=LIGHT_BLUE, bold=True)

    features_data = [
        ['attendance_pct', 'Float', '% classes attended'],
        ['assignment_avg', 'Float', 'Avg assignment score'],
        ['internal_exam1', 'Float', '1st internal assessment'],
        ['internal_exam2', 'Float', '2nd internal assessment'],
        ['study_hours_day', 'Float', 'Daily study hours'],
        ['previous_gpa', 'Float', 'Prior semester GPA (0-10)'],
        ['class_participation', 'Float', 'Participation rating (1-10)'],
        ['library_visits', 'Integer', 'Library visits/month'],
        ['num_backlogs', 'Integer', 'Failed/backlog subjects'],
    ]
    add_table(slide, Inches(0.6), Inches(3.2), Inches(8.5),
              len(features_data) + 1, 3,
              ['Feature', 'Type', 'Description'],
              features_data)

    add_slide_number(slide, 4, total_slides)
    print("   [OK] Slide 4: Dataset Description")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 5: METHODOLOGY
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Methodology', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(2.2), Inches(0.04), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(8.5), Inches(0.6),
                 '7-Stage End-to-End Machine Learning Pipeline',
                 font_size=18, font_color=LIGHT_GRAY)

    # Pipeline stages as cards
    stages = [
        ('1', 'Data\nGeneration', LIGHT_BLUE),
        ('2', 'Data\nCleaning', PURPLE),
        ('3', 'Feature\nEngineering', GREEN),
        ('4', 'Model\nTraining', YELLOW),
        ('5', 'Model\nEvaluation', ORANGE),
        ('6', 'Visualization', PINK),
        ('7', 'Serialization', LIGHT_BLUE),
    ]

    card_w = Inches(1.15)
    card_h = Inches(1.1)
    start_x = Inches(0.4)
    card_y = Inches(2.0)

    for i, (num, label, color) in enumerate(stages):
        x = start_x + Inches(i * 1.35)
        card = add_gradient_rect(slide, x, card_y, card_w, card_h, CARD_BG)

        add_text_box(slide, x, card_y + Inches(0.08), card_w, Inches(0.35),
                     num, font_size=22, font_color=color, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x, card_y + Inches(0.45), card_w, Inches(0.6),
                     label, font_size=11, font_color=LIGHT_GRAY,
                     alignment=PP_ALIGN.CENTER)

        # Arrow between cards
        if i < len(stages) - 1:
            add_text_box(slide, x + card_w - Inches(0.05), card_y + Inches(0.35),
                         Inches(0.3), Inches(0.3),
                         '\u2192', font_size=18, font_color=MID_GRAY,
                         alignment=PP_ALIGN.CENTER)

    # Key details
    add_text_box(slide, Inches(0.6), Inches(3.6), Inches(8), Inches(0.4),
                 'Key Decisions:', font_size=16, font_color=LIGHT_BLUE, bold=True)

    decisions = [
        'Problem Framing: Regression (predict exact score) over Classification',
        'Train/Test Split: 80/20 with random_state=42 for reproducibility',
        'Validation: 5-Fold Cross-Validation (KFold, shuffle=True)',
        'Scaling: StandardScaler (zero mean, unit variance) -- fit on train only',
        'Tuning: Exhaustive GridSearchCV across all hyperparameter grids',
        'Metric: R\u00b2 as primary, RMSE as tiebreaker, MAE and MAPE supplementary',
    ]
    add_bullet_list(slide, Inches(0.6), Inches(4.1), Inches(8.5), Inches(3),
                    decisions, font_size=13, font_color=LIGHT_GRAY)

    add_slide_number(slide, 5, total_slides)
    print("   [OK] Slide 5: Methodology")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 6: DATA PREPROCESSING
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Data Preprocessing', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(3), Inches(0.04), LIGHT_BLUE)

    # Preprocessing steps
    steps = [
        ('Step 1: Column Removal', 'Dropped student_id (non-predictive unique identifier)', LIGHT_BLUE),
        ('Step 2: Duplicate Removal', 'Identified and removed exact duplicate records', PURPLE),
        ('Step 3: Outlier Handling (IQR)', 'Winsorized outliers at Q1-1.5*IQR and Q3+1.5*IQR bounds\n'
         '67 total outliers capped across 8 numeric features', GREEN),
        ('Step 4: Missingness Flags', 'Created binary indicators before imputation to capture MNAR patterns\n'
         'Flags: assignment_avg_missing, class_participation_missing, library_visits_missing', YELLOW),
        ('Step 5: Median Imputation', 'Imputed missing values using median (robust to outlier skew)\n'
         'Applied via sklearn SimpleImputer for reproducibility', ORANGE),
        ('Step 6: Feature Scaling', 'StandardScaler (zero mean, unit variance)\n'
         'Fit on training set only, applied to both train and test', PINK),
    ]

    y_pos = Inches(1.3)
    for i, (title, desc, color) in enumerate(steps):
        # Step number circle
        add_gradient_rect(slide, Inches(0.6), y_pos, Inches(0.08), Inches(0.7), color)

        add_text_box(slide, Inches(0.85), y_pos, Inches(3), Inches(0.3),
                     title, font_size=14, font_color=color, bold=True)
        add_text_box(slide, Inches(0.85), y_pos + Inches(0.3), Inches(8.5), Inches(0.5),
                     desc, font_size=12, font_color=MID_GRAY)
        y_pos += Inches(0.95)

    add_slide_number(slide, 6, total_slides)
    print("   [OK] Slide 6: Data Preprocessing")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 7: EDA
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Exploratory Data Analysis (EDA)', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(5), Inches(0.04), LIGHT_BLUE)

    # Key EDA findings
    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(4), Inches(0.4),
                 'Top Features by Correlation', font_size=16, font_color=LIGHT_BLUE, bold=True)

    corr_data = [
        ['academic_index', '0.948'],
        ['gpa_attendance_intxn', '0.895'],
        ['internal_exam1', '0.893'],
        ['internal_avg', '0.893'],
        ['internal_exam2', '0.863'],
        ['previous_gpa', '0.855'],
        ['assignment_avg', '0.840'],
        ['attendance_pct', '0.818'],
    ]
    add_table(slide, Inches(0.6), Inches(1.7), Inches(4.2),
              len(corr_data) + 1, 2,
              ['Feature', '|Correlation|'],
              corr_data)

    # Right side: Key insights
    add_text_box(slide, Inches(5.2), Inches(1.2), Inches(4.5), Inches(0.4),
                 'Key EDA Insights', font_size=16, font_color=LIGHT_BLUE, bold=True)

    eda_insights = [
        'Target (final_score) is normally distributed (mean=50.65, std=10.95)',
        'academic_index is the strongest single predictor (r=0.948)',
        'Attendance has strong linear relationship with score (r=0.818)',
        'Missing values in 3 columns (~5% each): assignment, participation, library',
        'No severe multicollinearity issues after feature engineering',
        'Performance bands: majority Average/Good, few Fail/Excellent',
    ]
    add_bullet_list(slide, Inches(5.2), Inches(1.7), Inches(4.5), Inches(4),
                    eda_insights, font_size=12, font_color=LIGHT_GRAY)

    # Dashboard image if available
    dashboard_path = os.path.join(PROJECT_ROOT, 'student_performance_dashboard.png')
    if os.path.exists(dashboard_path):
        add_text_box(slide, Inches(5.2), Inches(5.2), Inches(4.5), Inches(0.3),
                     '12-Panel Dashboard \u2192 See Appendix', font_size=11,
                     font_color=MID_GRAY, bold=True)

    add_slide_number(slide, 7, total_slides)
    print("   [OK] Slide 7: EDA")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 8: FEATURE ENGINEERING
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Feature Engineering', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(3), Inches(0.04), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(8.5), Inches(0.6),
                 '11 engineered features created from domain knowledge:',
                 font_size=15, font_color=LIGHT_GRAY)

    feat_data = [
        ['internal_avg', '(exam1 + exam2) / 2'],
        ['internal_consistency', 'std(exam1, exam2)'],
        ['academic_index', '0.4*internal + 0.3*assign + 0.3*gpa*10'],
        ['attendance_bin', 'Binned into 5 ordinal bands'],
        ['study_efficiency', 'study_hours * attendance / 100'],
        ['engagement_score', 'participation + library_visits'],
        ['backlog_penalty', '1 if num_backlogs > 0, else 0'],
        ['high_performer_flag', '1 if previous_gpa >= 8'],
        ['gpa_attendance_intxn', 'previous_gpa * attendance_pct'],
        ['exam_trend', 'internal_exam2 - internal_exam1'],
        ['total_academic_load', 'semester * num_backlogs'],
    ]
    add_table(slide, Inches(0.6), Inches(1.8), Inches(8.5),
              len(feat_data) + 1, 2,
              ['Engineered Feature', 'Formula / Logic'],
              feat_data)

    add_gradient_rect(slide, Inches(0.6), Inches(6.3), Inches(8.5), Inches(0.7), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(6.35), Inches(8.2), Inches(0.6),
                 'Categorical Encoding: One-Hot Encoding (drop_first=True) for gender and department. '
                 'Total features after engineering: 29',
                 font_size=12, font_color=YELLOW)

    add_slide_number(slide, 8, total_slides)
    print("   [OK] Slide 8: Feature Engineering")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 9: MODELS USED
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Models Used', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(2), Inches(0.04), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(8.5), Inches(0.5),
                 '6 regression models trained with GridSearchCV hyperparameter tuning:',
                 font_size=15, font_color=LIGHT_GRAY)

    model_data = [
        ['Linear Regression', 'Linear', 'None', 'OLS baseline'],
        ['Ridge Regression', 'Linear', 'L2 (alpha)', 'Best Model'],
        ['Lasso Regression', 'Linear', 'L1 (alpha)', 'Feature selection'],
        ['Decision Tree', 'Non-linear', 'Depth + Pruning', 'Interpretable splits'],
        ['Random Forest', 'Ensemble', 'Bagging', 'Variance reduction'],
        ['Gradient Boosting', 'Ensemble', 'Boosting', 'Sequential correction'],
    ]
    add_table(slide, Inches(0.6), Inches(1.8), Inches(8.5),
              len(model_data) + 1, 4,
              ['Model', 'Type', 'Regularization', 'Key Idea'],
              model_data)

    # Hyperparameter grids
    add_text_box(slide, Inches(0.6), Inches(4.5), Inches(8), Inches(0.4),
                 'Tuned Hyperparameters (Best Found):', font_size=14, font_color=LIGHT_BLUE, bold=True)

    hp_data = [
        ['Ridge', 'alpha = 5.0'],
        ['Lasso', 'alpha = 0.05'],
        ['Decision Tree', 'max_depth=5, min_samples_split=10, ccp_alpha=0.0'],
        ['Random Forest', 'n_estimators=150, max_depth=12, min_samples_split=5'],
        ['Gradient Boosting', 'n_estimators=150, lr=0.05, max_depth=3'],
    ]
    add_table(slide, Inches(0.6), Inches(5.0), Inches(8.5),
              len(hp_data) + 1, 2,
              ['Model', 'Best Parameters'],
              hp_data)

    add_slide_number(slide, 9, total_slides)
    print("   [OK] Slide 9: Models Used")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 10: RESULTS
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), GREEN)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Results', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(1.5), Inches(0.04), GREEN)

    # Best model metrics cards
    metrics_cards = [
        ('0.9460', 'Test R\u00b2', GREEN),
        ('2.33', 'RMSE', LIGHT_BLUE),
        ('1.85', 'MAE', PURPLE),
        ('3.79%', 'MAPE', YELLOW),
        ('0.9425', 'CV R\u00b2', ORANGE),
    ]
    for i, (val, label, color) in enumerate(metrics_cards):
        add_metric_card(slide, Inches(0.4 + i * 1.9), Inches(1.2),
                        Inches(1.7), Inches(1.0), val, label, color)

    add_text_box(slide, Inches(0.6), Inches(2.5), Inches(8), Inches(0.4),
                 'Best Model: Ridge Regression', font_size=16, font_color=GREEN, bold=True)

    # Full comparison table
    results_data = [
        ['Linear Regression', '2.35', '1.88', '0.9450', '0.9424'],
        ['Ridge Regression *', '2.33', '1.85', '0.9460', '0.9425'],
        ['Lasso Regression', '2.33', '1.86', '0.9457', '0.9431'],
        ['Decision Tree', '3.36', '2.64', '0.8873', '0.8956'],
        ['Random Forest', '2.81', '2.24', '0.9214', '0.9235'],
        ['Gradient Boosting', '2.68', '2.15', '0.9284', '0.9306'],
    ]
    add_table(slide, Inches(0.6), Inches(3.1), Inches(8.5),
              len(results_data) + 1, 5,
              ['Model', 'RMSE', 'MAE', 'R\u00b2', 'CV R\u00b2'],
              results_data)

    add_gradient_rect(slide, Inches(0.6), Inches(6.2), Inches(8.5), Inches(0.7), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(6.25), Inches(8.2), Inches(0.6),
                 'Ridge Regression explains 94.6% of variance in student performance '
                 'with a prediction error of only \u00b12.33 score points.',
                 font_size=13, font_color=GREEN)

    add_slide_number(slide, 10, total_slides)
    print("   [OK] Slide 10: Results")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 11: COMPARATIVE ANALYSIS
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Comparative Analysis', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(3.5), Inches(0.04), LIGHT_BLUE)

    # Key findings
    findings = [
        ('Linear > Non-linear', 'Linear models (Ridge, Linear, Lasso) outperform tree-based models, '
         'indicating predominantly linear relationships in academic data.', LIGHT_BLUE),
        ('Regularization Helps', 'Ridge (L2) marginally outperforms Linear Regression by preventing '
         'coefficient explosion on correlated features like internal_avg and academic_index.', PURPLE),
        ('Ensemble Trade-off', 'Random Forest and Gradient Boosting show competitive but slightly lower '
         'R\u00b2 -- the gain from non-linear capture is offset by added complexity.', GREEN),
        ('Top Predictor: Attendance', 'attendance_pct has the highest permutation importance (0.1408), '
         'confirming its critical role in student success prediction.', YELLOW),
        ('Feature Engineering Impact', 'Engineered features (academic_index, study_efficiency) successfully '
         'encode non-linear patterns into linear-model-friendly representations.', ORANGE),
    ]

    y_pos = Inches(1.3)
    for title, desc, color in findings:
        add_gradient_rect(slide, Inches(0.6), y_pos, Inches(0.08), Inches(0.9), color)

        add_text_box(slide, Inches(0.85), y_pos, Inches(8.5), Inches(0.3),
                     title, font_size=15, font_color=color, bold=True)
        add_text_box(slide, Inches(0.85), y_pos + Inches(0.35), Inches(8.5), Inches(0.6),
                     desc, font_size=12, font_color=MID_GRAY)
        y_pos += Inches(1.1)

    add_slide_number(slide, 11, total_slides)
    print("   [OK] Slide 11: Comparative Analysis")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 12: FAIRNESS AUDIT
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Fairness & Bias Audit', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(3.5), Inches(0.04), LIGHT_BLUE)

    # Gender audit
    add_text_box(slide, Inches(0.6), Inches(1.3), Inches(4), Inches(0.4),
                 'Gender Subgroup Performance', font_size=16, font_color=LIGHT_BLUE, bold=True)

    gender_data = [
        ['Male', 'n=95', '0.9474'],
        ['Female', 'n=105', '0.9441'],
    ]
    add_table(slide, Inches(0.6), Inches(1.8), Inches(4),
              3, 3, ['Gender', 'Sample', 'R\u00b2'], gender_data)

    # Department audit
    add_text_box(slide, Inches(5.2), Inches(1.3), Inches(4.5), Inches(0.4),
                 'Department Subgroup Performance', font_size=16, font_color=LIGHT_BLUE, bold=True)

    dept_data = [
        ['CS', 'n=37', '0.9229'],
        ['IT', 'n=43', '0.9307'],
        ['ECE', 'n=44', '0.9384'],
        ['ME', 'n=30', '0.9744'],
        ['CE', 'n=46', '0.9354'],
    ]
    add_table(slide, Inches(5.2), Inches(1.8), Inches(4.3),
              6, 3, ['Dept', 'Sample', 'R\u00b2'], dept_data)

    # Verdict
    add_gradient_rect(slide, Inches(0.6), Inches(5.0), Inches(8.5), Inches(1.5), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(5.1), Inches(1), Inches(0.5),
                 '\u2705', font_size=30, font_color=GREEN, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.8), Inches(5.1), Inches(7.2), Inches(0.4),
                 'Fairness Audit: PASSED', font_size=18, font_color=GREEN, bold=True)
    add_text_box(slide, Inches(1.8), Inches(5.6), Inches(7.2), Inches(0.8),
                 'Gender parity within 0.004 R\u00b2 points (threshold: 0.05). '
                 'All departments achieve R\u00b2 > 0.92. No systematic bias detected. '
                 'The model performs equitably across all demographic subgroups.',
                 font_size=13, font_color=LIGHT_GRAY)

    add_slide_number(slide, 12, total_slides)
    print("   [OK] Slide 12: Fairness Audit")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 13: DEMO / SCREENSHOTS
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), LIGHT_BLUE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Demo: Dashboard & Web App', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(4.5), Inches(0.04), LIGHT_BLUE)

    # Try to embed the dashboard image
    dashboard_path = os.path.join(PROJECT_ROOT, 'student_performance_dashboard.png')
    if os.path.exists(dashboard_path):
        slide.shapes.add_picture(dashboard_path, Inches(0.3), Inches(1.3),
                                 width=Inches(9.4))
        add_text_box(slide, Inches(0.6), Inches(6.8), Inches(8.5), Inches(0.4),
                     '12-Panel Dark-Themed Evaluation Dashboard (generated by visualizer.py)',
                     font_size=11, font_color=MID_GRAY, alignment=PP_ALIGN.CENTER)
    else:
        add_text_box(slide, Inches(1), Inches(3), Inches(8), Inches(1),
                     '[Dashboard image not found -- run the pipeline first to generate it]',
                     font_size=16, font_color=MID_GRAY, alignment=PP_ALIGN.CENTER)

    add_slide_number(slide, 13, total_slides)
    print("   [OK] Slide 13: Demo Screenshots")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 14: CONCLUSION
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), GREEN)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Conclusion', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(2), Inches(0.04), GREEN)

    conclusions = [
        'Successfully built an end-to-end ML pipeline predicting student final exam scores '
        'with 94.6% variance explained (R\u00b2 = 0.9460)',
        'Ridge Regression selected as best model -- outperforms 5 other algorithms with '
        'RMSE of only 2.33 score points',
        'Attendance, assignment performance, and the engineered academic_index are the '
        'strongest predictors of academic success',
        'Fairness audit confirms equitable predictions across gender (parity: 0.004 R\u00b2) '
        'and all 5 departments (R\u00b2 > 0.92)',
        'All 6 success criteria PASSED: R\u00b2 \u2265 0.85, RMSE \u2264 6.0, CV R\u00b2 \u2265 0.55, '
        'MAPE \u2264 10%, 6 models trained, fairness parity achieved',
        'Deployed as an interactive Streamlit web app with real-time prediction, '
        'student profiling, and personalized recommendations',
    ]
    add_bullet_list(slide, Inches(0.6), Inches(1.3), Inches(8.5), Inches(4.5),
                    conclusions, font_size=14, font_color=LIGHT_GRAY)

    # Success criteria table
    add_text_box(slide, Inches(0.6), Inches(5.0), Inches(8), Inches(0.4),
                 'Success Criteria:', font_size=14, font_color=GREEN, bold=True)

    criteria_data = [
        ['Test R\u00b2 \u2265 0.85', '0.9460', 'PASSED'],
        ['RMSE \u2264 6.0', '2.33', 'PASSED'],
        ['CV R\u00b2 \u2265 0.55', '0.9425', 'PASSED'],
        ['MAPE \u2264 10%', '3.79%', 'PASSED'],
        ['Models \u2265 4', '6', 'PASSED'],
        ['Fairness \u2264 0.05', '0.004', 'PASSED'],
    ]
    add_table(slide, Inches(0.6), Inches(5.4), Inches(8.5),
              len(criteria_data) + 1, 3,
              ['Criteria', 'Achieved', 'Status'],
              criteria_data)

    add_slide_number(slide, 14, total_slides)
    print("   [OK] Slide 14: Conclusion")

    # ══════════════════════════════════════════════════════════════
    # SLIDE 15: FUTURE SCOPE
    # ══════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)
    add_accent_bar(slide, Inches(0), Inches(0), Inches(10), Inches(0.06), PURPLE)

    add_text_box(slide, Inches(0.6), Inches(0.3), Inches(8), Inches(0.6),
                 'Future Scope', font_size=30, font_color=WHITE, bold=True)
    add_accent_bar(slide, Inches(0.6), Inches(0.95), Inches(2.2), Inches(0.04), PURPLE)

    future_items = [
        ('Real-World Data Integration', 'Integrate actual student records from LMS platforms '
         '(Moodle, Blackboard, Canvas) for validation on real-world distributions.', LIGHT_BLUE),
        ('Advanced Models', 'Explore XGBoost, LightGBM, and neural network architectures '
         '(LSTM for temporal patterns in weekly scores).', PURPLE),
        ('Explainability (SHAP)', 'Add SHapley Additive exPlanations for per-student '
         'feature contribution analysis, enabling transparent educator reports.', GREEN),
        ('API Deployment', 'Build a FastAPI REST endpoint for programmatic real-time '
         'predictions, enabling LMS and SIS integration.', YELLOW),
        ('Temporal Features', 'Capture score trends across weeks and semesters using '
         'time-series features for dynamic risk assessment.', ORANGE),
        ('Student Dashboard', 'Create a student-facing self-monitoring interface showing '
         'predicted trajectory and personalized improvement suggestions.', PINK),
    ]

    y_pos = Inches(1.3)
    for title, desc, color in future_items:
        add_gradient_rect(slide, Inches(0.6), y_pos, Inches(0.08), Inches(0.85), color)
        add_text_box(slide, Inches(0.85), y_pos, Inches(8.5), Inches(0.3),
                     title, font_size=15, font_color=color, bold=True)
        add_text_box(slide, Inches(0.85), y_pos + Inches(0.3), Inches(8.5), Inches(0.55),
                     desc, font_size=12, font_color=MID_GRAY)
        y_pos += Inches(0.95)

    # Thank you
    add_gradient_rect(slide, Inches(2.5), Inches(6.5), Inches(5), Inches(0.7), CARD_BG)
    add_text_box(slide, Inches(2.5), Inches(6.55), Inches(5), Inches(0.6),
                 'Thank You!', font_size=24, font_color=LIGHT_BLUE, bold=True,
                 alignment=PP_ALIGN.CENTER)

    add_slide_number(slide, 15, total_slides)
    print("   [OK] Slide 15: Future Scope")

    # ── SAVE ──
    output_path = os.path.join(PROJECT_ROOT, 'Student_Performance_Presentation.pptx')
    prs.save(output_path)
    print(f"\n   [OK] Presentation saved to: {output_path}")
    print(f"   Total slides: {total_slides}")
    print("=" * 65)

    return output_path


if __name__ == '__main__':
    generate_presentation()
