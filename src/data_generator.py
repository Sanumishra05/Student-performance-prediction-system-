"""
Data Generator — Student Academic Performance Prediction
=========================================================
Generates realistic synthetic student data with correlated features,
department-specific effects, and controlled noise.
"""

import numpy as np
import pandas as pd


def generate_student_data(n=1000, random_state=42):
    """
    Generate a realistic student academic dataset.

    Improvements over v1:
    - 1000 students (up from 500) for better generalization
    - Inter-feature correlations (high GPA → more study hours, better attendance)
    - Department-specific performance modifiers
    - Reduced noise (σ=2.5 → doubles signal-to-noise ratio)
    - ~5% missing values (more realistic)

    Parameters
    ----------
    n : int
        Number of student records to generate.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated student dataset with 13 features + target.
    """
    rng = np.random.RandomState(random_state)

    print("=" * 65)
    print("  STUDENT ACADEMIC PERFORMANCE PREDICTION SYSTEM  (v2.0)")
    print("=" * 65)
    print(f"\n[1/7] Generating dataset with {n} students...\n")

    # ── Demographics ──
    gender = rng.choice(['Male', 'Female'], n)
    departments = ['CS', 'IT', 'ECE', 'ME', 'CE']
    department = rng.choice(departments, n)
    semester = rng.randint(1, 9, n)

    # ── Base academic ability (latent factor driving correlations) ──
    # This latent "ability" factor creates realistic correlations between features
    base_ability = rng.normal(0, 1, n)

    # ── Features correlated with base ability ──
    previous_gpa = np.clip(
        5.5 + 1.5 * base_ability + rng.normal(0, 0.6, n), 2.0, 10.0
    )
    attendance_pct = np.clip(
        70 + 10 * base_ability + rng.normal(0, 8, n), 20, 100
    )
    study_hours = np.clip(
        3.5 + 1.2 * base_ability + rng.normal(0, 1.0, n), 0.5, 12
    )
    assignment_avg = np.clip(
        65 + 12 * base_ability + rng.normal(0, 7, n), 10, 100
    )
    internal_exam1 = np.clip(
        60 + 14 * base_ability + rng.normal(0, 8, n), 10, 100
    )
    # Exam 2 correlated with exam 1 (students are somewhat consistent)
    internal_exam2 = np.clip(
        internal_exam1 + rng.normal(2, 6, n), 10, 100
    )
    participation = np.clip(
        5 + 1.5 * base_ability + rng.normal(0, 1.5, n), 1, 10
    ).astype(float)
    library_visits = np.clip(
        rng.poisson(3, n) + (base_ability * 0.8).astype(int), 0, 15
    ).astype(float)
    num_backlogs = np.clip(
        rng.poisson(0.6, n) - (base_ability > 0.5).astype(int), 0, 10
    ).astype(float)

    # ── Department-specific performance modifiers ──
    dept_modifiers = {'CS': 1.5, 'IT': 0.5, 'ECE': -0.5, 'ME': -1.0, 'CE': -0.5}
    dept_effect = np.array([dept_modifiers[d] for d in department])

    # ── Final score with realistic weighting + reduced noise ──
    final_score = (
        0.22 * attendance_pct +
        0.18 * assignment_avg +
        0.14 * internal_exam1 +
        0.14 * internal_exam2 +
        0.08 * (study_hours * 5) +
        0.10 * (previous_gpa * 8) +
        0.04 * (participation * 3) +
        0.03 * (library_visits * 2) -
        0.07 * (num_backlogs * 10) +
        dept_effect +
        rng.normal(0, 2.5, n)  # Reduced noise: σ=2.5 (was 5.0)
    )
    final_score = np.clip(final_score, 0, 100)

    # ── Introduce ~5% missing values in select columns ──
    assignment_avg_missing = assignment_avg.copy()
    library_visits_missing = library_visits.copy()
    participation_missing = participation.copy()

    for col_arr in [assignment_avg_missing, library_visits_missing, participation_missing]:
        mask = rng.choice([True, False], n, p=[0.05, 0.95])
        col_arr[mask] = np.nan

    # ── Build DataFrame ──
    df = pd.DataFrame({
        'student_id': [f'STU{str(i).zfill(4)}' for i in range(1, n + 1)],
        'gender': gender,
        'department': department,
        'semester': semester,
        'attendance_pct': np.round(attendance_pct, 2),
        'assignment_avg': np.round(assignment_avg_missing, 2),
        'internal_exam1': np.round(internal_exam1, 2),
        'internal_exam2': np.round(internal_exam2, 2),
        'study_hours_day': np.round(study_hours, 2),
        'class_participation': np.round(participation_missing, 2),
        'previous_gpa': np.round(previous_gpa, 2),
        'library_visits': library_visits_missing,
        'num_backlogs': num_backlogs,
        'final_score': np.round(final_score, 2),
    })

    # ── Report ──
    total_missing = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    print(f"   Shape             : {df.shape}")
    print(f"   Missing values    : {total_missing} ({total_missing / total_cells * 100:.1f}%)")
    print(f"   Score range       : {df['final_score'].min():.1f} - {df['final_score'].max():.1f}")
    print(f"   Score mean +/- std: {df['final_score'].mean():.2f} +/- {df['final_score'].std():.2f}")
    print(f"   Departments       : {dict(df['department'].value_counts())}")
    print(f"   Gender split      : {dict(df['gender'].value_counts())}\n")

    return df
