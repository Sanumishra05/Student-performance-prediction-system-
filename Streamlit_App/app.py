"""
Streamlit App -- Student Academic Performance Prediction
=========================================================
Interactive web UI for predicting student final exam scores
using the trained Ridge Regression model.
"""

import streamlit as st
import numpy as np
import pickle
import os
import pandas as pd

# ── Page Config ──
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom Styling ──
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stApp { background: linear-gradient(135deg, #0e1117 0%, #1a1f2e 100%); }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .band-excellent { color: #22c55e; font-weight: 700; font-size: 1.3rem; }
    .band-good { color: #3b82f6; font-weight: 700; font-size: 1.3rem; }
    .band-average { color: #eab308; font-weight: 700; font-size: 1.3rem; }
    .band-poor { color: #f97316; font-weight: 700; font-size: 1.3rem; }
    .band-fail { color: #ef4444; font-weight: 700; font-size: 1.3rem; }
    .header-gradient {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the serialized model pipeline."""
    model_path = os.path.join(os.path.dirname(__file__), '..', 'Model', 'student_performance_pipeline.pkl')
    if not os.path.exists(model_path):
        # Fallback: try models/ directory
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'student_performance_pipeline.pkl')
    with open(model_path, 'rb') as f:
        payload = pickle.load(f)
    return payload


def get_performance_band(score):
    """Map score to performance band."""
    if score >= 75:
        return "Excellent", "band-excellent"
    elif score >= 60:
        return "Good", "band-good"
    elif score >= 45:
        return "Average", "band-average"
    elif score >= 35:
        return "Poor", "band-poor"
    else:
        return "Fail", "band-fail"


def build_feature_vector(inputs, feature_names):
    """Build a feature vector matching the trained model's expected features."""
    features = {}

    # Raw numeric features
    features['attendance_pct'] = inputs['attendance_pct']
    features['assignment_avg'] = inputs['assignment_avg']
    features['internal_exam1'] = inputs['internal_exam1']
    features['internal_exam2'] = inputs['internal_exam2']
    features['study_hours_day'] = inputs['study_hours_day']
    features['class_participation'] = inputs['class_participation']
    features['previous_gpa'] = inputs['previous_gpa']
    features['library_visits'] = inputs['library_visits']
    features['num_backlogs'] = inputs['num_backlogs']
    features['semester'] = inputs['semester']

    # One-hot encoded: Gender (drop_first=True -> Female is baseline)
    features['gender_Male'] = 1 if inputs['gender'] == 'Male' else 0

    # One-hot encoded: Department (drop_first=True -> CE is baseline)
    for dept in ['CS', 'ECE', 'IT', 'ME']:
        features[f'department_{dept}'] = 1 if inputs['department'] == dept else 0

    # Missingness flags (no missing in manual input)
    features['assignment_avg_missing'] = 0
    features['class_participation_missing'] = 0
    features['library_visits_missing'] = 0

    # Engineered features
    features['internal_avg'] = (inputs['internal_exam1'] + inputs['internal_exam2']) / 2
    features['internal_consistency'] = np.std([inputs['internal_exam1'], inputs['internal_exam2']])
    features['academic_index'] = (
        0.4 * features['internal_avg'] +
        0.3 * inputs['assignment_avg'] +
        0.3 * inputs['previous_gpa'] * 10
    )

    att = inputs['attendance_pct']
    if att >= 90:
        features['attendance_bin'] = 4
    elif att >= 75:
        features['attendance_bin'] = 3
    elif att >= 60:
        features['attendance_bin'] = 2
    elif att >= 45:
        features['attendance_bin'] = 1
    else:
        features['attendance_bin'] = 0

    features['study_efficiency'] = inputs['study_hours_day'] * inputs['attendance_pct'] / 100
    features['engagement_score'] = inputs['class_participation'] + inputs['library_visits']
    features['backlog_penalty'] = 1 if inputs['num_backlogs'] > 0 else 0
    features['high_performer_flag'] = 1 if inputs['previous_gpa'] >= 8 else 0
    features['gpa_attendance_interaction'] = inputs['previous_gpa'] * inputs['attendance_pct']
    features['exam_trend'] = inputs['internal_exam2'] - inputs['internal_exam1']
    features['total_academic_load'] = inputs['semester'] * inputs['num_backlogs']

    # Build vector in correct order
    vector = [features.get(f, 0) for f in feature_names]
    return np.array(vector).reshape(1, -1)


def main():
    # ── Header ──
    st.markdown('<p class="header-gradient">Student Performance Predictor</p>', unsafe_allow_html=True)
    st.markdown("Predict a student's final exam score using the trained **Ridge Regression** model (R2 = 0.9460)")
    st.divider()

    # Load model
    try:
        payload = load_model()
        model = payload['model']
        scaler = payload['scaler']
        feature_names = payload['feature_names']
        metrics = payload['metrics']
    except FileNotFoundError:
        st.error("Model file not found. Please run the pipeline first: `python student_performance_pipeline.py`")
        return

    # ── Sidebar: Model Info ──
    with st.sidebar:
        st.markdown("### Model Information")
        st.markdown(f"**Algorithm:** Ridge Regression")
        st.markdown(f"**Test R2:** {metrics['R2']:.4f}")
        st.markdown(f"**Test RMSE:** {metrics['RMSE']:.2f}")
        st.markdown(f"**Test MAE:** {metrics['MAE']:.2f}")
        st.markdown(f"**Test MAPE:** {metrics['MAPE']:.2f}%")
        st.divider()
        st.markdown("### Performance Bands")
        st.markdown("- 🟢 **Excellent**: 75+")
        st.markdown("- 🔵 **Good**: 60-74")
        st.markdown("- 🟡 **Average**: 45-59")
        st.markdown("- 🟠 **Poor**: 35-44")
        st.markdown("- 🔴 **Fail**: Below 35")
        st.divider()
        st.markdown("### Top Predictors")
        st.markdown("1. Attendance %")
        st.markdown("2. Assignment Average")
        st.markdown("3. Academic Index")

    # ── Input Form ──
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### Personal Info")
        gender = st.selectbox("Gender", ["Male", "Female"])
        department = st.selectbox("Department", ["CS", "IT", "ECE", "ME", "CE"])
        semester = st.slider("Semester", 1, 8, 4)

    with col2:
        st.markdown("#### Academic Scores")
        attendance_pct = st.slider("Attendance %", 0.0, 100.0, 75.0, 0.5)
        assignment_avg = st.slider("Assignment Average", 0.0, 100.0, 65.0, 0.5)
        internal_exam1 = st.slider("Internal Exam 1", 0.0, 100.0, 60.0, 0.5)
        internal_exam2 = st.slider("Internal Exam 2", 0.0, 100.0, 62.0, 0.5)

    with col3:
        st.markdown("#### Other Indicators")
        study_hours_day = st.slider("Study Hours/Day", 0.0, 12.0, 4.0, 0.5)
        class_participation = st.slider("Class Participation (1-10)", 1.0, 10.0, 6.0, 0.5)
        previous_gpa = st.slider("Previous GPA (0-10)", 0.0, 10.0, 7.0, 0.1)
        library_visits = st.slider("Library Visits/Month", 0, 30, 8)
        num_backlogs = st.slider("Number of Backlogs", 0, 10, 0)

    st.divider()

    # ── Predict ──
    if st.button("Predict Final Score", type="primary", use_container_width=True):
        inputs = {
            'gender': gender,
            'department': department,
            'semester': semester,
            'attendance_pct': attendance_pct,
            'assignment_avg': assignment_avg,
            'internal_exam1': internal_exam1,
            'internal_exam2': internal_exam2,
            'study_hours_day': study_hours_day,
            'class_participation': class_participation,
            'previous_gpa': previous_gpa,
            'library_visits': library_visits,
            'num_backlogs': num_backlogs,
        }

        # Build feature vector and scale
        X_raw = build_feature_vector(inputs, feature_names)
        X_scaled = scaler.transform(X_raw)

        # Predict
        prediction = model.predict(X_scaled)[0]
        prediction = np.clip(prediction, 0, 100)
        band, band_class = get_performance_band(prediction)

        # ── Results ──
        st.markdown("---")
        st.markdown("### Prediction Results")

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{prediction:.1f}</div>
                <div class="metric-label">Predicted Score</div>
            </div>
            """, unsafe_allow_html=True)
        with r2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="{band_class}">{band}</div>
                <div class="metric-label">Performance Band</div>
            </div>
            """, unsafe_allow_html=True)
        with r3:
            academic_index = (
                0.4 * (internal_exam1 + internal_exam2) / 2 +
                0.3 * assignment_avg +
                0.3 * previous_gpa * 10
            )
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{academic_index:.1f}</div>
                <div class="metric-label">Academic Index</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Student Profile Summary ──
        st.markdown("### Student Profile")
        profile_data = {
            'Feature': ['Attendance', 'Assignment Avg', 'Internal Exam 1', 'Internal Exam 2',
                        'Study Hours/Day', 'Previous GPA', 'Library Visits', 'Backlogs'],
            'Value': [f'{attendance_pct:.1f}%', f'{assignment_avg:.1f}', f'{internal_exam1:.1f}',
                      f'{internal_exam2:.1f}', f'{study_hours_day:.1f}h', f'{previous_gpa:.1f}',
                      str(library_visits), str(num_backlogs)],
            'Status': [
                'Good' if attendance_pct >= 75 else 'Low',
                'Good' if assignment_avg >= 60 else 'Needs Improvement',
                'Good' if internal_exam1 >= 50 else 'Low',
                'Good' if internal_exam2 >= 50 else 'Low',
                'Good' if study_hours_day >= 3 else 'Low',
                'Good' if previous_gpa >= 7 else 'Needs Improvement',
                'Active' if library_visits >= 5 else 'Low',
                'Clear' if num_backlogs == 0 else 'At Risk',
            ]
        }
        st.dataframe(pd.DataFrame(profile_data), use_container_width=True, hide_index=True)

        # ── Recommendations ──
        st.markdown("### Recommendations")
        recs = []
        if attendance_pct < 75:
            recs.append("Improve attendance to at least 75% -- attendance is the strongest predictor of performance.")
        if assignment_avg < 60:
            recs.append("Focus on assignments -- consistent submission significantly boosts predicted scores.")
        if study_hours_day < 3:
            recs.append("Increase daily study hours to at least 3 hours for meaningful academic improvement.")
        if num_backlogs > 0:
            recs.append(f"Clear {num_backlogs} backlog(s) to remove the negative penalty on predicted score.")
        if previous_gpa < 6:
            recs.append("Previous GPA is low -- focus on foundational concepts to build a stronger base.")
        if library_visits < 5:
            recs.append("Visit the library more often -- engagement correlates with higher performance.")
        if internal_exam2 < internal_exam1:
            recs.append("Internal exam scores are declining -- review weak topics before the final exam.")

        if not recs:
            st.success("Excellent profile! Keep up the great work.")
        else:
            for r in recs:
                st.warning(r)


if __name__ == '__main__':
    main()
