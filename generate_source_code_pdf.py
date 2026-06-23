"""
Source Code PDF Generator -- Student Academic Performance Prediction
=====================================================================
Generates a comprehensive PDF containing the full project folder structure
and all source code files with line numbers and syntax-aware formatting.
"""

import os
import sys
import time
from fpdf import FPDF


# ── Project root ──
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class SourceCodePDF(FPDF):
    """Custom PDF for source code documentation."""

    def header(self):
        self.set_font('Helvetica', 'B', 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 7, 'Student Academic Performance Prediction -- Source Code', 0, 1, 'C')
        self.set_draw_color(180, 180, 180)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')

    def chapter_heading(self, title):
        """Major section heading."""
        self.set_font('Helvetica', 'B', 16)
        self.set_text_color(30, 60, 120)
        self.ln(4)
        self.cell(0, 10, title, 0, 1, 'L')
        self.set_draw_color(30, 60, 120)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def section_heading(self, title):
        """Sub-section heading."""
        self.set_font('Helvetica', 'B', 13)
        self.set_text_color(50, 80, 140)
        self.ln(2)
        self.cell(0, 8, title, 0, 1, 'L')
        self.ln(2)

    def file_heading(self, filepath, description=""):
        """File-level heading with path and optional description."""
        self.set_font('Helvetica', 'B', 11)
        self.set_text_color(30, 60, 120)
        self.ln(3)
        self.cell(0, 7, filepath, 0, 1, 'L')
        if description:
            self.set_font('Helvetica', 'I', 9)
            self.set_text_color(100, 100, 100)
            self.cell(0, 5, description, 0, 1, 'L')
        self.set_draw_color(150, 180, 220)
        self.line(10, self.get_y() + 1, 200, self.get_y() + 1)
        self.ln(3)

    def body_text(self, text):
        self.set_font('Helvetica', '', 11)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def code_block(self, code_text, language="python"):
        """Render source code with line numbers in a monospaced font."""
        lines = code_text.rstrip('\n').split('\n')

        # Background box styling
        self.set_fill_color(245, 247, 250)
        self.set_draw_color(200, 210, 225)

        line_num_width = 12
        code_width = 178

        for i, line in enumerate(lines, 1):
            # Check for page break
            if self.get_y() > 265:
                self.add_page()

            # Line number
            self.set_font('Courier', '', 8)
            self.set_text_color(160, 160, 180)
            self.cell(line_num_width, 4.5, str(i).rjust(4), 0, 0, 'R', True)

            # Separator
            self.set_text_color(200, 200, 220)
            self.cell(2, 4.5, '|', 0, 0, 'C', True)

            # Code content - truncate if too long
            self.set_font('Courier', '', 8)

            # Determine text color based on content
            stripped = line.strip()
            if stripped.startswith('#') or stripped.startswith('//'):
                # Comments
                self.set_text_color(80, 140, 80)
            elif stripped.startswith('def ') or stripped.startswith('class '):
                # Function/Class definitions
                self.set_text_color(30, 60, 180)
            elif stripped.startswith('import ') or stripped.startswith('from '):
                # Import statements
                self.set_text_color(160, 80, 40)
            elif stripped.startswith('"""') or stripped.startswith("'''"):
                # Docstrings
                self.set_text_color(80, 140, 80)
            elif stripped.startswith('return ') or stripped.startswith('yield '):
                # Return statements
                self.set_text_color(140, 40, 140)
            else:
                # Normal code
                self.set_text_color(40, 40, 50)

            # Safely encode the line: replace characters not in latin-1
            safe_line = line.replace('\t', '    ')
            # Truncate very long lines
            if len(safe_line) > 115:
                safe_line = safe_line[:112] + '...'

            self.cell(code_width, 4.5, safe_line, 0, 1, 'L', True)

        self.ln(4)

    def add_table(self, headers, data, col_widths=None):
        """Draw a formatted table."""
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)

        self.set_font('Helvetica', 'B', 10)
        self.set_fill_color(30, 60, 120)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 8, h, 1, 0, 'C', True)
        self.ln()

        self.set_font('Helvetica', '', 10)
        self.set_text_color(40, 40, 40)
        fill = False
        for row in data:
            if fill:
                self.set_fill_color(230, 238, 250)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 7, str(cell), 1, 0, 'C', True)
            self.ln()
            fill = not fill
        self.ln(4)


def read_file_safe(filepath):
    """Read a file, handling encoding issues."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        # Replace characters that fpdf can't handle (non-latin1)
        content = content.encode('latin-1', errors='replace').decode('latin-1')
        return content
    except Exception as e:
        return f"# Error reading file: {e}"


def generate_source_code_pdf():
    """Generate a comprehensive source code PDF."""
    print("=" * 65)
    print("  Generating Source Code PDF...")
    print("=" * 65 + "\n")

    pdf = SourceCodePDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ══════════════════════════════════════════════════════════════════
    #                         COVER PAGE
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.ln(35)
    pdf.set_font('Helvetica', 'B', 28)
    pdf.set_text_color(30, 60, 120)
    pdf.cell(0, 15, 'Student Academic Performance', 0, 1, 'C')
    pdf.cell(0, 15, 'Prediction System', 0, 1, 'C')
    pdf.ln(8)
    pdf.set_font('Helvetica', 'B', 18)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, 'Source Code Documentation', 0, 1, 'C')
    pdf.ln(12)
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f'Generated: {time.strftime("%B %d, %Y")}', 0, 1, 'C')
    pdf.cell(0, 8, 'Language: Python 3.x', 0, 1, 'C')
    pdf.cell(0, 8, 'Framework: scikit-learn | pandas | matplotlib | Streamlit', 0, 1, 'C')
    pdf.ln(20)
    pdf.set_draw_color(30, 60, 120)
    pdf.line(40, pdf.get_y(), 170, pdf.get_y())
    pdf.ln(5)
    pdf.set_font('Helvetica', 'I', 10)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 8, 'Complete source code listing with folder structure and annotations', 0, 1, 'C')

    # ══════════════════════════════════════════════════════════════════
    #                    TABLE OF CONTENTS
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_heading('Table of Contents')

    toc_items = [
        ('A. Source Code Folder Structure', []),
        ('B. Root-Level Files', [
            'B.1 student_performance_pipeline.py',
            'B.2 generate_report.py',
            'B.3 requirements.txt',
            'B.4 README.md',
        ]),
        ('C. Source Modules (src/)', [
            'C.1 __init__.py',
            'C.2 data_generator.py',
            'C.3 data_cleaner.py',
            'C.4 feature_engineer.py',
            'C.5 model_trainer.py',
            'C.6 model_evaluator.py',
            'C.7 visualizer.py',
            'C.8 model_serializer.py',
        ]),
        ('D. Streamlit Web Application', [
            'D.1 Streamlit_App/app.py',
        ]),
        ('E. File Summary Table', []),
    ]

    for section, items in toc_items:
        pdf.set_font('Helvetica', 'B', 12)
        pdf.set_text_color(30, 60, 120)
        pdf.cell(0, 8, section, 0, 1, 'L')
        for item in items:
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(60, 60, 60)
            pdf.cell(12, 7, '', 0, 0)
            pdf.cell(0, 7, item, 0, 1, 'L')
        pdf.ln(2)

    # ══════════════════════════════════════════════════════════════════
    #           A. SOURCE CODE FOLDER STRUCTURE
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_heading('A. Source Code Folder Structure')

    pdf.body_text(
        'The project follows a modular architecture with clear separation of concerns. '
        'Each component of the ML pipeline is encapsulated in its own module within the src/ '
        'directory, while deployment and documentation artifacts are organized in dedicated folders.'
    )

    folder_structure = (
        'Student_Performance_Prediction/\n'
        '|\n'
        '|-- Dataset/\n'
        '|   +-- student_data.csv                  # Generated dataset (1000 students)\n'
        '|\n'
        '|-- Notebook/\n'
        '|   +-- Student_Performance_Analysis.ipynb # Full analysis notebook\n'
        '|\n'
        '|-- Model/\n'
        '|   +-- student_performance_pipeline.pkl   # Trained Ridge Regression model\n'
        '|\n'
        '|-- Streamlit_App/\n'
        '|   +-- app.py                            # Interactive prediction web UI\n'
        '|\n'
        '|-- Documentation/\n'
        '|   |-- PRD.md                            # Product Requirements Document\n'
        '|   |-- Walkthrough.md                    # Technical walkthrough\n'
        '|   |-- decision.md                       # Design decisions log\n'
        '|   |-- Student_Performance_Project_Report.pdf\n'
        '|   +-- student_performance_dashboard.png # 12-panel visualization\n'
        '|\n'
        '|-- src/                                  # Source modules\n'
        '|   |-- __init__.py\n'
        '|   |-- data_generator.py                # Synthetic data generation\n'
        '|   |-- data_cleaner.py                  # Outlier capping, imputation\n'
        '|   |-- feature_engineer.py              # Feature engineering\n'
        '|   |-- model_trainer.py                 # GridSearchCV training\n'
        '|   |-- model_evaluator.py               # Evaluation & fairness audit\n'
        '|   |-- visualizer.py                    # Dashboard generation\n'
        '|   +-- model_serializer.py              # Model serialization\n'
        '|\n'
        '|-- student_performance_pipeline.py       # Main pipeline orchestrator\n'
        '|-- generate_report.py                    # PDF report generator\n'
        '|-- requirements.txt                      # Python dependencies\n'
        '+-- README.md                             # Project overview\n'
    )

    pdf.code_block(folder_structure, language="text")

    pdf.section_heading('Module Descriptions')
    pdf.add_table(
        ['Module', 'Purpose', 'Lines'],
        [
            ['student_performance_pipeline.py', 'Main orchestrator - runs all 7 stages', '83'],
            ['generate_report.py', 'Generates 19-page PDF project report', '882'],
            ['src/data_generator.py', 'Synthetic dataset generation with correlations', '140'],
            ['src/data_cleaner.py', 'Outlier capping, imputation, quality checks', '104'],
            ['src/feature_engineer.py', 'One-Hot Encoding, 11 engineered features', '106'],
            ['src/model_trainer.py', 'GridSearchCV for 6 regression models', '157'],
            ['src/model_evaluator.py', 'Metrics, fairness audit, feature importance', '140'],
            ['src/visualizer.py', '12-panel dark-themed dashboard', '227'],
            ['src/model_serializer.py', 'Pickle serialization with verification', '125'],
            ['Streamlit_App/app.py', 'Interactive web UI for predictions', '324'],
        ],
        col_widths=[62, 90, 20]
    )

    # ══════════════════════════════════════════════════════════════════
    #           B. ROOT-LEVEL FILES
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_heading('B. Root-Level Files')

    # B.1 student_performance_pipeline.py
    pdf.file_heading(
        'B.1  student_performance_pipeline.py',
        'Main pipeline orchestrator -- runs the end-to-end ML workflow'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'student_performance_pipeline.py'))
    pdf.code_block(code)

    # B.2 generate_report.py
    pdf.add_page()
    pdf.file_heading(
        'B.2  generate_report.py',
        'Generates a 19-page structured PDF project report with tables and charts'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'generate_report.py'))
    pdf.code_block(code)

    # B.3 requirements.txt
    pdf.add_page()
    pdf.file_heading(
        'B.3  requirements.txt',
        'Python package dependencies'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'requirements.txt'))
    pdf.code_block(code)

    # B.4 README.md
    pdf.file_heading(
        'B.4  README.md',
        'Project overview, setup instructions, and key results'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'README.md'))
    pdf.code_block(code)

    # ══════════════════════════════════════════════════════════════════
    #           C. SOURCE MODULES (src/)
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_heading('C. Source Modules (src/)')
    pdf.body_text(
        'The src/ directory contains the core ML pipeline modules. Each module handles a '
        'specific stage of the pipeline, enabling modular testing and maintenance.'
    )

    # C.1 __init__.py
    pdf.file_heading(
        'C.1  src/__init__.py',
        'Package initialization'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', '__init__.py'))
    pdf.code_block(code)

    # C.2 data_generator.py
    pdf.file_heading(
        'C.2  src/data_generator.py',
        'Generates 1000 synthetic student records with inter-feature correlations'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'data_generator.py'))
    pdf.code_block(code)

    # C.3 data_cleaner.py
    pdf.add_page()
    pdf.file_heading(
        'C.3  src/data_cleaner.py',
        'IQR outlier capping, missingness flags, median imputation, duplicate removal'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'data_cleaner.py'))
    pdf.code_block(code)

    # C.4 feature_engineer.py
    pdf.add_page()
    pdf.file_heading(
        'C.4  src/feature_engineer.py',
        'One-Hot Encoding for categoricals and 11 composite/interaction features'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'feature_engineer.py'))
    pdf.code_block(code)

    # C.5 model_trainer.py
    pdf.add_page()
    pdf.file_heading(
        'C.5  src/model_trainer.py',
        'Trains 6 regression models with GridSearchCV hyperparameter tuning'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'model_trainer.py'))
    pdf.code_block(code)

    # C.6 model_evaluator.py
    pdf.add_page()
    pdf.file_heading(
        'C.6  src/model_evaluator.py',
        'Best model selection, fairness audit, permutation importance, coefficients'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'model_evaluator.py'))
    pdf.code_block(code)

    # C.7 visualizer.py
    pdf.add_page()
    pdf.file_heading(
        'C.7  src/visualizer.py',
        'Generates a 12-panel dark-themed evaluation dashboard (PNG)'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'visualizer.py'))
    pdf.code_block(code)

    # C.8 model_serializer.py
    pdf.add_page()
    pdf.file_heading(
        'C.8  src/model_serializer.py',
        'Pickle serialization of model pipeline with verification'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'src', 'model_serializer.py'))
    pdf.code_block(code)

    # ══════════════════════════════════════════════════════════════════
    #           D. STREAMLIT WEB APPLICATION
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_heading('D. Streamlit Web Application')
    pdf.body_text(
        'The Streamlit app provides an interactive web interface for real-time student '
        'performance prediction. Users can input student features via sliders and receive '
        'an instant predicted score, performance band, and personalized recommendations.'
    )

    pdf.file_heading(
        'D.1  Streamlit_App/app.py',
        'Interactive prediction UI with real-time scoring and recommendations'
    )
    code = read_file_safe(os.path.join(PROJECT_ROOT, 'Streamlit_App', 'app.py'))
    pdf.code_block(code)

    # ══════════════════════════════════════════════════════════════════
    #           E. FILE SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_heading('E. File Summary Table')
    pdf.body_text(
        'The following table summarizes all source code files in the project with their '
        'locations, sizes, and primary responsibilities.'
    )

    # Gather file stats
    file_entries = [
        ('student_performance_pipeline.py', './', 'Main pipeline orchestrator'),
        ('generate_report.py', './', 'PDF report generator'),
        ('generate_source_code_pdf.py', './', 'Source code PDF generator'),
        ('requirements.txt', './', 'Package dependencies'),
        ('README.md', './', 'Project documentation'),
        ('__init__.py', 'src/', 'Package init'),
        ('data_generator.py', 'src/', 'Synthetic data generation'),
        ('data_cleaner.py', 'src/', 'Data preprocessing'),
        ('feature_engineer.py', 'src/', 'Feature engineering'),
        ('model_trainer.py', 'src/', 'Model training + GridSearchCV'),
        ('model_evaluator.py', 'src/', 'Evaluation + fairness audit'),
        ('visualizer.py', 'src/', 'Dashboard visualization'),
        ('model_serializer.py', 'src/', 'Model serialization'),
        ('app.py', 'Streamlit_App/', 'Interactive web UI'),
    ]

    summary_data = []
    for fname, folder, purpose in file_entries:
        fpath = os.path.join(PROJECT_ROOT, folder, fname)
        if os.path.exists(fpath):
            size = os.path.getsize(fpath)
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    lines = len(f.readlines())
            except Exception:
                lines = '?'
            summary_data.append([fname, folder, str(lines), f'{size:,}', purpose])
        else:
            summary_data.append([fname, folder, '?', '?', purpose])

    pdf.add_table(
        ['File', 'Location', 'Lines', 'Bytes', 'Purpose'],
        summary_data,
        col_widths=[48, 30, 18, 22, 72]
    )

    # Total lines
    total_lines = sum(int(r[2]) for r in summary_data if r[2] != '?')
    total_bytes = sum(int(r[3].replace(',', '')) for r in summary_data if r[3] != '?')
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(30, 60, 120)
    pdf.cell(0, 8, f'Total: {len(summary_data)} files | {total_lines:,} lines | {total_bytes:,} bytes', 0, 1, 'L')

    # ── SAVE PDF ──
    output_path = os.path.join(PROJECT_ROOT, 'Student_Performance_Source_Code.pdf')
    pdf.output(output_path)
    print(f"\n   [OK] Source Code PDF saved to: {output_path}")
    print(f"   Total pages: {pdf.page_no()}")
    print("=" * 65)

    return output_path


if __name__ == '__main__':
    generate_source_code_pdf()
