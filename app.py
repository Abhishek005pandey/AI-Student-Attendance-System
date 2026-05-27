import streamlit as st
import pandas as pd
import os

# Page Config
st.set_page_config(
    page_title="AI Attendance System",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.big-title {
    font-size: 55px;
    font-weight: bold;
    color: #111827;
    text-align: center;
    margin-bottom: 10px;
}

.sub-title {
    text-align: center;
    color: #6b7280;
    font-size: 20px;
    margin-bottom: 40px;
}

.metric-card {
    background-color: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    text-align: center;
}

.metric-number {
    font-size: 40px;
    font-weight: bold;
    color: #2563eb;
}

.metric-label {
    font-size: 18px;
    color: #6b7280;
}

.section-title {
    font-size: 28px;
    font-weight: bold;
    margin-top: 30px;
    margin-bottom: 15px;
    color: #111827;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 50px;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    '<div class="big-title">🧠 AI Student Attendance Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Real-Time Face Recognition Attendance System</div>',
    unsafe_allow_html=True
)

# File Path
file_path = "attendance/attendance.csv"

# Check file exists
if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    # Reset index
    df.reset_index(drop=True, inplace=True)

    # Metrics
    total_records = len(df)
    total_students = df["Name"].nunique()
    latest_student = df.iloc[-1]["Name"]

    # Top Cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{total_students}</div>
            <div class="metric-label">Total Students</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{total_records}</div>
            <div class="metric-label">Attendance Records</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{latest_student}</div>
            <div class="metric-label">Last Detected</div>
        </div>
        """, unsafe_allow_html=True)

    # Attendance Records
    st.markdown(
        '<div class="section-title">📋 Attendance Records</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df,
        use_container_width=True,
        height=300
    )

    # Analytics
    st.markdown(
        '<div class="section-title">📊 Attendance Analytics</div>',
        unsafe_allow_html=True
    )

    attendance_count = df["Name"].value_counts()

    st.bar_chart(attendance_count)

    # Search
    st.markdown(
        '<div class="section-title">🔍 Search Student</div>',
        unsafe_allow_html=True
    )

    search = st.text_input("Enter Student Name")

    if search:

        filtered_df = df[
            df["Name"].str.contains(search, case=False)
        ]

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

else:
    st.warning("⚠ No attendance records found.")

# Footer
st.markdown("""
<div class="footer">
Developed using OpenCV + Machine Learning + Streamlit 🚀
</div>
""", unsafe_allow_html=True)