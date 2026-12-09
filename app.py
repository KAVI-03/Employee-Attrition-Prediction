import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd
 
# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AttritionAI — HR Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)
 
# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');
 
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
 
/* Custom cursor */
html { cursor: none !important; }
.cursor-dot {
    width: 8px; height: 8px;
    background: #00FFB2;
    border-radius: 50%;
    position: fixed;
    pointer-events: none;
    z-index: 99999;
    transition: transform 0.1s ease;
    transform: translate(-50%, -50%);
}
.cursor-ring {
    width: 36px; height: 36px;
    border: 2px solid rgba(0,255,178,0.5);
    border-radius: 50%;
    position: fixed;
    pointer-events: none;
    z-index: 99998;
    transition: transform 0.15s ease, width 0.2s, height 0.2s, border-color 0.2s;
    transform: translate(-50%, -50%);
}
 
/* Root / Body */
html, body, .stApp {
    background: #060B14 !important;
    font-family: 'DM Sans', sans-serif;
    color: #E8EDF5;
    min-height: 100vh;
}
 
/* Animated background grid */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(0,255,178,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,255,178,0.04) 1px, transparent 1px);
    background-size: 60px 60px;
    pointer-events: none;
    z-index: 0;
}
 
/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem !important; position: relative; z-index: 1; }
 
/* ─── Header ─────────────────────────────────── */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,255,178,0.1);
    border: 1px solid rgba(0,255,178,0.3);
    color: #00FFB2;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 6px 16px;
    border-radius: 100px;
    margin-bottom: 1.2rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.5rem, 6vw, 4.5rem);
    font-weight: 800;
    line-height: 1.05;
    background: linear-gradient(135deg, #FFFFFF 0%, #00FFB2 50%, #0099FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 1rem;
}
.hero p {
    color: rgba(232,237,245,0.55);
    font-size: 1.05rem;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.7;
}
.hero-line {
    width: 80px; height: 2px;
    background: linear-gradient(90deg, #00FFB2, #0099FF);
    margin: 1.5rem auto 0;
    border-radius: 2px;
}
 
/* ─── Cards ──────────────────────────────────── */
.card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 1.8rem;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(10px);
    transition: border-color 0.3s, box-shadow 0.3s;
    position: relative;
    overflow: hidden;
}
.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,255,178,0.4), transparent);
}
.card:hover {
    border-color: rgba(0,255,178,0.25);
    box-shadow: 0 0 30px rgba(0,255,178,0.06);
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #00FFB2;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.card-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: rgba(0,255,178,0.2);
}
 
/* ─── Sliders ─────────────────────────────────── */
.stSlider > div > div > div > div {
    background: linear-gradient(90deg, #00FFB2, #0099FF) !important;
}
.stSlider > div > div > div > div > div {
    background: #00FFB2 !important;
    border: 3px solid #060B14 !important;
    box-shadow: 0 0 12px rgba(0,255,178,0.6) !important;
    width: 22px !important; height: 22px !important;
}
.stSlider [data-baseweb="slider"] > div:first-child {
    background: rgba(255,255,255,0.08) !important;
}
.stSlider p { color: rgba(232,237,245,0.7) !important; font-size: 0.9rem !important; }
 
/* ─── Selectbox ───────────────────────────────── */
.stSelectbox > label { color: rgba(232,237,245,0.7) !important; font-size: 0.9rem !important; }
.stSelectbox [data-baseweb="select"] > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #E8EDF5 !important;
}
.stSelectbox [data-baseweb="select"] > div:hover {
    border-color: rgba(0,255,178,0.4) !important;
}
 
/* ─── Number Input ────────────────────────────── */
.stNumberInput > label { color: rgba(232,237,245,0.7) !important; font-size: 0.9rem !important; }
.stNumberInput input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #E8EDF5 !important;
    font-size: 1rem !important;
}
.stNumberInput input:focus {
    border-color: rgba(0,255,178,0.5) !important;
    box-shadow: 0 0 0 3px rgba(0,255,178,0.1) !important;
}
 
/* ─── Button ─────────────────────────────────── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #00FFB2 0%, #0099FF 100%) !important;
    color: #060B14 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.05em !important;
    padding: 1rem 2rem !important;
    border: none !important;
    border-radius: 14px !important;
    margin-top: 1rem;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 30px rgba(0,255,178,0.25) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 40px rgba(0,255,178,0.4) !important;
}
.stButton > button:active { transform: translateY(0px) !important; }
 
/* ─── Result Boxes ─────────────────────────────── */
.result-box {
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-top: 1.5rem;
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp 0.6s ease both;
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
.result-danger {
    background: linear-gradient(135deg, rgba(255,59,59,0.15), rgba(255,100,0,0.08));
    border: 1px solid rgba(255,59,59,0.4);
    box-shadow: 0 0 40px rgba(255,59,59,0.12), inset 0 0 60px rgba(255,59,59,0.04);
}
.result-safe {
    background: linear-gradient(135deg, rgba(0,255,178,0.12), rgba(0,153,255,0.08));
    border: 1px solid rgba(0,255,178,0.35);
    box-shadow: 0 0 40px rgba(0,255,178,0.1), inset 0 0 60px rgba(0,255,178,0.03);
}
.result-icon {
    font-size: 3.5rem;
    margin-bottom: 1rem;
    display: block;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.07); }
}
.result-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
}
.result-danger .result-label { color: #FF6B6B; }
.result-safe .result-label { color: #00FFB2; }
.result-sub {
    font-size: 0.95rem;
    color: rgba(232,237,245,0.55);
    margin-bottom: 1.5rem;
}
 
/* ─── Probability Bar ─────────────────────────── */
.prob-bar-wrap {
    background: rgba(255,255,255,0.06);
    border-radius: 100px;
    height: 10px;
    overflow: hidden;
    margin: 0.5rem 0 0.3rem;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 100px;
    transition: width 1s cubic-bezier(0.4,0,0.2,1);
    animation: growBar 1s cubic-bezier(0.4,0,0.2,1) both;
}
@keyframes growBar {
    from { width: 0% !important; }
}
.prob-bar-danger { background: linear-gradient(90deg, #FF6B6B, #FF4500); }
.prob-bar-safe   { background: linear-gradient(90deg, #00FFB2, #0099FF); }
.prob-value {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    margin: 0.5rem 0;
}
.prob-danger { color: #FF6B6B; }
.prob-safe   { color: #00FFB2; }
 
/* ─── Risk Tags ───────────────────────────────── */
.risk-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    justify-content: center;
    margin-top: 1rem;
}
.risk-tag {
    font-size: 0.72rem;
    font-weight: 500;
    padding: 5px 12px;
    border-radius: 100px;
    letter-spacing: 0.05em;
}
.tag-red   { background: rgba(255,107,107,0.15); color: #FF6B6B; border: 1px solid rgba(255,107,107,0.3); }
.tag-green { background: rgba(0,255,178,0.1);    color: #00FFB2; border: 1px solid rgba(0,255,178,0.25); }
.tag-blue  { background: rgba(0,153,255,0.1);    color: #5BB8FF; border: 1px solid rgba(0,153,255,0.25); }
 
/* ─── Stats Bar ───────────────────────────────── */
.stats-row {
    display: grid;
    grid-template-columns: repeat(3,1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.stat-item {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
}
.stat-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00FFB2, #0099FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-lbl { font-size: 0.72rem; color: rgba(232,237,245,0.4); margin-top: 4px; letter-spacing: 0.08em; text-transform: uppercase; }
 
/* ─── Section Divider ─────────────────────────── */
.divider { height: 1px; background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent); margin: 1.5rem 0; }
 
/* Streamlit label color override */
label { color: rgba(232,237,245,0.7) !important; }
.stSlider label, .stSelectbox label, .stNumberInput label { font-family: 'DM Sans', sans-serif !important; }
</style>
 
<!-- Custom Cursor Elements -->
<div class="cursor-dot" id="cursorDot"></div>
<div class="cursor-ring" id="cursorRing"></div>
 
<script>
const dot = document.getElementById('cursorDot');
const ring = document.getElementById('cursorRing');
let mx=0, my=0, rx=0, ry=0;
document.addEventListener('mousemove', e => { mx=e.clientX; my=e.clientY; dot.style.left=mx+'px'; dot.style.top=my+'px'; });
function animate(){
    rx += (mx-rx)*0.12; ry += (my-ry)*0.12;
    ring.style.left=rx+'px'; ring.style.top=ry+'px';
    requestAnimationFrame(animate);
}
animate();
document.querySelectorAll('button, a, input, select, [role=slider]').forEach(el=>{
    el.addEventListener('mouseenter',()=>{ring.style.width='56px';ring.style.height='56px';ring.style.borderColor='rgba(0,255,178,0.9)';dot.style.transform='translate(-50%,-50%) scale(2)';});
    el.addEventListener('mouseleave',()=>{ring.style.width='36px';ring.style.height='36px';ring.style.borderColor='rgba(0,255,178,0.5)';dot.style.transform='translate(-50%,-50%) scale(1)';});
});
</script>
""", unsafe_allow_html=True)
 
# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load('attrition_model.pkl')
    with open('feature_columns.json') as f:
        cols = json.load(f)
    return model, cols
 
model, feature_columns = load_model()
 
# ─── Hero Section ────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">⚡ Powered by Random Forest AI</div>
    <h1>Employee Attrition<br>Intelligence System</h1>
    <p>Predict workforce retention risk with enterprise-grade ML. Input employee profile to get instant, data-backed insights.</p>
    <div class="hero-line"></div>
</div>
""", unsafe_allow_html=True)
 
# ─── Stats Bar ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="stats-row">
    <div class="stat-item"><div class="stat-val">94%</div><div class="stat-lbl">Model Accuracy</div></div>
    <div class="stat-item"><div class="stat-val">46</div><div class="stat-lbl">Feature Inputs</div></div>
    <div class="stat-item"><div class="stat-val">1,470</div><div class="stat-lbl">Training Records</div></div>
</div>
""", unsafe_allow_html=True)
 
# ─── Input Form ──────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 1], gap="medium")
 
with col1:
    st.markdown('<div class="card"><div class="card-title">👤 Personal Profile</div>', unsafe_allow_html=True)
    age = st.slider("Age", 18, 60, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    education = st.selectbox("Education Level", [1, 2, 3, 4, 5],
        format_func=lambda x: {1:"Below College",2:"College",3:"Bachelor",4:"Master",5:"Doctor"}[x])
    distance = st.slider("Distance From Home (km)", 1, 30, 5)
    st.markdown('</div>', unsafe_allow_html=True)
 
with col2:
    st.markdown('<div class="card"><div class="card-title">💼 Work Details</div>', unsafe_allow_html=True)
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    job_role = st.selectbox("Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician",
        "Manufacturing Director", "Healthcare Representative", "Manager",
        "Sales Representative", "Research Director", "Human Resources"
    ])
    job_level = st.slider("Job Level", 1, 5, 2)
    overtime = st.selectbox("OverTime", ["Yes", "No"])
    business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    st.markdown('</div>', unsafe_allow_html=True)
 
with col3:
    st.markdown('<div class="card"><div class="card-title">📊 Satisfaction & Experience</div>', unsafe_allow_html=True)
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
    job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4],
        format_func=lambda x: {1:"😞 Low",2:"😐 Medium",3:"🙂 High",4:"😄 Very High"}[x])
    work_life = st.selectbox("Work-Life Balance", [1, 2, 3, 4],
        format_func=lambda x: {1:"😫 Bad",2:"😐 Good",3:"🙂 Better",4:"😄 Best"}[x])
    years_at_company = st.slider("Years at Company", 0, 40, 5)
    years_in_role = st.slider("Years in Current Role", 0, 18, 3)
    st.markdown('</div>', unsafe_allow_html=True)
 
# ─── Predict Button ──────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_clicked = st.button("🔍 Analyze Attrition Risk", use_container_width=True)
 
# ─── Prediction Logic ─────────────────────────────────────────────────────────
if predict_clicked:
    # Build full feature dict
    input_dict = {col: 0 for col in feature_columns}
 
    # Personal
    input_dict['Age'] = age
    input_dict['Gender'] = 1 if gender == "Male" else 0
    input_dict['DistanceFromHome'] = distance
    input_dict['Education'] = education
 
    # Marital Status one-hot
    for s in ["Single", "Married", "Divorced"]:
        key = f"Status_{s}"
        if key in input_dict:
            input_dict[key] = 1 if marital == s else 0
 
    # Work
    input_dict['JobLevel'] = job_level
    input_dict['OverTime'] = 1 if overtime == "Yes" else 0
    input_dict['MonthlyIncome'] = monthly_income
    input_dict['JobSatisfaction'] = job_satisfaction
    input_dict['WorkLifeBalance'] = work_life
    input_dict['YearsAtCompany'] = years_at_company
    input_dict['YearsInCurrentRole'] = years_in_role
 
    # Business Travel one-hot
    for t in ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]:
        if t in input_dict:
            input_dict[t] = 1 if business_travel == t else 0
 
    # Department
    dept_map = {
        "Sales": "Department_Sales",
        "Research & Development": "Department_Research & Development",
        "Human Resources": "Department_Human Resources"
    }
    for k, v in dept_map.items():
        if v in input_dict:
            input_dict[v] = 1 if department == k else 0
 
    # Job Role
    for role in [
        "Sales Executive","Research Scientist","Laboratory Technician",
        "Manufacturing Director","Healthcare Representative","Manager",
        "Sales Representative","Research Director","Human Resources"
    ]:
        key = f"Role_{role}"
        if key in input_dict:
            input_dict[key] = 1 if job_role == role else 0
 
    input_df = pd.DataFrame([input_dict])
 
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    prob_pct = int(probability * 100)
    stay_pct = 100 - prob_pct
 
    # Risk level
    if prob_pct >= 70:
        risk_level = "🔴 CRITICAL RISK"
        risk_color = "danger"
    elif prob_pct >= 40:
        risk_level = "🟠 MODERATE RISK"
        risk_color = "danger"
    else:
        risk_level = "🟢 LOW RISK"
        risk_color = "safe"
 
    # Identify key risk factors
    risk_factors = []
    if overtime == "Yes": risk_factors.append(("Overtime", "red"))
    if business_travel == "Travel_Frequently": risk_factors.append(("Frequent Travel", "red"))
    if job_satisfaction <= 2: risk_factors.append(("Low Job Satisfaction", "red"))
    if work_life <= 2: risk_factors.append(("Poor Work-Life Balance", "red"))
    if monthly_income < 3000: risk_factors.append(("Low Income", "red"))
    if distance > 20: risk_factors.append(("Long Commute", "red"))
    if years_at_company < 2: risk_factors.append(("New Employee", "blue"))
    if job_satisfaction >= 4: risk_factors.append(("High Job Satisfaction", "green"))
    if work_life >= 4: risk_factors.append(("Great Work-Life Balance", "green"))
 
    # ─── Show Results ──────────────────────────────────────────────────────
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    r_col1, r_col2 = st.columns([1, 1], gap="large")
 
    with r_col1:
        box_cls = f"result-{risk_color}"
        icon = "⚠️" if prediction == 1 else "✅"
        headline = "Likely to Leave" if prediction == 1 else "Likely to Stay"
        sub = "This employee shows significant attrition risk signals." if prediction == 1 else "This employee shows strong retention indicators."
        bar_cls = f"prob-bar-{'danger' if prediction == 1 else 'safe'}"
        val_cls  = f"prob-{'danger' if prediction == 1 else 'safe'}"
 
        tags_html = "".join([
            f'<span class="risk-tag tag-{c}">{label}</span>'
            for label, c in risk_factors[:6]
        ])
 
        st.markdown(f"""
        <div class="result-box {box_cls}">
            <span class="result-icon">{icon}</span>
            <div class="result-label">{headline}</div>
            <div class="result-sub">{sub}</div>
            <div class="prob-value {val_cls}">{prob_pct}%</div>
            <div style="font-size:0.8rem;color:rgba(232,237,245,0.4);margin-bottom:8px;">ATTRITION PROBABILITY</div>
            <div class="prob-bar-wrap">
                <div class="prob-bar-fill {bar_cls}" style="width:{prob_pct}%"></div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:rgba(232,237,245,0.35);margin-top:4px;">
                <span>0%</span><span>50%</span><span>100%</span>
            </div>
            {"<div class='risk-tags'>" + tags_html + "</div>" if tags_html else ""}
        </div>
        """, unsafe_allow_html=True)
 
    with r_col2:
        st.markdown(f"""
        <div class="card" style="height:100%">
            <div class="card-title">📋 Risk Breakdown</div>
            <div style="margin-bottom:1.2rem">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                    <span style="font-size:0.85rem;color:rgba(232,237,245,0.6)">Attrition Risk</span>
                    <span style="font-family:'Syne',sans-serif;font-weight:700;color:#FF6B6B">{prob_pct}%</span>
                </div>
                <div class="prob-bar-wrap">
                    <div class="prob-bar-fill prob-bar-danger" style="width:{prob_pct}%"></div>
                </div>
            </div>
            <div style="margin-bottom:1.2rem">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                    <span style="font-size:0.85rem;color:rgba(232,237,245,0.6)">Retention Likelihood</span>
                    <span style="font-family:'Syne',sans-serif;font-weight:700;color:#00FFB2">{stay_pct}%</span>
                </div>
                <div class="prob-bar-wrap">
                    <div class="prob-bar-fill prob-bar-safe" style="width:{stay_pct}%"></div>
                </div>
            </div>
            <div class="divider"></div>
            <div style="font-size:0.78rem;color:rgba(232,237,245,0.4);line-height:1.8">
                <div>🎯 <b style="color:rgba(232,237,245,0.7)">Risk Level:</b> {risk_level}</div>
                <div>👤 <b style="color:rgba(232,237,245,0.7)">Profile:</b> {age}y, {gender}, {department}</div>
                <div>💰 <b style="color:rgba(232,237,245,0.7)">Income:</b> ${monthly_income:,}/mo</div>
                <div>⏱️ <b style="color:rgba(232,237,245,0.7)">Tenure:</b> {years_at_company} years</div>
                <div>🌙 <b style="color:rgba(232,237,245,0.7)">OverTime:</b> {overtime}</div>
            </div>
            {"<div class='divider'></div><div style='font-size:0.75rem;color:rgba(232,237,245,0.35);text-align:center'>⚠️ AI-generated prediction. Use as decision support only.</div>" if True else ""}
        </div>
        """, unsafe_allow_html=True)
 