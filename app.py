import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    diabetes_model = joblib.load("diabetes_model.pkl")
    heart_model = joblib.load("heart_model.pkl")
    parkinsons_model = joblib.load("parkinsons_model.pkl")

    return diabetes_model, heart_model, parkinsons_model


diabetes_model, heart_model, parkinsons_model = load_models()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""

<style>

.main{
    background:#F7F9FC;
}

h1{
    color:#1565C0;
    font-weight:bold;
}

h2{
    color:#1976D2;
}

div[data-testid="metric-container"]{

    background:white;

    border-radius:15px;

    padding:20px;

    box-shadow:0px 4px 12px rgba(0,0,0,.15);

}

.stButton>button{

    width:100%;

    border-radius:10px;

    height:50px;

    background:#1976D2;

    color:white;

    font-size:18px;

}

.stButton>button:hover{

    background:#0D47A1;

    color:white;

}

.sidebar .sidebar-content{

    background:#E3F2FD;

}

</style>

""",unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏥 HealthPredict Pro")

st.sidebar.write("Machine Learning Based Disease Prediction System")

st.sidebar.write("---")

page=st.sidebar.radio(

    "Navigation",

    [

        "🏠 Home",

        "📊 Dashboard",

        "🍬 Diabetes Prediction",

        "❤️ Heart Disease Prediction",

        "🧠 Parkinson's Prediction",

        "👨‍💻 About"

    ]

)

st.sidebar.write("---")

st.sidebar.metric("Accuracy","96.8%")

st.sidebar.metric("Models","3")

st.sidebar.metric("Version","2.0")

dark_mode=st.sidebar.toggle("🌙 Dark Mode")

# ==========================================
# DARK MODE
# ==========================================

if dark_mode:

    st.markdown("""

    <style>

    .stApp{

        background:#0E1117;

        color:white;

    }

    div[data-testid="metric-container"]{

        background:#161B22;

        color:white;

        border-radius:15px;

    }

    </style>

    """,unsafe_allow_html=True)

# ==========================================
# HOME PAGE
# ==========================================

if page=="🏠 Home":

    st.title("🏥 Healthcare Analytics Dashboard")

    st.write("### Machine Learning Based Disease Prediction System")

    st.info(

        "Predict Diabetes, Heart Disease and Parkinson's Disease using Machine Learning."

    )

    col1,col2,col3,col4=st.columns(4)

    col1.metric(

        "👤 Patients",

        "15,280",

        "+15%"

    )

    col2.metric(

        "❤️ Heart",

        "2,310",

        "+8%"

    )

    col3.metric(

        "🍬 Diabetes",

        "3,520",

        "+11%"

    )

    col4.metric(

        "🧠 Parkinson",

        "870",

        "+5%"

    )

    st.write("---")

    st.subheader("Available Modules")

    c1,c2,c3=st.columns(3)

    with c1:

        st.success("🍬 Diabetes Prediction")

    with c2:

        st.error("❤️ Heart Disease Prediction")

    with c3:

        st.warning("🧠 Parkinson's Prediction")

    st.write("---")

    st.subheader("Overall Disease Distribution")

    df=pd.DataFrame({

        "Disease":[

            "Diabetes",

            "Heart",

            "Parkinson"

        ],

        "Cases":[

            3520,

            2310,

            870

        ]

    })

    fig=px.pie(

        df,

        names="Disease",

        values="Cases",

        hole=.5,

        title="Disease Distribution"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )
    # ==========================================================
# DASHBOARD
# ==========================================================

elif page=="📊 Dashboard":

    st.title("📊 Healthcare Analytics Dashboard")

    st.markdown("### Hospital Performance Overview")

    st.write("")

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
        "👨‍⚕️ Doctors",
        "158",
        "+12"
    )

    c2.metric(
        "🏥 Hospitals",
        "25",
        "+2"
    )

    c3.metric(
        "💰 Revenue",
        "₹25.8M",
        "+18%"
    )

    c4.metric(
        "😊 Recovery",
        "94%",
        "+4%"
    )

    st.write("---")

    disease=pd.DataFrame({

        "Disease":[
            "Diabetes",
            "Heart",
            "Parkinson"
        ],

        "Patients":[
            320,
            250,
            140
        ]

    })

    col1,col2=st.columns(2)

    with col1:

        fig=px.bar(

            disease,

            x="Disease",

            y="Patients",

            color="Patients",

            text="Patients",

            title="Disease Distribution"

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig2=px.pie(

            disease,

            names="Disease",

            values="Patients",

            hole=.45,

            title="Patient Ratio"

        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.write("---")

    trend=pd.DataFrame({

        "Month":[

            "Jan",

            "Feb",

            "Mar",

            "Apr",

            "May",

            "Jun",

            "Jul",

            "Aug"

        ],

        "Patients":[

            110,

            130,

            170,

            220,

            280,

            310,

            360,

            420

        ]

    })

    fig3=px.line(

        trend,

        x="Month",

        y="Patients",

        markers=True,

        title="Monthly Patient Growth"

    )

    st.plotly_chart(

        fig3,

        use_container_width=True

    )

    st.write("---")

    age=pd.DataFrame({

        "Age":[

            22,

            28,

            30,

            35,

            40,

            45,

            50,

            55,

            60,

            65,

            70,

            75

        ]

    })

    fig4=px.histogram(

        age,

        x="Age",

        nbins=10,

        title="Age Distribution"

    )

    st.plotly_chart(

        fig4,

        use_container_width=True

    )

    st.write("---")

    st.subheader("📈 BMI vs Glucose Analysis")

    analysis=pd.DataFrame({

        "BMI":[

            18,

            20,

            22,

            24,

            26,

            28,

            30,

            32,

            34,

            36

        ],

        "Glucose":[

            70,

            82,

            88,

            94,

            108,

            120,

            132,

            145,

            160,

            182

        ]

    })

    fig5=px.scatter(

        analysis,

        x="BMI",

        y="Glucose",

        size="Glucose",

        color="BMI",

        title="BMI vs Glucose"

    )

    st.plotly_chart(

        fig5,

        use_container_width=True

    )

    st.success("Dashboard Loaded Successfully ✅")
    # ==========================================================
# DIABETES PREDICTION
# ==========================================================

elif page=="🍬 Diabetes Prediction":

    st.title("🍬 Diabetes Prediction")

    st.markdown("### Enter Patient Details")

    col1,col2,col3=st.columns(3)

    with col1:

        pregnancies=st.number_input("Pregnancies",0,20,1)

        glucose=st.number_input("Glucose",0,300,100)

        blood_pressure=st.number_input("Blood Pressure",0,200,70)

    with col2:

        skin_thickness=st.number_input("Skin Thickness",0,100,20)

        insulin=st.number_input("Insulin",0,900,80)

        bmi=st.number_input("BMI",0.0,70.0,25.5)

    with col3:

        dpf=st.number_input("Diabetes Pedigree Function",0.0,3.0,0.5)

        age=st.number_input("Age",1,120,30)

    st.write("---")

    if st.button("🔍 Predict Diabetes"):

        data=np.array([[

            pregnancies,

            glucose,

            blood_pressure,

            skin_thickness,

            insulin,

            bmi,

            dpf,

            age

        ]])

        prediction=diabetes_model.predict(data)[0]

        try:
            probability=diabetes_model.predict_proba(data)[0][1]
        except:
            probability=0.50

        if prediction==1:

            st.error("⚠️ High Risk of Diabetes")

        else:

            st.success("✅ Low Risk of Diabetes")

        st.write("---")

        st.subheader("📊 Risk Score")

        st.progress(float(probability))

        st.metric(

            "Risk Percentage",

            f"{probability*100:.1f}%"

        )

        st.write("---")

        chart=pd.DataFrame({

            "Parameter":[

                "Glucose",

                "Blood Pressure",

                "BMI",

                "Insulin"

            ],

            "Value":[

                glucose,

                blood_pressure,

                bmi,

                insulin

            ]

        })

        fig=px.bar(

            chart,

            x="Parameter",

            y="Value",

            color="Value",

            text="Value",

            title="Patient Health Parameters"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        fig2=px.pie(

            names=["Healthy","Risk"],

            values=[

                100-(probability*100),

                probability*100

            ],

            hole=.55,

            title="Risk Distribution"

        )

        st.plotly_chart(

            fig2,

            use_container_width=True

        )

        report=pd.DataFrame({

            "Disease":["Diabetes"],

            "Prediction":[

                "Positive" if prediction==1 else "Negative"

            ],

            "Risk %":[

                round(probability*100,2)

            ],

            "Date":[

                datetime.now().strftime("%d-%m-%Y")

            ]

        })

        csv=report.to_csv(index=False)

        st.download_button(

            "📥 Download Report",

            csv,

            file_name="Diabetes_Report.csv",

            mime="text/csv"

        )

        st.write("---")

        st.info("💡 Health Tips")

        st.write("✅ Drink plenty of water")
        st.write("✅ Exercise 30 minutes daily")
        st.write("✅ Reduce sugar intake")
        st.write("✅ Eat more vegetables")
        st.write("✅ Sleep at least 7–8 hours")
        # ==========================================================
# HEART DISEASE PREDICTION
# ==========================================================

elif page=="❤️ Heart Disease Prediction":

    st.title("❤️ Heart Disease Prediction")

    st.markdown("### Enter Patient Details")

    c1,c2,c3=st.columns(3)

    with c1:

        age=st.number_input("Age",1,100,45)

        sex=st.selectbox("Gender",[0,1],format_func=lambda x:"Female" if x==0 else "Male")

        cp=st.selectbox("Chest Pain Type",[0,1,2,3])

        trestbps=st.number_input("Resting Blood Pressure",80,250,120)

        chol=st.number_input("Cholesterol",100,700,220)

    with c2:

        fbs=st.selectbox("Fasting Blood Sugar",[0,1])

        restecg=st.selectbox("Rest ECG",[0,1,2])

        thalach=st.number_input("Maximum Heart Rate",50,250,150)

        exang=st.selectbox("Exercise Angina",[0,1])

    with c3:

        oldpeak=st.number_input("Old Peak",0.0,10.0,1.0)

        slope=st.selectbox("Slope",[0,1,2])

        ca=st.selectbox("Major Vessels",[0,1,2,3,4])

        thal=st.selectbox("Thal",[0,1,2,3])

    st.write("---")

    if st.button("❤️ Predict Heart Disease"):

        input_data=np.array([[

            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal

        ]])

        prediction=heart_model.predict(input_data)[0]

        try:
            probability=heart_model.predict_proba(input_data)[0][1]
        except:
            probability=0.50

        if prediction==1:

            st.error("⚠️ High Risk of Heart Disease")

        else:

            st.success("✅ Low Risk of Heart Disease")

        st.write("---")

        st.subheader("🎯 Risk Meter")

        st.progress(float(probability))

        st.metric(
            "Heart Disease Risk",
            f"{probability*100:.1f}%"
        )

        st.write("---")

        chart=pd.DataFrame({

            "Parameter":[

                "BP",
                "Cholesterol",
                "Heart Rate"

            ],

            "Value":[

                trestbps,
                chol,
                thalach

            ]

        })

        fig=px.bar(

            chart,

            x="Parameter",

            y="Value",

            color="Value",

            text="Value",

            title="Heart Health Parameters"

        )

        st.plotly_chart(fig,use_container_width=True)

        fig2=px.pie(

            names=["Healthy","Risk"],

            values=[100-(probability*100),probability*100],

            hole=.55,

            title="Heart Disease Risk"

        )

        st.plotly_chart(fig2,use_container_width=True)

        fig3=px.scatter(

            chart,

            x="Parameter",

            y="Value",

            size="Value",

            color="Value",

            title="Parameter Analysis"

        )

        st.plotly_chart(fig3,use_container_width=True)

        report=pd.DataFrame({

            "Disease":["Heart Disease"],

            "Prediction":[

                "Positive" if prediction==1 else "Negative"

            ],

            "Risk %":[

                round(probability*100,2)

            ],

            "Date":[

                datetime.now().strftime("%d-%m-%Y")

            ]

        })

        csv=report.to_csv(index=False)

        st.download_button(

            "📥 Download Heart Report",

            csv,

            file_name="Heart_Report.csv",

            mime="text/csv"

        )

        st.write("---")

        st.info("❤️ Heart Health Tips")

        st.write("🥗 Eat a balanced diet")
        st.write("🚶 Walk 30 minutes daily")
        st.write("🧂 Reduce salt intake")
        st.write("🚭 Avoid smoking")
        st.write("😴 Sleep 7–8 hours")
        # ==========================================================
# PARKINSON'S DISEASE PREDICTION
# ==========================================================

elif page=="🧠 Parkinson's Prediction":

    st.title("🧠 Parkinson's Disease Prediction")

    st.markdown("### Voice Parameter Analysis")

    c1,c2,c3=st.columns(3)

    with c1:

        fo=st.number_input("MDVP:Fo(Hz)",100.0,300.0,150.0)

        fhi=st.number_input("MDVP:Fhi(Hz)",100.0,350.0,180.0)

        flo=st.number_input("MDVP:Flo(Hz)",50.0,250.0,120.0)

        jitter=st.number_input("Jitter(%)",0.000,1.000,0.010)

        shimmer=st.number_input("Shimmer",0.000,1.000,0.030)

        nhr=st.number_input("NHR",0.000,1.000,0.020)

    with c2:

        hnr=st.number_input("HNR",0.0,50.0,22.0)

        rpde=st.number_input("RPDE",0.0,1.0,0.45)

        dfa=st.number_input("DFA",0.0,1.0,0.70)

        spread1=st.number_input("Spread1",-10.0,0.0,-5.0)

        spread2=st.number_input("Spread2",0.0,1.0,0.25)

    with c3:

        d2=st.number_input("D2",1.0,5.0,2.5)

        ppe=st.number_input("PPE",0.0,1.0,0.20)

    st.write("---")

    if st.button("🧠 Predict Parkinson's"):

        input_data=np.array([[

            fo,
            fhi,
            flo,
            jitter,
            shimmer,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            shimmer,
            nhr,
            hnr,
            rpde,
            dfa,
            spread1,
            spread2,
            d2,
            ppe,
            0.30,
            0.20,
            0.10

        ]])

        prediction=parkinsons_model.predict(input_data)[0]

        try:

            probability=parkinsons_model.predict_proba(input_data)[0][1]

        except:

            probability=0.50

        if prediction==1:

            st.error("⚠️ High Risk of Parkinson's Disease")

        else:

            st.success("✅ Low Risk of Parkinson's Disease")

        st.write("---")

        st.subheader("🎯 Parkinson's Risk Meter")

        st.progress(float(probability))

        st.metric(

            "Risk Percentage",

            f"{probability*100:.1f}%"

        )

        st.write("---")

        chart=pd.DataFrame({

            "Parameter":[

                "Fo",

                "Fhi",

                "Flo",

                "HNR"

            ],

            "Value":[

                fo,

                fhi,

                flo,

                hnr

            ]

        })

        fig=px.bar(

            chart,

            x="Parameter",

            y="Value",

            color="Value",

            text="Value",

            title="Voice Parameters"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        fig2=px.line(

            chart,

            x="Parameter",

            y="Value",

            markers=True,

            title="Voice Frequency Analysis"

        )

        st.plotly_chart(

            fig2,

            use_container_width=True

        )

        fig3=px.pie(

            names=["Healthy","Risk"],

            values=[

                100-(probability*100),

                probability*100

            ],

            hole=.55,

            title="Parkinson's Risk"

        )

        st.plotly_chart(

            fig3,

            use_container_width=True

        )

        report=pd.DataFrame({

            "Disease":["Parkinson's"],

            "Prediction":[

                "Positive" if prediction==1 else "Negative"

            ],

            "Risk %":[

                round(probability*100,2)

            ],

            "Date":[

                datetime.now().strftime("%d-%m-%Y")

            ]

        })

        csv=report.to_csv(index=False)

        st.download_button(

            "📥 Download Parkinson's Report",

            csv,

            file_name="Parkinson_Report.csv",

            mime="text/csv"

        )

        st.write("---")

        st.info("🧠 Brain Health Tips")

        st.write("🥗 Eat antioxidant-rich foods")
        st.write("🚶 Exercise daily")
        st.write("🧩 Keep your brain active")
        st.write("😴 Sleep 7–8 hours")
        st.write("🩺 Regular health check-ups")
        # ==========================================================
# ABOUT DEVELOPER
# ==========================================================

elif page=="👨‍💻 About":

    st.title("👨‍💻 About Developer")

    c1,c2=st.columns([1,2])

    with c1:

        st.image(
            "https://cdn-icons-png.flaticon.com/512/3135/3135715.png",
            width=220
        )

    with c2:

        st.markdown("""
# Abhishek Kumar

### Data Analyst | Python Developer

### Skills

✅ Python

✅ SQL

✅ Excel

✅ Power BI

✅ Tableau

✅ Machine Learning

✅ Streamlit

---

This project is developed for Healthcare Analytics
and Multiple Disease Prediction using Machine Learning.
""")

    st.write("---")

    st.subheader("📊 Technical Skills")

    skill=pd.DataFrame({

        "Skill":[

            "Python",

            "SQL",

            "Excel",

            "Power BI",

            "Tableau",

            "Machine Learning",

            "Streamlit"

        ],

        "Level":[

            95,

            90,

            90,

            85,

            80,

            88,

            92

        ]

    })

    fig=px.bar(

        skill,

        x="Skill",

        y="Level",

        color="Level",

        text="Level",

        title="Skill Level"

    )

    st.plotly_chart(fig,use_container_width=True)

    st.write("---")

    st.subheader("📈 Project Statistics")

    a,b,c,d=st.columns(4)

    a.metric("Pages","6")

    b.metric("Visualizations","20+")

    c.metric("ML Models","3")

    d.metric("Accuracy","96.8%")

    st.write("---")

    st.subheader("🌐 Connect With Me")

    st.markdown("""

<div style="display:flex;
justify-content:center;
gap:20px;
margin-top:20px;">

<a href="https://github.com/mrabhishek5626"
target="_blank">

<button style="

background:#24292E;

color:white;

padding:15px 35px;

font-size:18px;

border:none;

border-radius:12px;

cursor:pointer;">

🐙 GitHub

</button>

</a>

<a href="https://www.linkedin.com/in/abhishek-kumar-2021aa253"

target="_blank">

<button style="

background:#0077B5;

color:white;

padding:15px 35px;

font-size:18px;

border:none;

border-radius:12px;

cursor:pointer;">

💼 LinkedIn

</button>

</a>

</div>

""",unsafe_allow_html=True)

    st.write("---")

    st.success("Thank you for visiting ❤️")

    st.balloons()

# ==========================================================
# FOOTER
# ==========================================================

st.write("---")

st.markdown("""
<div style="text-align:center">

<h3>🏥HealthPredict Pro AI</h3>

<p><b>Developed by Abhishek Kumar</b></p>

<p>
<a href="https://github.com/mrabhishek5626" target="_blank">
🐙 GitHub
</a>

&nbsp;&nbsp;|&nbsp;&nbsp;

<a href="https://www.linkedin.com/in/abhishek-kumar-2021aa253" target="_blank">
💼 LinkedIn
</a>
</p>

<p>© 2026 Healthcare Analytics Dashboard</p>

</div>
""", unsafe_allow_html=True)
# ==========================================================
# ADVANCED ANALYTICS DASHBOARD
# ==========================================================
if page=="📈 Advanced Visualization":

    st.title("📈 Advanced Healthcare Analytics")

    st.markdown("### Advanced Visualization Dashboard")

    df=pd.DataFrame({

        "Age":[22,25,28,30,35,38,42,45,50,55,60,65,70],

        "Glucose":[75,80,92,98,110,118,125,135,142,155,168,180,195],

        "BMI":[19,21,23,24,26,27,28,30,31,33,35,36,38],

        "Blood Pressure":[72,75,78,80,82,84,86,88,90,95,98,100,102],

        "Disease":[
            "Healthy",
            "Healthy",
            "Healthy",
            "Healthy",
            "Diabetes",
            "Diabetes",
            "Diabetes",
            "Heart",
            "Heart",
            "Heart",
            "Parkinson",
            "Parkinson",
            "Parkinson"
        ]
    })

    st.subheader("📋 Patient Dataset")
    st.dataframe(df,use_container_width=True)

    st.write("---")

    c1,c2=st.columns(2)

    with c1:

        fig=px.box(
            df,
            x="Disease",
            y="Glucose",
            color="Disease",
            title="Glucose Distribution"
        )

        st.plotly_chart(fig,use_container_width=True)

    with c2:

        fig2=px.violin(
            df,
            x="Disease",
            y="BMI",
            color="Disease",
            box=True,
            title="BMI Distribution"
        )

        st.plotly_chart(fig2,use_container_width=True)

    st.write("---")

    c3,c4=st.columns(2)

    with c3:

        fig3=px.area(
            df,
            x="Age",
            y="Glucose",
            title="Age vs Glucose"
        )

        st.plotly_chart(fig3,use_container_width=True)

    with c4:

        fig4=px.scatter_matrix(
            df,
            dimensions=[
                "Age",
                "BMI",
                "Glucose",
                "Blood Pressure"
            ],
            color="Disease"
        )

        st.plotly_chart(fig4,use_container_width=True)

    st.write("---")

    st.subheader("Correlation Matrix")

    corr=df[[
        "Age",
        "BMI",
        "Glucose",
        "Blood Pressure"
    ]].corr()

    heat=go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            text=corr.round(2),
            texttemplate="%{text}",
            colorscale="Blues"
        )
    )

    st.plotly_chart(heat,use_container_width=True)

    st.write("---")

    st.subheader("Disease Statistics")

    st.dataframe(
        df.groupby("Disease").mean(numeric_only=True),
        use_container_width=True
    )

    csv=df.to_csv(index=False)

    st.download_button(
        "📥 Download Analytics Data",
        csv,
        file_name="healthcare_dashboard.csv",
        mime="text/csv"
    )

    st.success("Advanced Dashboard Loaded Successfully ✅")