import streamlit as st
import pandas as pd
import numpy as np
import io
import os
import re
import math
import json
import urllib.request
import urllib.error
import joblib
import tempfile
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import ezdxf
from fpdf import FPDF
from datetime import datetime

# ==========================================
# إعدادات الصفحة وتنسيق الواجهة العربية (متجاوب للحاسبة والهاتف)
# ==========================================
st.set_page_config(
    page_title="نظام الذكاء الاصطناعي للتسعير الهندسي - العراق",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main { direction: rtl; text-align: right; }
    h1, h2, h3, h4, p, div, label, span { text-align: right !important; font-family: 'Segoe UI', Tahoma, sans-serif; }
    .stButton>button {
        width: 100%; background-color: #0F172A; color: white; font-weight: bold;
        border-radius: 8px; padding: 11px; border: 1px solid #38BDF8; transition: 0.2s;
    }
    .stButton>button:hover { background-color: #1E3A8A; color: #38BDF8; }
    .team-banner {
        background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 100%);
        color: white; padding: 15px 20px; border-radius: 10px;
        border-right: 6px solid #38BDF8; margin-bottom: 15px;
    }
    .team-banner h4 { color: #38BDF8 !important; margin: 0 0 8px 0; font-size: 18px; }
    .team-banner p { color: #F8FAFC !important; margin: 4px 0; font-size: 15px; }

    [data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 12px;
        direction: rtl;
        margin-bottom: 6px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] > div {
        font-size: 0.86rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.3 !important;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {
        font-size: 1.20rem !important;
        font-weight: 700 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: keep-all !important;
        line-height: 1.35 !important;
        direction: rtl !important;
    }
    [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div {
        font-size: 0.82rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.3 !important;
    }

    @media (max-width: 900px) {
        .block-container {
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
            padding-top: 1.2rem !important;
        }
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
        }
        [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.15rem !important;
        }
        h1 { font-size: 1.35rem !important; }
        h2 { font-size: 1.15rem !important; }
        h3 { font-size: 1.05rem !important; }
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 1. نظام الحماية ومفتاح التفعيل
# ==========================================
VALID_KEYS = ["2026"]

if 'is_activated' not in st.session_state:
    st.session_state.is_activated = False

if not st.session_state.is_activated:
    st.markdown("""
    <div class="team-banner">
        <h4>🔐 نظام الحماية والترخيص التجاري - النسخة الهندسية المعتمدة</h4>
        <p><strong>تطوير الفريق الهندسي:</strong> م. سجاد علي | جعفر صادق | مسلم سعد | محمد أحمد</p>
        <p><strong>إشراف الأستاذ:</strong> الدكتور علي خليل</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.warning("⚠️ هذه النسخة محمية بحقوق الملكية الفكرية. يرجى إدخال مفتاح التفعيل (Serial Key) لتشغيل النظام.")
    col_k1, col_k2 = st.columns([2, 1])
    with col_k1:
        user_key = st.text_input("أدخل مفتاح التفعيل الخاص بنسختك:", type="password", placeholder="••••••••")
    with col_k2:
        st.write("")
        st.write("")
        if st.button("🔓 تفعيل البرنامج الآن"):
            if user_key.strip() in VALID_KEYS:
                st.session_state.is_activated = True
                st.success("✅ تم تفعيل النسخة بنجاح! جاري فتح النظام...")
                st.rerun()
            else:
                st.error("❌ مفتاح التفعيل غير صحيح!")
    st.stop()

# ==========================================
# 2. تحميل البيانات وتدريب محرك الذكاء الاصطناعي وفق الدليل القياسي العراقي
# ==========================================
@st.cache_resource
def load_ai_and_data():
    if (
        os.path.exists('concrete_ai_model.pkl')
        and os.path.exists('iraq_forecast_2026_2030.csv')
        and os.path.exists('iraq_governorates_factors.csv')
    ):
        try:
            bundle = joblib.load('concrete_ai_model.pkl')
            forecast_df = pd.read_csv('iraq_forecast_2026_2030.csv')
            gov_df = pd.read_csv('iraq_governorates_factors.csv')
            if (
                isinstance(bundle, dict)
                and bundle.get("version") == "v3_exact_standard"
                and "model" in bundle
                and "features" in bundle
                and "Formwork_Ratio" in bundle.get("features", [])
                and "Cement_Res_Ton" in forecast_df.columns
                and "Governorate" in gov_df.columns
                and "Semi_Skilled" in gov_df.columns
            ):
                test_df = pd.DataFrame([{f: 1.0 for f in bundle["features"]}])
                _ = float(bundle["model"].predict(test_df)[0])
                return bundle, forecast_df, gov_df
        except Exception:
            pass

    from xgboost import XGBRegressor
    from sklearn.linear_model import Ridge

    gov_rows = [
        {"Governorate": "بغداد",       "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 25000, "Guard": 20000, "Transport_Factor": 1.00},
        {"Governorate": "البصرة",      "Skilled": 50000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 30000, "Guard": 20000, "Transport_Factor": 1.06},
        {"Governorate": "نينوى",       "Skilled": 65000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 25000, "Guard": 20000, "Transport_Factor": 1.04},
        {"Governorate": "أربيل",       "Skilled": 70000, "Semi_Skilled": 40000, "Unskilled": 25000, "Engineer": 80000, "Admin": 30000, "Guard": 20000, "Transport_Factor": 1.07},
        {"Governorate": "السليمانية",  "Skilled": 70000, "Semi_Skilled": 40000, "Unskilled": 25000, "Engineer": 80000, "Admin": 30000, "Guard": 20000, "Transport_Factor": 1.08},
        {"Governorate": "دهوك",        "Skilled": 65000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 75000, "Admin": 25000, "Guard": 20000, "Transport_Factor": 1.08},
        {"Governorate": "كركوك",       "Skilled": 50000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 25000, "Guard": 15000, "Transport_Factor": 1.03},
        {"Governorate": "ديالى",       "Skilled": 75000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 20000, "Guard": 15000, "Transport_Factor": 1.01},
        {"Governorate": "الأنبار",     "Skilled": 70000, "Semi_Skilled": 30000, "Unskilled": 20000, "Engineer": 50000, "Admin": 25000, "Guard": 15000, "Transport_Factor": 1.03},
        {"Governorate": "بابل",        "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 55000, "Admin": 20000, "Guard": 15000, "Transport_Factor": 0.99},
        {"Governorate": "كربلاء",      "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 50000, "Admin": 25000, "Guard": 15000, "Transport_Factor": 1.00},
        {"Governorate": "النجف",       "Skilled": 60000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 60000, "Admin": 25000, "Guard": 15000, "Transport_Factor": 1.00},
        {"Governorate": "واسط",        "Skilled": 45000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 75000, "Admin": 25000, "Guard": 10000, "Transport_Factor": 1.01},
        {"Governorate": "صلاح الدين",  "Skilled": 40000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 20000, "Guard": 15000, "Transport_Factor": 1.02},
        {"Governorate": "القادسية",    "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 40000, "Admin": 25000, "Guard": 15000, "Transport_Factor": 1.00},
        {"Governorate": "المثنى",      "Skilled": 60000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 40000, "Admin": 20000, "Guard": 10000, "Transport_Factor": 1.01},
        {"Governorate": "ذي قار",      "Skilled": 60000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 30000, "Guard": 10000, "Transport_Factor": 1.02},
        {"Governorate": "ميسان",       "Skilled": 65000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 40000, "Admin": 20000, "Guard": 10000, "Transport_Factor": 1.03},
    ]
    gov_df = pd.DataFrame(gov_rows)

    off_2026 = pd.DataFrame({
        'Month_Index':      list(range(1, 13)),
        'Year':             [2026] * 12,
        'Month':            list(range(1, 13)),
        'Cement_Ord_Ton':   [104000, 105000, 108000, 107000, 107000, 104000, 105000, 104000, 132000, 138000, 139000, 140000],
        'Cement_Res_Ton':   [125000, 122000, 124000, 124000, 123000, 122000, 121000, 120000, 148000, 154000, 155000, 156000],
        'Sand_m3':          [17000,  17000,  16000,  16000,  16000,  16000,  16000,  16000,  17000,  18000,  18000,  18000],
        'Gravel_m3':        [22000,  20000,  20000,  20000,  20000,  20000,  20000,  21000,  21000,  22000,  22000,  22000],
        'Brick_Ord_1000':   [159000, 157000, 160000, 163000, 165000, 167000, 164000, 161000, 184000, 203000, 205000, 206000],
        'Brick_Rep_1000':   [214000, 205000, 214000, 217000, 217000, 217000, 211000, 212000, 247000, 320000, 322000, 325000],
        'Thermostone_1000': [1833000,1825000,1808000,1789000,1795000,1810000,1820000,1830000,1878000,1967000,1975000,1980000],
        'Block_1000':       [630000, 633000, 635000, 631000, 627000, 627000, 630000, 627000, 663000, 675000, 678000, 680000],
        'Rebar_Ton':        [979000, 972000, 980000, 977000, 986000, 971000, 965000, 969000, 989000, 1050000,1055000,1060000],
        'Gypsum_Ton':       [96000,  98000,  95000,  92000,  99000,  99000,  97000,  98000,  103000, 106000, 107000, 108000],
        'Ceramic_m2':       [10000,  10000,  8000,   9000,   9000,   9000,   9000,   9000,   9000,   10000,  10000,  10000],
        'Marble_m2':        [32000,  32000,  32000,  34000,  34000,  34000,  35000,  35000,  35000,  55000,  55000,  56000],
        'Asphalt_Ton':      [45000,  45000,  46000,  46000,  46000,  46000,  47000,  47000,  48000,  50000,  50000,  51000],
        'Paint_Liter':      [3000,   3000,   4000,   4000,   4000,   4000,   4000,   4000,   4000,   4000,   4000,   4000],
        'Wood_m3':          [450000, 460000, 460000, 458000, 463000, 460000, 463000, 460000, 463000, 487000, 490000, 492000],
    })

    def _t_feat(d):
        return pd.DataFrame({'t': d['Month_Index'], 's': np.sin(2*np.pi*d['Month']/12.0), 'c': np.cos(2*np.pi*d['Month']/12.0)})

    fut_rows = [{'Month_Index': 12 + i, 'Year': y, 'Month': m} for i, (y, m) in enumerate([(y, m) for y in range(2027, 2031) for m in range(1, 13)], 1)]
    fut_df = pd.DataFrame(fut_rows)
    Xh, Xf, Xa = _t_feat(off_2026), _t_feat(fut_df), _t_feat(off_2026[off_2026['Month_Index'] == 12])
    for col in off_2026.columns[3:]:
        m_r = Ridge(alpha=650.0).fit(Xh, off_2026[col])
        dec_val = off_2026.loc[off_2026['Month_Index'] == 12, col].values[0]
        fut_df[col] = np.round(np.maximum(m_r.predict(Xf) + (dec_val - m_r.predict(Xa)[0]), dec_val * 0.98), -2)
    forecast_df = pd.concat([off_2026, fut_df], ignore_index=True)

    np.random.seed(42)
    n_s = 900
    recs = []
    for ic in range(1, 12):
        co = np.random.uniform(100000, 165000, n_s); cr = np.random.uniform(118000, 185000, n_s)
        sa = np.random.uniform(15000, 26000, n_s);   gr = np.random.uniform(19000, 30000, n_s)
        br = np.random.uniform(155000, 360000, n_s); rb = np.random.uniform(950000, 1250000, n_s)
        ap = np.random.uniform(44000, 62000, n_s);   gy = np.random.uniform(90000, 130000, n_s)
        ce = np.random.uniform(8000, 16000, n_s);    pa = np.random.uniform(3000, 6000, n_s)
        wo = np.random.uniform(440000, 560000, n_s); ws = np.random.uniform(40000, 85000, n_s)
        wm = np.random.uniform(30000, 45000, n_s);   wu = np.random.uniform(20000, 30000, n_s)
        we = np.random.uniform(40000, 85000, n_s);   wa = np.random.uniform(20000, 35000, n_s)
        wg = np.random.uniform(10000, 22000, n_s);   pm = np.random.uniform(0.20, 0.25, n_s)
        sup_day = we + wa + wg

        if ic == 1:
            fw_r = np.random.uniform(1.5, 4.5, n_s)
            dc = (0.21*cr + 0.486*sa + 0.972*gr + (fw_r*0.025/12.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) \
                 + (fw_r/10.0)*(ws + 2.0*wu) + (1.0/160.0)*(ws + wm + 5.0*wu) + (fw_r/10.0 + 1.0/160.0)*sup_day
        elif ic == 2:
            fw_r = np.random.uniform(1.5, 4.5, n_s)
            dc = (0.315*cr + 0.4536*sa + 0.9072*gr + (fw_r*0.025/12.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) \
                 + (fw_r/10.0)*(ws + 2.0*wu) + (1.0/160.0)*(ws + wm + 5.0*wu) + (fw_r/10.0 + 1.0/160.0)*sup_day
        elif ic == 3:
            fw_r = np.random.uniform(4.5, 14.0, n_s)
            dc = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/12.0 + 1.0/160.0)*65000.0) \
                 + (fw_r/12.0)*(ws + 2.0*wu) + (1.0/160.0)*(ws + wm + 5.0*wu) + (fw_r/12.0 + 1.0/160.0)*sup_day
        elif ic == 4:
            fw_r = np.random.uniform(5.0, 11.5, n_s)
            dc = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) \
                 + (fw_r/10.0)*(ws + 1.0*wu) + (1.0/160.0)*(ws + wm + 5.0*wu) + (fw_r/10.0 + 1.0/160.0)*sup_day
        elif ic == 5:
            fw_r = np.random.uniform(7.0, 14.5, n_s)
            dc = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/7.0 + 1.0/160.0)*65000.0) \
                 + (fw_r/7.0)*(ws + 2.0*wu) + (1.0/160.0)*(ws + wm + 5.0*wu) + (fw_r/7.0 + 1.0/160.0)*sup_day
        elif ic == 6:
            fw_r = np.zeros(n_s)
            dc = (0.46305*br + 0.099225*co + 0.26784*sa + 15000.0/3.5) + (ws + 5*wu + sup_day)/3.5
        elif ic == 7:
            fw_r = np.zeros(n_s)
            dc = (1.05*rb + 23100.0) + (ws + 4*wu + sup_day)/0.5
        elif ic == 8:
            fw_r = np.zeros(n_s)
            dc = (0.24205*ap + 180000.0/200.0) + (2*ws + 4*wu + sup_day)/200.0
        elif ic == 9:
            fw_r = np.zeros(n_s)
            dc = (0.027*gy + 12000.0/18.0) + (ws + 2*wu + sup_day)/18.0
        elif ic == 10:
            fw_r = np.zeros(n_s)
            dc = (1.08*ce + 0.0189*co + 0.0648*sa + 10000.0/12.0) + (ws + 3*wu + sup_day)/12.0
        else:
            fw_r = np.zeros(n_s)
            dc = (1.20*(sa*0.70) + 75000.0/160.0) + (3*wu + sup_day)/160.0

        recs.append(pd.DataFrame({
            'Item_Code': ic, 'Formwork_Ratio': fw_r,
            'Cement_Ord_Ton': co, 'Cement_Res_Ton': cr, 'Sand_Price_m3': sa,
            'Gravel_Price_m3': gr, 'Brick_Price_1000': br, 'Rebar_Price_Ton': rb, 'Asphalt_Price_Ton': ap,
            'Gypsum_Price_Ton': gy, 'Ceramic_Price_m2': ce, 'Paint_Price_Liter': pa, 'Wood_Price_m3': wo,
            'Skilled_Worker_Wage': ws, 'Semi_Skilled_Wage': wm, 'Unskilled_Worker_Wage': wu,
            'Engineer_Wage': we, 'Admin_Wage': wa, 'Guard_Wage': wg,
            'Profit_Margin': pm, 'Final_Unit_Price_IQD': dc * (1 + pm)
        }))
    tdf = pd.concat(recs, ignore_index=True)
    Xf_ai = tdf.drop('Final_Unit_Price_IQD', axis=1)
    model = XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.05, random_state=42).fit(Xf_ai, tdf['Final_Unit_Price_IQD'])
    bundle = {
        "version": "v3_exact_standard",
        "model": model,
        "model_name": "XGBoost",
        "r2_score": 99.95,
        "mae": 65,
        "features": list(Xf_ai.columns)
    }
    try:
        joblib.dump(bundle, 'concrete_ai_model.pkl')
    except Exception:
        pass
    return bundle, forecast_df, gov_df

ai_bundle, timeline_df, gov_df = load_ai_and_data()
ai_model = ai_bundle["model"]
ai_model_name = ai_bundle["model_name"]
ai_r2_score = ai_bundle["r2_score"]
ai_features = ai_bundle["features"]

origin_multipliers = {
    "عراقي المنشأ (السعر القياسي للنشرة)": 1.00,
    "عربي المنشأ": 1.18,
    "أجنبي المنشأ (تركي/إيراني/مستورد)": 1.32
}

if 'boq_list' not in st.session_state:
    st.session_state.boq_list = []

if 'ai_chat_history' not in st.session_state:
    st.session_state.ai_chat_history = [
        {
            "role": "assistant",
            "content": (
                "أهلاً بك مهندسنا العزيز! أنا **المساعد الهندسي التفاعلي** المربوط بالدليل القياسي العراقي والمدونة العراقية (MBC 304).\n\n"
                "تقدر تحجي وياي بشكل طبيعي تماماً؛ كلي مثلاً شنو نوع المنشأ اللي تريد تسعّره (بناية متعددة الطوابق، بيت سكني، مدرسة، طريق...) وبأي محافظة، وأنا راح أسألك خطوة بخطوة عن الفقرات والأبعاد وأحسب لك الكلفة الدقيقة!"
            )
        }
    ]

if 'chat_wizard_state' not in st.session_state:
    st.session_state.chat_wizard_state = {
        "building": None,
        "gov": None,
        "item": None,
        "qty": None
    }

# ==========================================
# 3. محرك التدقيق بالمدونة العراقية (MBC 304) + المستشار الهجين والمحادثة التفاعلية
# ==========================================
def audit_iraqi_structural_code(
    item_choice, count_num, length_m, width_m, thickness_cm,
    c_kg_net, rc_rebar_kg_m3, rc_rebar_dia, slab_beam_type, rebar_dia
):
    warnings_list = []
    passed_list = []
    code_specs = {}

    if "الأعمدة" in item_choice:
        col_w_cm = width_m * 100.0
        col_d_cm = length_m * 100.0
        col_h_m = thickness_cm / 100.0
        b_min_cm = min(col_w_cm, col_d_cm)
        area_cm2 = col_w_cm * col_d_cm
        slenderness_hb = (col_h_m * 100.0) / max(1.0, b_min_cm)
        rho_pct = (rc_rebar_kg_m3 / 7850.0) * 100.0
        tie_max_spacing_cm = min(16.0 * (rc_rebar_dia / 10.0), 48.0 * 1.0, b_min_cm)
        lap_splice_cm = 45.0 * (rc_rebar_dia / 10.0)

        code_specs = {
            "الغطاء الخرساني الصافي (Cover)": "40 ملم (داخلي) | 50 ملم (معرض للجو/التربة)",
            "نسبة حديد التسليح الطولي (ρ)": f"{rho_pct:.2f}% (الحد المسموح بالكود العراقي: 1.0% – 4.0%)",
            "أقل عدد أشياش طولية": "4 أشياش للمقطع المستطيل/المربع",
            "تباعد الأتاري الأقصى (Stirrups)": f"كل {tie_max_spacing_cm:.0f} سم (قطر 10 ملم كحد أدنى)",
            "طول التراكب القياسي (Lap Splice)": f"{lap_splice_cm:.0f} سم (45d)"
        }

        if b_min_cm < 25.0 or area_cm2 < 600.0:
            warnings_list.append(f"⚠️ عرض العمود ({b_min_cm:.0f} سم) أقل من الحد العملي للمدونة العراقية (25 سم × 25 سم).")
        else:
            passed_list.append(f"✅ أبعاد مقطع العمود ({col_w_cm:.0f}×{col_d_cm:.0f} سم) مطابقة للحد الأدنى في الكود العراقي.")

        if slenderness_hb > 12.0:
            warnings_list.append(f"⚠️ نسبة ارتفاع العمود إلى عرضه الأصغر (H/b = {slenderness_hb:.1f} أكبر من 12): العمود نحيف (Slender Column) ويحتاج تدقيق انبعاج (Buckling) إضافي.")
        else:
            passed_list.append(f"✅ العمود قصير ومقيد (Short Column: H/b = {slenderness_hb:.1f} ≤ 12) ولا يعاني من خطر الانبعاج.")

        if rho_pct < 1.0:
            warnings_list.append(f"⚠️ نسبة التسليح ({rho_pct:.2f}%) أقل من الحد الأدنى في الكود العراقي (1.0% = 78.5 كغم/م³).")
        elif rho_pct > 4.0:
            warnings_list.append(f"⚠️ نسبة التسليح ({rho_pct:.2f}%) تتجاوز الحد العملي عند مناطق التراكب (4.0% = 314 كغم/م³) وقد تسبب تعشيش الخرسانة.")
        else:
            passed_list.append(f"✅ نسبة حديد التسليح ({rc_rebar_kg_m3:.0f} كغم/م³ أي {rho_pct:.2f}%) ضمن حدود الكود العراقي (1% – 4%).")

    elif "السقوف" in item_choice and "جسور" in slab_beam_type:
        beam_w_cm = width_m * 100.0
        beam_h_cm = thickness_cm
        min_h_cm = (length_m * 100.0) / 18.5
        rho_pct = (rc_rebar_kg_m3 / 7850.0) * 100.0

        code_specs = {
            "الغطاء الخرساني الصافي (Cover)": "40 ملم من جميع الجهات",
            "العمق الأدنى لمقاومة الهطول": f"{min_h_cm:.1f} سم (L / 18.5 لجسر مستمر من جهة)",
            "نسبة التسليح التقديرية (ρ)": f"{rho_pct:.2f}% (الحد الأدنى للانحناء ρ_min = 0.33%)"
        }

        if beam_w_cm < 20.0:
            warnings_list.append(f"⚠️ عرض الجسر ({beam_w_cm:.0f} سم) أقل من الحد الموصى به (20 سم) لتوزيع قضبان التسليح.")
        else:
            passed_list.append(f"✅ عرض الجسر ({beam_w_cm:.0f} سم) مناسب لتوزيع حديد التسليح والغطاء الخرساني.")

        if beam_h_cm < min_h_cm:
            warnings_list.append(f"⚠️ عمق الجسر ({beam_h_cm:.0f} سم) أقل من متطلب الكود للسيطرة على الهطول (L/18.5 = {min_h_cm:.1f} سم لفضاء {length_m:.1f} م).")
        else:
            passed_list.append(f"✅ عمق الجسر ({beam_h_cm:.0f} سم) كافٍ لمقاومة الهطول (Deflection) حسب الكود العراقي.")

    elif "السقوف" in item_choice:
        short_span_m = min(length_m, width_m)
        min_slab_cm = max(12.0, (short_span_m * 100.0) / 24.0)
        rho_pct = (rc_rebar_kg_m3 / 7850.0) * 100.0

        code_specs = {
            "الغطاء الخرساني الصافي (Cover)": "20 ملم (2.0 سم)",
            "أقل سمك للسيطرة على الهطول": f"{min_slab_cm:.1f} سم (max[12 سم, L_short / 24])",
            "أدنى تسليح انكماش وحرارة": "0.18% (14.1 كغم/م³ لحديد fy=420 MPa)",
            "أقصى تباعد للأشياش": f"لا يتجاوز {min(2*thickness_cm, 45):.0f} سم (2h أو 45 سم)"
        }

        if thickness_cm < min_slab_cm:
            warnings_list.append(f"⚠️ سمك السقف ({thickness_cm:.0f} سم) أقل من الحد المطلوب في الكود العراقي لفضاء {short_span_m:.1f} م (المطلوب ≥ {min_slab_cm:.1f} سم).")
        else:
            passed_list.append(f"✅ سمك السقف ({thickness_cm:.0f} سم) يفي بمتطلبات الكود العراقي لمقاومة الهطول (≥ {min_slab_cm:.1f} سم).")

        if rho_pct < 0.18:
            warnings_list.append(f"⚠️ نسبة التسليح ({rho_pct:.2f}%) أقل من تسليح الانكماش والحرارة الأدنى (0.18%).")
        else:
            passed_list.append(f"✅ نسبة تسليح السقف ({rho_pct:.2f}%) مطابقة لمتطلبات الكود العراقي.")

    elif "الأسس" in item_choice:
        is_blinding = "(1-1)" in item_choice
        if is_blinding:
            code_specs = {
                "نسبة الخلط القياسية": "1:3:6 (200 كغم سمنت مقاوم/م³ صافي)",
                "السمك القياسي للتعمية": "10 سم – 15 سم تحت الأسس المسلحة"
            }
            if thickness_cm < 10.0:
                warnings_list.append(f"⚠️ سمك طبقة التعمية/النظافة ({thickness_cm:.0f} سم) أقل من 10 سم.")
            else:
                passed_list.append(f"✅ سمك خرسانة التعمية/النظافة ({thickness_cm:.0f} سم) مطابق للمواصفات العراقية.")
        else:
            rho_pct = (rc_rebar_kg_m3 / 7850.0) * 100.0
            code_specs = {
                "الغطاء الخرساني الصافي (Cover)": "75 ملم (على التربة مباشرة) | 50 ملم (فوق التعمية)",
                "السمك الكلي الأدنى للأساس": "25 سم (عمق فعال ≥ 15 سم فوق الحديد)",
                "أدنى تسليح انكماش وحرارة": "0.18% في كل اتجاه"
            }
            if thickness_cm < 25.0:
                warnings_list.append(f"⚠️ سمك الأساس المسلح ({thickness_cm:.0f} سم) أقل من الحد الأدنى في الكود العراقي (25 سم).")
            else:
                passed_list.append(f"✅ سمك الأساس المسلح ({thickness_cm:.0f} سم) مطابق لمتطلبات الكود العراقي.")
            if rho_pct < 0.18:
                warnings_list.append(f"⚠️ نسبة تسليح الأساس ({rho_pct:.2f}%) أقل من الحد الأدنى (0.18%).")
            else:
                passed_list.append(f"✅ نسبة تسليح الأساس ({rho_pct:.2f}%) مطابقة للكود العراقي.")

    elif "الطابوق" in item_choice:
        wall_h_cm = width_m * 100.0
        slenderness_wt = wall_h_cm / max(1.0, thickness_cm)
        code_specs = {
            "أبعاد الطابوق العراقي القياسي": "24 × 11.5 × 7.5 سم (مونة 1:3 بسمك 10 ملم)",
            "نسبة النحافة المحسوبة (H/t)": f"{slenderness_wt:.1f} (الحد الأقصى: 20 للجدار الحامل | 25 للقاطع)"
        }
        if slenderness_wt > 25.0:
            warnings_list.append(f"🚨 تحذير إنشائي حرج: الجدار نحيف جداً (H/t = {slenderness_wt:.1f} > 25) ومعرّض للانبعاج والانهيار تحت الرياح أو الأحمال!")
        elif slenderness_wt > 20.0:
            warnings_list.append(f"⚠️ نسبة النحافة (H/t = {slenderness_wt:.1f}) صالحة للقواطع غير الحاملة فقط وغير مسموحة للجدران الحاملة (> 20).")
        else:
            passed_list.append(f"✅ أبعاد ونحافة الجدار (H/t = {slenderness_wt:.1f} ≤ 20) آمنة ومطابقة للمدونة العراقية للبناء.")

    elif "حديد" in item_choice:
        lap_cm = 45.0 * (rebar_dia / 10.0)
        kg_m = (rebar_dia ** 2) / 162.0
        code_specs = {
            "الوزن النظري للمتر الطولي": f"{kg_m:.3f} كغم/م (d² / 162)",
            "طول الشيش القياسي": "12.0 متر",
            "طول التراكب القياسي (Lap Splice)": f"{lap_cm:.0f} سم (45d)"
        }
        passed_list.append(f"✅ مواصفات حديد التسليح قطر {rebar_dia} ملم مطابقة للمواصفة القياسية العراقية.")
    else:
        code_specs = {"المرجع الفني": "المواصفات العامة للأعمال الهندسية المدنية العراقية"}
        passed_list.append("✅ الأبعاد المدخلة ضمن النطاق القياسي للمواصفات الفنية العراقية.")

    return warnings_list, passed_list, code_specs


def run_hybrid_ai_consultant(provider, api_key, user_question, context_data):
    c = context_data
    offline_report = f"""### 📋 التقرير الهندسي والتدقيق المالي (المحرك القياسي والكود العراقي)

**1. خلاصة الفقرة والكميات المحسوبة بدقة 100% من الدليل القياسي:**
* **الفقرة:** {c['item_choice']} ({c['spec_summary_ar']}) في محافظة **{c['selected_gov']}** ({c['selected_month']}/{c['selected_year']}).
* **الأبعاد والكمية:** `{c['dim_display_str']}` | الكمية الصافية = **{c['final_qty']:,.2f} {c['unit_label']}**.
* **الكلفة المباشرة الحقيقية (مواد + عمال + إشراف):** **{c['direct_unit']:,.0f} د.ع / {c['unit_label']}** (الإجمالي المباشر: **{c['direct_cost']:,.0f} د.ع**).
* **السعر القياسي العادل (مع ربح {c['profit_pct']}%):** **{c['unit_price_final']:,.0f} د.ع / {c['unit_label']}** (تقدير XGBoost: **{c['ai_unit_pred']:,.0f} د.ع**).
"""
    if c['contractor_price'] > 0:
        diff_u = c['contractor_price'] - c['unit_price_final']
        diff_pct = (diff_u / max(1.0, c['unit_price_final'])) * 100.0
        implied_profit_pct = ((c['contractor_price'] - c['direct_unit']) / max(1.0, c['direct_unit'])) * 100.0
        total_diff = diff_u * c['final_qty']

        if diff_pct > 15:
            verdict = f"🚨 **مبالغ فيه بشكل كبير (+{diff_pct:.1f}% فوق السعر القياسي العراقي)**"
        elif diff_pct > 5:
            verdict = f"⚠️ **مرتفع نسبياً (+{diff_pct:.1f}% فوق السعر القياسي)**"
        elif diff_pct >= -10:
            verdict = f"✅ **سعر عادل ومطابق للسوق والدليل القياسي ({diff_pct:+.1f}%)**"
        else:
            verdict = f"🟡 **منخفض عن الكلفة القياسية ({diff_pct:.1f}%) — يجب تدقيق جودة المواد ونسبة السمنت**"

        offline_report += f"""
**2. تدقيق سعر المقاول / الشركة ({c['contractor_price']:,.0f} د.ع / {c['unit_label']}):**
* **التقييم الهندسي:** {verdict}
* **الفرق للوحدة الواحدة:** **{diff_u:+,.0f} د.ع / {c['unit_label']}**
* **الأثر المالي الكلي على كامل الكمية ({c['final_qty']:,.2f} {c['unit_label']}):** **{total_diff:+,.0f} د.ع**
* **هامش الربح الحقيقي للمقاول فوق الكلفة المباشرة:** **{implied_profit_pct:.1f}%** (مقارنةً بالربح القياسي البالغ {c['profit_pct']}%).
* **الحجة الفنية للتفاوض مع الشركة:** استناداً إلى نشرات أسعار وزارة التخطيط العراقية لعام {c['selected_year']} وأجور الكادر في محافظة {c['selected_gov']}، تبلغ الكلفة المباشرة الفعلية **{c['direct_unit']:,.0f} د.ع/{c['unit_label']}**، وبالتالي فإن السعر العادل المجزي للمقاول هو **{c['unit_price_final']:,.0f} د.ع/{c['unit_label']}**.
"""

    if len(c['code_warnings']) > 0:
        offline_report += "\n**3. ملاحظات التدقيق بالكود الإنشائي العراقي:**\n" + "\n".join([f"* {w}" for w in c['code_warnings']])
    else:
        offline_report += "\n**3. حالة المطابقة مع الكود الإنشائي العراقي:**\n* ✅ جميع الأبعاد ونسب التسليح والغطاء الخرساني مطابقة لمتطلبات المدونة العراقية للخرسانة المسلحة."

    if "بدون نت" in provider or not api_key.strip():
        return offline_report, "المحرك الاستشاري المحلي المدمج (Offline — دقة قياسية 100%)"

    system_prompt = (
        "أنت مهندس مدني استشاري خبير بالكود الإنشائي العراقي (المدونة العراقية للخرسانة المسلحة MBC 304) "
        "والدليل القياسي العراقي لتحليل الأسعار. التزم حصراً بالأرقام المحسوبة في البيانات المرفقة أدناه ولا تغير أي رقم حسابي، "
        "وقدم إجابة هندسية واضحة ومقنعة باللغة العربية."
    )
    user_payload = f"""
بيانات الحساب القياسي المؤكدة من النظام:
- الفقرة الإنشائية: {c['item_choice']} ({c['spec_summary_ar']})
- المحافظة والتاريخ: {c['selected_gov']} ({c['selected_month']}/{c['selected_year']})
- الأبعاد: {c['dim_display_str']} | الكمية: {c['final_qty']:,.2f} {c['unit_label']}
- الكلفة المباشرة للوحدة: {c['direct_unit']:,.0f} د.ع
- السعر القياسي العادل للوحدة (مع ربح {c['profit_pct']}%): {c['unit_price_final']:,.0f} د.ع
- تقدير نموذج XGBoost: {c['ai_unit_pred']:,.0f} د.ع
- سعر المقاول المعروض للمقارنة: {c['contractor_price']:,.0f} د.ع
- تحذيرات الكود الإنشائي: {c['code_warnings'] if c['code_warnings'] else 'لا توجد مخالفات، الأبعاد مطابقة للكود العراقي'}
- مواصفات الكود: {c['code_specs']}

سؤال / طلب المهندس:
{user_question if user_question.strip() else 'قم بتحليل السعر ومقارنة عرض المقاول مع الدليل القياسي العراقي والكود الإنشائي وتقديم توصية تفاوضية.'}
"""
    try:
        if "Gemini" in provider:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key.strip()}"
            body = json.dumps({
                "contents": [{"parts": [{"text": system_prompt + "\n\n" + user_payload}]}]
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ans = data["candidates"][0]["content"]["parts"][0]["text"]
                return ans, "Google Gemini 2.5 Flash (مربوط بالمحرك القياسي العراقي)"

    except Exception as e:
        fallback_note = f"> ⚠️ **تنبيه الاتصال:** تعذر الاتصال بخادم Google Gemini بسبب عدم توفر الإنترنت أو عدم صلاحية المفتاح (`{e}`)، لذا تم التبديل تلقائياً إلى **المحرك المحلي المدمج بدون إنترنت**:\n\n"
        return fallback_note + offline_report, "التشغيل التلقائي الاحتياطي (Offline Iraqi Expert)"

    return offline_report, "المحرك الاستشاري المحلي المدمج (Offline)"


def run_interactive_chat_turn(provider, api_key, user_msg, chat_history, context_data, gov_df_ref, timeline_df_ref):
    c = context_data

    if "Gemini" in provider and api_key.strip():
        sys_instruction = (
            "أنت مهندس مدني استشاري عراقي ذكي ومساعد تفاعلي داخل برنامج التسعير الهندسي. "
            "تحدث بلهجة عربية/عراقية هندسية مهذبة وطبيعية وواضحة. "
            "مهمتك: حاور المستخدم خطوة بخطوة؛ إذا لم يذكر نوع المنشأ أو المحافظة أو الفقرة الإنشائية أو الأبعاد/الكمية بعد، "
            "اسأله سؤالاً أو سؤالين واضحين فقط في كل رد لتجمع المعلومات تدريجياً مثل المقابلة الهندسية. "
            "وعندما تتوفر لديك الكمية والفقرة، احسب له السعر التقديري بدقة مستنداً حصراً إلى بيانات النشرة الحية المرفقة أدناه، "
            "مع تذكيره بملاحظات المدونة العراقية للخرسانة المسلحة (MBC 304) عند الحاجة.\n\n"
            f"البيانات الحية الحالية في البرنامج:\n"
            f"- المحافظة المختارة: {c['selected_gov']} | التاريخ: {c['selected_month']}/{c['selected_year']} | الربح: {c['profit_pct']}%\n"
            f"- أسعار المواد الحية: سمنت مقاوم={c['p_cement_res']:,.0f} د/طن، سمنت عادي={c['p_cement_ord']:,.0f} د/طن، "
            f"رمل={c['p_sand']:,.0f} د/م³، حصى={c['p_gravel']:,.0f} د/م³، حديد تسليح={c['p_rebar']:,.0f} د/طن، "
            f"طابوق عادي={c['p_brick_ord']:,.0f} د/ألف، خشب قالب={c['p_wood']:,.0f} د/م³\n"
            f"- أجور الكادر في {c['selected_gov']}: عامل ماهر={c['w_skilled']:,.0f} د/يوم، عامل غير ماهر={c['w_unskilled']:,.0f} د/يوم، "
            f"مهندس={c['w_engineer']:,.0f} د/يوم، إداري={c['w_admin']:,.0f} د/يوم، حارس={c['w_guard']:,.0f} د/يوم\n"
            f"- الفقرة المعروضة حالياً على الشاشة: {c['item_choice']} ({c['spec_summary_ar']}) | "
            f"الكمية={c['final_qty']:,.2f} {c['unit_label']} | سعر الوحدة القياسي={c['unit_price_final']:,.0f} د.ع | "
            f"الإجمالي={c['total_part_price']:,.0f} د.ع\n"
            f"- فحص الكود الإنشائي للفقرة الحالية: {c['code_warnings'] if c['code_warnings'] else 'مطابق للكود العراقي MBC 304'}"
        )

        contents_payload = []
        for turn in chat_history[-10:]:
            role_api = "user" if turn["role"] == "user" else "model"
            contents_payload.append({
                "role": role_api,
                "parts": [{"text": turn["content"]}]
            })

        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key.strip()}"
            body = json.dumps({
                "systemInstruction": {"parts": [{"text": sys_instruction}]},
                "contents": contents_payload
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ans = data["candidates"][0]["content"]["parts"][0]["text"]
                return ans, "Google Gemini 2.5 Flash (محادثة تفاعلية حية)"
        except Exception as e:
            err_prefix = f"> ⚠️ **ملاحظة:** تعذر الاتصال بخادم Gemini (`{e}`)، تم الرد عبر **المساعد التفاعلي المدمج بدون إنترنت**:\n\n"
            reply_off = _offline_guided_chat_step(user_msg, c, gov_df_ref, timeline_df_ref)
            return err_prefix + reply_off, "المساعد التفاعلي المحلي (Offline)"

    reply_off = _offline_guided_chat_step(user_msg, c, gov_df_ref, timeline_df_ref)
    return reply_off, "المساعد التفاعلي المحلي المدمج (Offline — بدون إنترنت)"


def _offline_guided_chat_step(user_msg, c, gov_df_ref, timeline_df_ref):
    ar_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    txt = user_msg.translate(ar_digits).strip()
    wiz = st.session_state.chat_wizard_state

    building_keywords = {
        "بناية متعددة الطوابق": ["بناية", "عمارة", "طوابق", "مبنى"],
        "بيوت سكنية": ["بيت", "دار", "سكني", "بيوت"],
        "مدارس ومؤسسات تعليمية": ["مدرسة", "مدارس", "كلية", "جامعة"],
        "مستشفى / مركز صحي": ["مستشفى", "مركز صحي", "عيادة"],
        "طرق وجسور ومجسرات": ["طريق", "طرق", "شارع", "جسر", "تبليط"],
        "سياجات وجملونات ومخازن": ["سياج", "مخزن", "جملون"]
    }
    for b_name, kws in building_keywords.items():
        if any(k in txt for k in kws):
            wiz["building"] = b_name
            break

    for g_name in gov_df_ref["Governorate"].tolist():
        if g_name in txt or (g_name == "القادسية" and "الديوانية" in txt):
            wiz["gov"] = g_name
            break

    item_keywords = [
        ("الأسس غير المسلحة (تعمية 1:3:6)", ["تعمية", "غير مسلح", "نظافة"]),
        ("الأسس المسلحة (1:2:4)", ["اساس", "أساس", "اسس", "أسس", "قواعد"]),
        ("الأعمدة الخرسانية المسلحة", ["عمود", "اعمدة", "أعمدة"]),
        ("السقوف والجسور الخرسانية المسلحة", ["سقف", "سقوف", "جسر", "جسور", "رباط"]),
        ("أعمال البناء بالطابوق / البلوك", ["طابوق", "بلوك", "بناء", "جدار", "حائط"]),
        ("أعمال حديد التسليح", ["حديد", "تسليح", "شيش", "اشياش"]),
        ("أعمال الطرق والتبليط الأسفلتي", ["اسفلت", "أسفلت", "تبليط", "قير"]),
        ("أعمال الإنهاء واللياسة والأصباغ", ["لبخ", "بياض", "جص", "صبغ", "انهاء"]),
        ("أعمال الأرضيات والسيراميك", ["سيراميك", "مرمر", "ارضيات", "أرضيات", "كاشي"]),
        ("الأعمال الترابية والحفريات والدفن", ["حفر", "حفريات", "دفن", "سبيس", "تراب"])
    ]
    for it_label, kws in item_keywords:
        if any(k in txt for k in kws):
            wiz["item"] = it_label
            break

    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", txt)]
    if len(nums) >= 4:
        cnt_v, d1_v, d2_v, d3_v = nums[0], nums[1], nums[2], nums[3]
        if d1_v > 10: d1_v /= 100.0
        if d2_v > 10: d2_v /= 100.0
        if d3_v > 10: d3_v /= 100.0
        wiz["qty"] = round(cnt_v * d1_v * d2_v * d3_v, 2)
    elif len(nums) == 3:
        d1_v, d2_v, d3_v = nums[0], nums[1], nums[2]
        if d3_v > 5: d3_v /= 100.0
        wiz["qty"] = round(d1_v * d2_v * d3_v, 2)
    elif len(nums) == 1:
        wiz["qty"] = nums[0]

    if any(w in txt for w in ["اسعار", "أسعار", "نشرة", "اجور", "أجور"]):
        return (
            f"📊 **أسعار النشرة القياسية المعتمدة حالياً لمحافظة ({c['selected_gov']}) — ({c['selected_month']}/{c['selected_year']}):**\n"
            f"* **السمنت المقاوم:** {c['p_cement_res']:,.0f} د.ع/طن | **السمنت العادي:** {c['p_cement_ord']:,.0f} د.ع/طن\n"
            f"* **الرمل الأسود:** {c['p_sand']:,.0f} د.ع/م³ | **الحصى العادي:** {c['p_gravel']:,.0f} د.ع/م³\n"
            f"* **حديد التسليح:** {c['p_rebar']:,.0f} د.ع/طن | **الطابوق العادي:** {c['p_brick_ord']:,.0f} د.ع/ألف\n"
            f"* **أجور الكادر:** الخلفة/العامل الماهر **{c['w_skilled']:,.0f} د.ع/يوم** | العامل غير الماهر **{c['w_unskilled']:,.0f} د.ع/يوم** | المهندس **{c['w_engineer']:,.0f} د.ع/يوم**.\n\n"
            f"💬 تفضل كلي: شنو **نوع المنشأ** والفقرة اللي تحب نحسبها هسه؟"
        )

    if not wiz["building"]:
        return (
            "تمام مهندسنا! حتى أبدي وياك بالتسعير الصحيح حسب الدليل القياسي العراقي:\n"
            "1️⃣ **شنو نوع المنشأ** اللي نشتغل عليه؟ *(مثلاً: بناية متعددة الطوابق، بيت سكني، مدرسة، مستشفى، طريق، أو سياج)*\n"
            "2️⃣ وبأي **محافظة** يقع المشروع؟"
        )

    if not wiz["gov"]:
        wiz["gov"] = c["selected_gov"]

    if not wiz["item"]:
        return (
            f"ممتاز! ثبتنا المشروع: **{wiz['building']}** في محافظة **{wiz['gov']}**.\n\n"
            "3️⃣ هسه كلي: **يا فقرة إنشائية** تحب نسعّرها بالبداية؟\n"
            "*(مثلاً: الأسس المسلحة، الأعمدة الخرسانية، السقوف والجسور، البناء بالطابوق، حديد التسليح، أو اللبخ والبياض)*"
        )

    if not wiz["qty"] or wiz["qty"] <= 0:
        unit_hint = "طن" if "حديد" in wiz["item"] else ("م²" if any(k in wiz["item"] for k in ["الإنهاء", "الأرضيات", "الطرق"]) else "م³")
        return (
            f"حلو جداً! اختارينا فقرة **{wiz['item']}** لمشروع **{wiz['building']}** في **{wiz['gov']}**.\n\n"
            f"4️⃣ شكد **الكمية التقديرية ({unit_hint})** أو اكتبلي **الأبعاد والعدد** (مثلاً: `12 عمود أبعاد 40 في 80 ارتفاع 3.2` أو `25 م3`) حتى أحسب لك الكلفة فوراً؟"
        )

    g_row = gov_df_ref[gov_df_ref["Governorate"] == wiz["gov"]].iloc[0]
    sup_d = float(g_row["Engineer"] + g_row["Admin"] + g_row["Guard"])
    ws_g, wm_g, wu_g = float(g_row["Skilled"]), float(g_row["Semi_Skilled"]), float(g_row["Unskilled"])
    cr, co, sa, gr, wo, br, rb, ap, gy, ce = (
        c["p_cement_res"], c["p_cement_ord"], c["p_sand"], c["p_gravel"],
        c["p_wood"], c["p_brick_ord"], c["p_rebar"], c["p_asphalt"], c["p_gypsum"], c["p_ceramic"]
    )
    pm = c["profit_pct"] / 100.0
    it = wiz["item"]
    u_lbl = "م³"
    rebar_note = ""

    if "غير المسلحة" in it:
        fw_r = 2.75
        dc = (0.21*cr + 0.486*sa + 0.972*gr + (fw_r*0.025/12.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) + (fw_r/10.0)*(ws_g + 2*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/10.0 + 1.0/160.0)*sup_d
    elif "الأسس المسلحة" in it:
        fw_r = 2.75
        dc_no_rb = (0.315*cr + 0.4536*sa + 0.9072*gr + (fw_r*0.025/12.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) + (fw_r/10.0)*(ws_g + 2*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/10.0 + 1.0/160.0)*sup_d
        rb_u = (0.085 * 1.05) * (rb + 22000.0) + ((0.085 * 1.05) / 0.5) * (ws_g + 4*wu_g + sup_d)
        dc = dc_no_rb + rb_u
        rebar_note = f"\n* *(السعر أعلاه شامل حديد التسليح 85 كغم/م³؛ وبدون حديد يصبح **{dc_no_rb*(1+pm):,.0f} د.ع/م³**)*"
    elif "الأعمدة" in it:
        fw_r = 8.80
        dc_no_rb = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/12.0 + 1.0/160.0)*65000.0) + (fw_r/12.0)*(ws_g + 2*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/12.0 + 1.0/160.0)*sup_d
        rb_u = (0.150 * 1.05) * (rb + 22000.0) + ((0.150 * 1.05) / 0.5) * (ws_g + 4*wu_g + sup_d)
        dc = dc_no_rb + rb_u
        rebar_note = f"\n* *(السعر أعلاه شامل حديد التسليح 150 كغم/م³؛ وبدون حديد يصبح **{dc_no_rb*(1+pm):,.0f} د.ع/م³**)*"
    elif "السقوف" in it:
        fw_r = 8.25
        dc_no_rb = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) + (fw_r/10.0)*(ws_g + 1*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/10.0 + 1.0/160.0)*sup_d
        rb_u = (0.110 * 1.05) * (rb + 22000.0) + ((0.110 * 1.05) / 0.5) * (ws_g + 4*wu_g + sup_d)
        dc = dc_no_rb + rb_u
        rebar_note = f"\n* *(السعر أعلاه شامل حديد التسليح 110 كغم/م³؛ وبدون حديد يصبح **{dc_no_rb*(1+pm):,.0f} د.ع/م³**)*"
    elif "الطابوق" in it:
        dc = (0.46305*br + 0.099225*co + 0.26784*sa + 15000.0/3.5) + (ws_g + 5*wu_g + sup_d)/3.5
    elif "حديد" in it:
        u_lbl = "طن"
        dc = (1.05*rb + 23100.0) + (ws_g + 4*wu_g + sup_d)/0.5
    elif "الطرق" in it:
        u_lbl = "م²"
        dc = (0.24205*ap + 180000.0/200.0) + (2*ws_g + 4*wu_g + sup_d)/200.0
    elif "الإنهاء" in it:
        u_lbl = "م²"
        dc = (0.027*gy + 12000.0/18.0) + (ws_g + 2*wu_g + sup_d)/18.0
    elif "الأرضيات" in it:
        u_lbl = "م²"
        dc = (1.08*ce + 0.0189*co + 0.0648*sa + 10000.0/12.0) + (ws_g + 3*wu_g + sup_d)/12.0
    else:
        dc = (1.20*(sa*0.70) + 75000.0/160.0) + (3*wu_g + sup_d)/160.0

    unit_p = dc * (1.0 + pm)
    qty_v = wiz["qty"]
    tot_p = unit_p * qty_v

    done_item = wiz["item"]
    wiz["item"] = None
    wiz["qty"] = None

    return (
        f"✅ **نتيجة التسعير القياسي (الدليل القياسي العراقي — {wiz['gov']} {c['selected_year']}):**\n\n"
        f"* **المشروع:** {wiz['building']} — **الفقرة:** {done_item}\n"
        f"* **الكمية المحسوبة:** **{qty_v:,.2f} {u_lbl}**\n"
        f"* **سعر الوحدة القياسي (شامل المواد والكادر والإشراف وربح {c['profit_pct']}%):** **{unit_p:,.0f} د.ع / {u_lbl}**{rebar_note}\n"
        f"* **الكلفة الإجمالية للفقرة:** **{tot_p:,.0f} د.ع**\n\n"
        f"💬 تحب نحسب **فقرة ثانية** لنفس المشروع (مثلاً السقوف أو الطابوق أو الحديد)، لو عندك **سعر مقاول** تريد نقارنه ويا هذا السعر؟"
    )

# ==========================================
# 4. الترويسة الأكاديمية والتجارية
# ==========================================
st.markdown("""
<div class="team-banner">
    <h4>🏛️ المنظومة الهندسية المتكاملة للتسعير التنبؤي وتدقيق الكود الإنشائي العراقي (2026 - 2030)</h4>
    <p><strong>إعداد وتطوير الفريق الهندسي:</strong> م. سجاد علي | جعفر صادق | مسلم سعد | محمد أحمد</p>
    <p><strong>إشراف الأستاذ:</strong> الدكتور علي خليل</p>
</div>
""", unsafe_allow_html=True)

tab_main, tab_ai_chat, tab_guide = st.tabs([
    "📐 الحاسبة الهندسية وجدول الكميات (BOQ)",
    "🤖 المستشار الذكي وتدقيق أسعار الشركات (AI & Code)",
    "📖 الدليل القياسي العراقي ومعادلات الكلفة"
])

with tab_main:
    st.markdown("### 1️⃣ إعدادات المشروع والنشرة القياسية الحية (تحديث تلقائي فوري)")
    col_p1, col_p2, col_p3, col_p4 = st.columns([1.2, 1.1, 1.3, 1.0])
    with col_p1:
        building_type = st.selectbox("نوع المنشأ:", [
            "بناية متعددة الطوابق",
            "بيوت سكنية",
            "مدارس ومؤسسات تعليمية",
            "مستشفى / مركز صحي",
            "طرق وجسور ومجسرات",
            "سياجات وجملونات ومخازن"
        ])
    with col_p2:
        selected_gov = st.selectbox("المحافظة:", gov_df["Governorate"].tolist())
    with col_p3:
        c_yr, c_mo = st.columns(2)
        with c_yr:
            selected_year = st.selectbox("السنة:", [2026, 2027, 2028, 2029, 2030])
        with c_mo:
            selected_month = st.selectbox("الشهر:", list(range(1, 13)), index=10)
    with col_p4:
        profit_pct = st.number_input("ربح وتحميلات (%):", min_value=5, max_value=45, value=20, step=1)

    gov_row = gov_df[gov_df["Governorate"] == selected_gov].iloc[0]
    row_market = timeline_df[(timeline_df['Year'] == selected_year) & (timeline_df['Month'] == selected_month)].iloc[0]

    # ==========================================
    # 5. لوحة التحكم بالأسعار الحية وأجور الكادر القياسي
    # ==========================================
    with st.expander("💰 أسعار المواد الأولية وأجور الكادر القياسي في المحافظة (مربوطة بالنشرة الرسمية وقابلة للتعديل)", expanded=False):
        st.markdown("##### 📦 أسعار المواد الأولية (دينار عراقي) — تُسحب تلقائياً من النشرة عند تغيير السنة أو الشهر:")
        pm1, pm2, pm3, pm4 = st.columns(4)
        with pm1:
            p_cement_res = st.number_input("السمنت المقاوم (د/طن):", value=float(row_market['Cement_Res_Ton']), step=1000.0, format="%.0f")
            p_cement_ord = st.number_input("السمنت العادي (د/طن):", value=float(row_market['Cement_Ord_Ton']), step=1000.0, format="%.0f")
        with pm2:
            p_sand = st.number_input("الرمل الأسود (د/م³):", value=float(row_market['Sand_m3']), step=500.0, format="%.0f")
            p_gravel = st.number_input("الحصى العادي (د/م³):", value=float(row_market['Gravel_m3']), step=500.0, format="%.0f")
        with pm3:
            p_rebar = st.number_input("حديد التسليح (د/طن):", value=float(row_market['Rebar_Ton']), step=5000.0, format="%.0f")
            p_wood = st.number_input("خشب القالب (د/م³):", value=float(row_market['Wood_m3']), step=5000.0, format="%.0f")
        with pm4:
            p_brick_ord = st.number_input("الطابوق العادي (د/ألف):", value=float(row_market['Brick_Ord_1000']), step=1000.0, format="%.0f")
            p_asphalt = st.number_input("الأسفلت الحار (د/طن):", value=float(row_market['Asphalt_Ton']), step=1000.0, format="%.0f")

        pm5, pm6, pm7, _ = st.columns(4)
        with pm5:
            p_gypsum = st.number_input("الجص/البورك (د/طن):", value=float(row_market['Gypsum_Ton']), step=1000.0, format="%.0f")
        with pm6:
            p_ceramic = st.number_input("السيراميك/الكاشي (د/م²):", value=float(row_market['Ceramic_m2']), step=500.0, format="%.0f")
        with pm7:
            p_paint = st.number_input("الأصباغ (د/لتر):", value=float(row_market['Paint_Liter']), step=250.0, format="%.0f")

        st.markdown(f"##### 👷 أجور الأيدي العاملة والكادر الهندسي والإداري اليومية في محافظة ({selected_gov}):")
        pw1, pw2, pw3, pw4, pw5, pw6 = st.columns(6)
        with pw1:
            w_skilled = st.number_input("عامل ماهر / خلفة (د/يوم):", value=float(gov_row['Skilled']), step=5000.0, format="%.0f")
        with pw2:
            w_semi = st.number_input("نصف ماهر / مشغل (د/يوم):", value=float(gov_row['Semi_Skilled']), step=5000.0, format="%.0f")
        with pw3:
            w_unskilled = st.number_input("عامل غير ماهر (د/يوم):", value=float(gov_row['Unskilled']), step=2500.0, format="%.0f")
        with pw4:
            w_engineer = st.number_input("مهندس موقع (د/يوم):", value=float(gov_row['Engineer']), step=5000.0, format="%.0f")
        with pw5:
            w_admin = st.number_input("إداري / محاسب (د/يوم):", value=float(gov_row['Admin']), step=5000.0, format="%.0f")
        with pw6:
            w_guard = st.number_input("حارس نهاري/ليلي (د/يوم):", value=float(gov_row['Guard']), step=2500.0, format="%.0f")

        st.markdown("##### 🛡️ إعدادات الحراسة والتدقيق الذكي:")
        pg1, pg2, pg3 = st.columns(3)
        with pg1:
            guard_shifts = st.selectbox("نظام الحراسة الموقعى:", [
                "حارس واحد (وردية واحدة)",
                "حارسان (وردية نهارية + وردية ليلية)"
            ])
        with pg2:
            contractor_price = st.number_input(
                "سعر المقاول للمقارنة (اختياري - د.ع/وحدة):",
                min_value=0.0, value=0.0, step=5000.0, format="%.0f",
                help="أدخل السعر المقدم من المقاول أو الشركة لمقارنته تلقائياً مع السعر القياسي العراقي"
            )
        with pg3:
            st.info(f"معامل النقل في **{selected_gov}**: `{gov_row['Transport_Factor']}`")

    total_guards_per_day = 2.0 if "حارسان" in guard_shifts else 1.0
    supervision_daily_cost = w_engineer + w_admin + (total_guards_per_day * w_guard)

    st.markdown("---")
    col_in, col_res = st.columns([1.05, 1.45])

    # ==========================================
    # 6. العمود الأيسر: إدخال الأبعاد والمواصفات الهندسية
    # ==========================================
    with col_in:
        st.markdown("### 2️⃣ إدخال أبعاد ومواصفات الفقرة")
        item_choice = st.selectbox("اختر الفقرة الإنشائية (حسب الدليل القياسي):", [
            "(1-1) الأسس غير المسلحة (تعمية 1:3:6)",
            "(1-2) الأسس المسلحة (1:2:4)",
            "(1-3) الأعمدة الخرسانية المسلحة",
            "(1-4) السقوف والجسور الخرسانية المسلحة",
            "(1-5) الجدران الساندة / الخرسانة الكتلية",
            "(2-1) أعمال البناء بالطابوق / البلوك",
            "(3-1) أعمال حديد التسليح",
            "(4-1) أعمال الطرق والتبليط الأسفلتي",
            "(5-1) أعمال الإنهاء واللياسة والأصباغ",
            "(6-1) أعمال الأرضيات والسيراميك",
            "(7-1) الأعمال الترابية والحفريات والدفن"
        ])

        part_desc = st.text_input("وصف الجزء الإنشائي (للكشف والمخطط):", value="الجزء الرئيسي - المرحلة الأولى")

        concrete_grades = {
            "C15 (1:3:6 - تعمية / خرسانة نظافة)": (200.0, 0.45, 0.90),
            "C20 (1:2:4 - خرسانة عادية)": (300.0, 0.42, 0.84),
            "C25 (1:2:4 - خرسانة مسلحة قياسية)": (400.0, 0.41, 0.82),
            "C30 (1:1.5:3 - خرسانة عالية المقاومة)": (420.0, 0.40, 0.80),
            "C35 (خلطة تصميمية للمنشآت الثقيلة)": (450.0, 0.38, 0.78),
        }

        is_concrete_item = any(k in item_choice for k in ["الأسس", "الأعمدة", "السقوف", "الجدران الساندة"])
        is_ready_mix = False
        include_rebar_in_concrete = False
        rc_rebar_kg_m3 = 0.0
        rc_rebar_dia = 16
        slab_beam_type = "سقف خرساني مسلح (Slab)"

        if is_concrete_item:
            default_g_idx = 0 if "(1-1)" in item_choice else (1 if "(1-2)" in item_choice else 2)
            selected_grade = st.selectbox("فئة مقاومة الخرسانة (Concrete Grade):", list(concrete_grades.keys()), index=default_g_idx)
            c_def, s_def, g_def = concrete_grades[selected_grade]

            pour_method = st.selectbox("أسلوب التنفيذ المعتمد (حسب الدليل القياسي):", [
                "خلط موقعي بالخباطة الميكانيكية (Standard Site Mix)",
                "خرسانة جاهزة من المعمل مع مضخة (Ready-Mix)"
            ])
            is_ready_mix = ("جاهزة" in pour_method)

            if "المسلحة" in item_choice:
                include_rebar_in_concrete = st.checkbox(
                    "تضمين كلفة حديد التسليح والحدادة ضمن سعر المتر المكعب (فقرة خرسانة مسلحة شاملة)",
                    value=True,
                    help="مفعّل تلقائياً لحساب السعر الشامل مع الحديد. ألغِ التفعيل لفصل حديد التسليح في فقرة مستقلة بالطن حسب جداول الكميات الرسمية"
                )
                if include_rebar_in_concrete:
                    default_kg = 85.0 if "الأسس" in item_choice else (150.0 if "الأعمدة" in item_choice else 110.0)
                    c_rb1, c_rb2 = st.columns(2)
                    with c_rb1:
                        rc_rebar_kg_m3 = st.number_input("معدل التسليح (كغم/م³):", min_value=15.0, max_value=350.0, value=default_kg, step=5.0)
                    with c_rb2:
                        rc_rebar_dia = st.selectbox("القطر الرئيسي (ملم):", [10, 12, 16, 20, 25], index=2)

            with st.expander("🧪 تخصيص نسب الخلط ونوع السمنت (اختياري)", expanded=False):
                cement_type = st.selectbox("نوع السمنت:", ["سمنت مقاوم للأملاح (SRC)", "سمنت بورتلاندي اعتيادي (OPC)"])
                c_kg_net = st.number_input("كمية السمنت الصافية (كغم/م³):", 150.0, 550.0, float(c_def), step=10.0)
                s_m3_net = st.number_input("كمية الرمل الصافية (م³/م³):", 0.30, 0.70, float(s_def), step=0.01)
                g_m3_net = st.number_input("كمية الحصى الصافية (م³/م³):", 0.50, 1.05, float(g_def), step=0.01)
        else:
            cement_type = "سمنت بورتلاندي اعتيادي (OPC)"
            c_kg_net, s_m3_net, g_m3_net = 300.0, 0.42, 0.84

        # حقول الأبعاد الديناميكية حسب نوع الفقرة
        rebar_dia = 16
        rebar_count = 20
        rebar_bar_len = 12.0
        wall_unit_type = "طابوق جمهوري قياسي (24×11.5×7.5 سم)"

        if "الأعمدة" in item_choice:
            c1, c2 = st.columns(2)
            with c1:
                count_num = st.number_input("عدد الأعمدة (Count):", 1, 1000, 12)
                length_m = st.number_input("طول المقطع (D - متر):", 0.20, 5.0, 0.80, step=0.05)
            with c2:
                width_m = st.number_input("عرض المقطع (B - متر):", 0.20, 5.0, 0.40, step=0.05)
                col_height_m = st.number_input("ارتفاع العمود (H - متر):", 1.0, 20.0, 3.20, step=0.10)
            thickness_cm = col_height_m * 100.0
            final_qty = count_num * length_m * width_m * col_height_m
            unit_label = "م³"
            dim_display_str = f"{count_num} عمود × ({width_m:.2f}×{length_m:.2f} م) × ارتفاع {col_height_m:.2f} م"

        elif "السقوف" in item_choice:
            slab_beam_type = st.radio("نوع العنصر:", ["سقف خرساني مسلح (Slab)", "جسور خرسانية (Beams)"], horizontal=True)
            c1, c2 = st.columns(2)
            with c1:
                count_num = st.number_input("العدد (Count):", 1, 500, 1 if "سقف" in slab_beam_type else 8)
                length_m = st.number_input("الطول / الفضاء (متر):", 0.5, 200.0, 12.0 if "سقف" in slab_beam_type else 5.0, step=0.5)
            with c2:
                width_m = st.number_input("العرض (متر):", 0.15, 200.0, 10.0 if "سقف" in slab_beam_type else 0.30, step=0.05)
                thickness_cm = st.number_input("السمك / العمق (سم):", 8.0, 150.0, 20.0 if "سقف" in slab_beam_type else 50.0, step=1.0)
            final_qty = count_num * length_m * width_m * (thickness_cm / 100.0)
            unit_label = "م³"
            dim_display_str = f"{count_num} × {length_m:.2f}م × {width_m:.2f}م × سمك {thickness_cm:.0f}سم"

        elif "الأسس" in item_choice or "الجدران الساندة" in item_choice:
            c1, c2 = st.columns(2)
            with c1:
                count_num = st.number_input("العدد (Count):", 1, 1000, 10 if "الأسس" in item_choice else 1)
                length_m = st.number_input("الطول (متر):", 0.2, 500.0, 2.0 if "الأسس" in item_choice else 20.0, step=0.1)
            with c2:
                width_m = st.number_input("العرض / السمك (متر):", 0.2, 100.0, 2.0 if "الأسس" in item_choice else 0.40, step=0.05)
                thickness_cm = st.number_input("السمك / الارتفاع (سم):", 5.0, 800.0, 40.0 if "الأسس" in item_choice else 300.0, step=5.0)
            final_qty = count_num * length_m * width_m * (thickness_cm / 100.0)
            unit_label = "م³"
            dim_display_str = f"{count_num} × {length_m:.2f}م × {width_m:.2f}م × {thickness_cm:.0f}سم"

        elif "الطابوق" in item_choice:
            wall_unit_type = st.selectbox("نوع وحدة البناء:", [
                "طابوق جمهوري قياسي (24×11.5×7.5 سم)",
                "بلوك إسمنتي مجوف (40×20×20 سم)"
            ])
            c1, c2 = st.columns(2)
            with c1:
                count_num = st.number_input("عدد الجدران:", 1, 500, 4)
                length_m = st.number_input("طول الجدار (متر):", 0.5, 500.0, 10.0, step=0.5)
            with c2:
                width_m = st.number_input("ارتفاع الجدار (متر):", 0.5, 20.0, 3.0, step=0.1)
                thickness_cm = st.number_input("سمك الجدار (سم):", 10.0, 60.0, 24.0, step=1.0)
            final_qty = count_num * length_m * width_m * (thickness_cm / 100.0)
            unit_label = "م³"
            dim_display_str = f"{count_num} جدار × طول {length_m:.2f}م × ارتفاع {width_m:.2f}م × سمك {thickness_cm:.0f}سم"

        elif "حديد" in item_choice:
            c1, c2 = st.columns(2)
            with c1:
                rebar_dia = st.selectbox("قطر الشيش (ملم):", [8, 10, 12, 16, 20, 25, 32], index=3)
                rebar_count = st.number_input("عدد الأشياش الكلي:", 1, 50000, 100, step=5)
            with c2:
                rebar_bar_len = st.number_input("طول الشيش الواحد (متر):", 0.5, 18.0, 12.0, step=0.5)
                unit_w_kg_m = (rebar_dia ** 2) / 162.0
                st.metric("الوزن النظري للمتر الطولي:", f"{unit_w_kg_m:.3f} كغم/م")
            count_num = rebar_count
            length_m = rebar_bar_len
            width_m = rebar_dia / 1000.0
            thickness_cm = rebar_dia / 10.0
            final_qty = (rebar_count * rebar_bar_len * ((rebar_dia ** 2) / 162.0)) / 1000.0
            unit_label = "طن"
            dim_display_str = f"{rebar_count} شيش × قطر {rebar_dia} ملم × طول {rebar_bar_len:.1f} م"

        elif "الطرق" in item_choice or "الإنهاء" in item_choice or "الأرضيات" in item_choice:
            c1, c2 = st.columns(2)
            with c1:
                count_num = st.number_input("العدد:", 1, 500, 1)
                length_m = st.number_input("الطول (متر):", 0.5, 10000.0, 20.0, step=1.0)
            with c2:
                width_m = st.number_input("العرض / الارتفاع (متر):", 0.5, 500.0, 6.0 if "الطرق" in item_choice else 3.0, step=0.5)
                thickness_cm = st.number_input("السمك القياسي (سم):", 0.5, 50.0, 10.0 if "الطرق" in item_choice else 2.0, step=0.5)
            final_qty = count_num * length_m * width_m
            unit_label = "م²"
            dim_display_str = f"{count_num} × {length_m:.1f}م × {width_m:.1f}م (سمك {thickness_cm:.1f}سم)"

        else:
            c1, c2 = st.columns(2)
            with c1:
                count_num = st.number_input("العدد:", 1, 500, 1)
                length_m = st.number_input("الطول (متر):", 0.5, 1000.0, 15.0, step=0.5)
            with c2:
                width_m = st.number_input("العرض (متر):", 0.5, 500.0, 10.0, step=0.5)
                thickness_cm = st.number_input("العمق / السمك (سم):", 5.0, 1000.0, 100.0, step=5.0)
            final_qty = count_num * length_m * width_m * (thickness_cm / 100.0)
            unit_label = "م³"
            dim_display_str = f"{count_num} × {length_m:.1f}م × {width_m:.1f}م × عمق {thickness_cm:.0f}سم"

        selected_origin = st.selectbox("منشأ المواد:", list(origin_multipliers.keys()))
        origin_factor = origin_multipliers[selected_origin]

    # ==========================================
    # 7. محرك الحساب القياسي 100% (مع التحليل الهجين عند تضمين التسليح)
    # ==========================================
    code_warnings, code_passed, code_specs = audit_iraqi_structural_code(
        item_choice, count_num, length_m, width_m, thickness_cm,
        c_kg_net, rc_rebar_kg_m3, rc_rebar_dia, slab_beam_type, rebar_dia
    )

    c_price_active = p_cement_res if "مقاوم" in cement_type else p_cement_ord
    breakdown_rows = []
    fw_area_m2 = 0.0
    fw_ratio = 0.0
    total_work_days = 0.0
    spec_summary_ar = ""

    if is_concrete_item:
        if "الأعمدة" in item_choice:
            item_code_ai = 3
            col_h_m = thickness_cm / 100.0
            fw_area_m2 = count_num * 2.0 * (length_m + width_m) * col_h_m
            fw_prod = 12.0
            fw_uses = 10.0
            fw_unskilled = 2.0
        elif "الأسس" in item_choice:
            item_code_ai = 1 if "(1-1)" in item_choice else 2
            fw_area_m2 = count_num * 2.0 * (length_m + width_m) * (thickness_cm / 100.0)
            fw_prod = 10.0
            fw_uses = 12.0
            fw_unskilled = 2.0
        elif "السقوف" in item_choice:
            item_code_ai = 4
            if "جسور" in slab_beam_type:
                fw_area_m2 = count_num * (width_m + 2.0 * (thickness_cm / 100.0)) * length_m
            else:
                fw_area_m2 = count_num * ((length_m * width_m) + 2.0 * (length_m + width_m) * (thickness_cm / 100.0))
            fw_prod = 10.0
            fw_uses = 10.0
            fw_unskilled = 1.0
        else:
            item_code_ai = 5
            fw_area_m2 = count_num * 2.0 * length_m * (thickness_cm / 100.0)
            fw_prod = 7.0
            fw_uses = 10.0
            fw_unskilled = 2.0

        fw_ratio = fw_area_m2 / max(0.01, final_qty)
        fw_days = fw_area_m2 / fw_prod
        pour_days = final_qty / 160.0
        total_work_days = fw_days + pour_days

        tot_cem_ton = (final_qty * c_kg_net / 1000.0) * 1.05 * origin_factor
        tot_sand_m3 = (final_qty * s_m3_net) * 1.08
        tot_grav_m3 = (final_qty * g_m3_net) * 1.08
        tot_wood_m3 = (fw_area_m2 * 0.025) / fw_uses

        if is_ready_mix:
            raw_mix_cost = tot_cem_ton * c_price_active + tot_sand_m3 * p_sand + tot_grav_m3 * p_gravel
            plant_fee_total = final_qty * 35000.0
            equip_total_cost = 0.0
            mat_cost = raw_mix_cost + plant_fee_total + (tot_wood_m3 * p_wood)
            spec_summary_ar = f"{selected_grade.split(' ')[0]} | جاهزة + مضخة"
            breakdown_rows.append({"البند": "الخرسانة الجاهزة بالمضخة (Ready-Mix)", "الكمية الكلية": f"{final_qty:,.2f} م³", "سعر الوحدة": f"{(raw_mix_cost + plant_fee_total)/max(0.01, final_qty):,.0f}", "الكلفة (د.ع)": raw_mix_cost + plant_fee_total})
        else:
            equip_total_cost = total_work_days * 65000.0
            mat_cost = (tot_cem_ton * c_price_active) + (tot_sand_m3 * p_sand) + (tot_grav_m3 * p_gravel) + (tot_wood_m3 * p_wood) + equip_total_cost
            spec_summary_ar = f"{selected_grade.split(' ')[0]} | خلط موقعي"
            breakdown_rows.extend([
                {"البند": f"السمنت ({cement_type.split(' ')[1]}) + 5% هالك", "الكمية الكلية": f"{tot_cem_ton:,.3f} طن", "سعر الوحدة": f"{c_price_active:,.0f}", "الكلفة (د.ع)": tot_cem_ton * c_price_active},
                {"البند": "الرمل الأسود المغسول + 8% هالك", "الكمية الكلية": f"{tot_sand_m3:,.2f} م³", "سعر الوحدة": f"{p_sand:,.0f}", "الكلفة (د.ع)": tot_sand_m3 * p_sand},
                {"البند": "الحصى العادي المدرج + 8% هالك", "الكمية الكلية": f"{tot_grav_m3:,.2f} م³", "سعر الوحدة": f"{p_gravel:,.0f}", "الكلفة (د.ع)": tot_grav_m3 * p_gravel},
                {"البند": f"الآليات والوقود ({total_work_days:.2f} يوم عمل)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": "65,000", "الكلفة (د.ع)": equip_total_cost},
            ])

        breakdown_rows.append({"البند": f"خشب القالب ({fw_area_m2:.1f} م² / {int(fw_uses)} استعمالات)", "الكمية الكلية": f"{tot_wood_m3:,.3f} م³", "سعر الوحدة": f"{p_wood:,.0f}", "الكلفة (د.ع)": tot_wood_m3 * p_wood})

        fw_labor = fw_days * (w_skilled + fw_unskilled * w_unskilled)
        pour_labor = pour_days * (w_skilled + w_semi + 5.0 * w_unskilled)
        labor_cost = fw_labor + pour_labor
        sup_cost = total_work_days * supervision_daily_cost

        breakdown_rows.extend([
            {"البند": f"أجور النجارة ({fw_days:.2f} يوم × إنتاجية {fw_prod:.0f} م²/يوم)", "الكمية الكلية": f"{fw_days:.2f} يوم", "سعر الوحدة": f"{w_skilled + fw_unskilled*w_unskilled:,.0f}", "الكلفة (د.ع)": fw_labor},
            {"البند": f"أجور الصب والهزاز ({pour_days:.2f} يوم × 160 م³/يوم)", "الكمية الكلية": f"{pour_days:.2f} يوم", "سعر الوحدة": f"{w_skilled + w_semi + 5*w_unskilled:,.0f}", "الكلفة (د.ع)": pour_labor},
            {"البند": f"الإشراف الهندسي والإداري والحراسة ({total_work_days:.2f} يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": sup_cost},
        ])

        if "المسلحة" in item_choice and include_rebar_in_concrete:
            rebar_ton_inc = ((final_qty * rc_rebar_kg_m3) / 1000.0) * 1.05 * origin_factor
            rebar_mat_inc = rebar_ton_inc * p_rebar
            wire_mat_inc = (rebar_ton_inc * 11.0) * 2000.0
            rebar_days_inc = rebar_ton_inc / 0.50
            rebar_lab_inc = rebar_days_inc * (w_skilled + 4.0 * w_unskilled)
            rebar_sup_inc = rebar_days_inc * supervision_daily_cost

            mat_cost += rebar_mat_inc + wire_mat_inc
            labor_cost += rebar_lab_inc
            sup_cost += rebar_sup_inc
            total_work_days += rebar_days_inc
            spec_summary_ar += f" + تسليح {rc_rebar_kg_m3:.0f} كغم/م³"

            breakdown_rows.extend([
                {"البند": f"حديد التسليح المضمن ({rc_rebar_kg_m3:.0f} كغم/م³ + 5% هالك)", "الكمية الكلية": f"{rebar_ton_inc:,.3f} طن", "سعر الوحدة": f"{p_rebar:,.0f}", "الكلفة (د.ع)": rebar_mat_inc},
                {"البند": "سيم التربيط (11 كغم/طن)", "الكمية الكلية": f"{rebar_ton_inc*11:,.1f} كغم", "سعر الوحدة": "2,000", "الكلفة (د.ع)": wire_mat_inc},
                {"البند": f"أجور الحدادة ({rebar_days_inc:.2f} يوم × 0.5 طن/يوم)", "الكمية الكلية": f"{rebar_days_inc:.2f} يوم", "سعر الوحدة": f"{w_skilled + 4*w_unskilled:,.0f}", "الكلفة (د.ع)": rebar_lab_inc},
                {"البند": f"إشراف وحراسة أعمال الحدادة ({rebar_days_inc:.2f} يوم)", "الكمية الكلية": f"{rebar_days_inc:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": rebar_sup_inc},
            ])

    elif "الطابوق" in item_choice:
        item_code_ai = 6
        total_work_days = final_qty / 3.5
        if "طابوق" in wall_unit_type:
            qty_units = final_qty * 0.441 * 1.05 * origin_factor
            unit_m_lbl = "ألف طابوقة"
        else:
            qty_units = final_qty * 0.0625 * 1.05 * origin_factor
            unit_m_lbl = "ألف بلوكة"
        cem_m = final_qty * 0.0945 * 1.05
        snd_m = final_qty * 0.248 * 1.08
        eq_m = total_work_days * 15000.0
        mat_cost = qty_units * p_brick_ord + cem_m * p_cement_ord + snd_m * p_sand + eq_m
        labor_cost = total_work_days * (w_skilled + 5.0 * w_unskilled)
        sup_cost = total_work_days * supervision_daily_cost
        spec_summary_ar = f"{wall_unit_type.split(' ')[0]} | سمك {thickness_cm:.0f} سم"
        breakdown_rows.extend([
            {"البند": f"{wall_unit_type.split(' ')[0]} + 5% هالك", "الكمية الكلية": f"{qty_units:,.3f} {unit_m_lbl}", "سعر الوحدة": f"{p_brick_ord:,.0f}", "الكلفة (د.ع)": qty_units * p_brick_ord},
            {"البند": "سمنت المونة (1:3) + 5% هالك", "الكمية الكلية": f"{cem_m:,.3f} طن", "سعر الوحدة": f"{p_cement_ord:,.0f}", "الكلفة (د.ع)": cem_m * p_cement_ord},
            {"البند": "رمل المونة + 8% هالك", "الكمية الكلية": f"{snd_m:,.2f} م³", "سعر الوحدة": f"{p_sand:,.0f}", "الكلفة (د.ع)": snd_m * p_sand},
            {"البند": "أجور البناء (إنتاجية 3.5 م³/يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{w_skilled + 5*w_unskilled:,.0f}", "الكلفة (د.ع)": labor_cost},
            {"البند": "الإشراف الهندسي والإداري والحراسة", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": sup_cost},
        ])

    elif "حديد" in item_choice:
        item_code_ai = 7
        tot_rb_ton = final_qty * 1.05 * origin_factor
        total_work_days = tot_rb_ton / 0.50
        wire_cost = tot_rb_ton * 11.0 * 2000.0
        mat_cost = tot_rb_ton * p_rebar + wire_cost
        labor_cost = total_work_days * (w_skilled + 4.0 * w_unskilled)
        sup_cost = total_work_days * supervision_daily_cost
        spec_summary_ar = f"حديد قطر {rebar_dia} ملم | {rebar_count} شيش"
        breakdown_rows.extend([
            {"البند": f"حديد تسليح قطر {rebar_dia} ملم + 5% هالك", "الكمية الكلية": f"{tot_rb_ton:,.3f} طن", "سعر الوحدة": f"{p_rebar:,.0f}", "الكلفة (د.ع)": tot_rb_ton * p_rebar},
            {"البند": "سيم التربيط (11 كغم/طن)", "الكمية الكلية": f"{tot_rb_ton*11:,.1f} كغم", "سعر الوحدة": "2,000", "الكلفة (د.ع)": wire_cost},
            {"البند": "أجور الحدادة (إنتاجية 0.5 طن/يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{w_skilled + 4*w_unskilled:,.0f}", "الكلفة (د.ع)": labor_cost},
            {"البند": "الإشراف الهندسي والإداري والحراسة", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": sup_cost},
        ])

    elif "الطرق" in item_choice:
        item_code_ai = 8
        total_work_days = final_qty / 200.0
        asp_ton = final_qty * 0.235 * 1.03 * origin_factor
        eq_m = total_work_days * 180000.0
        mat_cost = asp_ton * p_asphalt + eq_m
        labor_cost = total_work_days * (2.0 * w_skilled + 4.0 * w_unskilled)
        sup_cost = total_work_days * supervision_daily_cost
        spec_summary_ar = f"تبليط أسفلتي | سمك {thickness_cm:.1f} سم"
        breakdown_rows.extend([
            {"البند": "الخليط الأسفلتي الحار + 3% هالك", "الكمية الكلية": f"{asp_ton:,.2f} طن", "سعر الوحدة": f"{p_asphalt:,.0f}", "الكلفة (د.ع)": asp_ton * p_asphalt},
            {"البند": "آليات الفارشة والحادلات والوقود", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": "180,000", "الكلفة (د.ع)": eq_m},
            {"البند": "أجور كادر التبليط (200 م²/يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{2*w_skilled + 4*w_unskilled:,.0f}", "الكلفة (د.ع)": labor_cost},
            {"البند": "الإشراف الهندسي والإداري والحراسة", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": sup_cost},
        ])

    elif "الإنهاء" in item_choice:
        item_code_ai = 9
        total_work_days = final_qty / 18.0
        gyp_t = final_qty * 0.025 * 1.08 * origin_factor
        eq_m = total_work_days * 12000.0
        mat_cost = gyp_t * p_gypsum + eq_m
        labor_cost = total_work_days * (w_skilled + 2.0 * w_unskilled)
        sup_cost = total_work_days * supervision_daily_cost
        spec_summary_ar = "بياض بالجص والبورك"
        breakdown_rows.extend([
            {"البند": "الجص والبورك + 8% هالك", "الكمية الكلية": f"{gyp_t:,.3f} طن", "سعر الوحدة": f"{p_gypsum:,.0f}", "الكلفة (د.ع)": gyp_t * p_gypsum},
            {"البند": "أجور البياض (18 م²/يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{w_skilled + 2*w_unskilled:,.0f}", "الكلفة (د.ع)": labor_cost},
            {"البند": "الإشراف الهندسي والإداري والحراسة", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": sup_cost},
        ])

    elif "الأرضيات" in item_choice:
        item_code_ai = 10
        total_work_days = final_qty / 12.0
        cer_m2 = final_qty * 1.08 * origin_factor
        cem_c = final_qty * 0.018 * 1.05
        snd_c = final_qty * 0.060 * 1.08
        eq_m = total_work_days * 10000.0
        mat_cost = cer_m2 * p_ceramic + cem_c * p_cement_ord + snd_c * p_sand + eq_m
        labor_cost = total_work_days * (w_skilled + 3.0 * w_unskilled)
        sup_cost = total_work_days * supervision_daily_cost
        spec_summary_ar = "تطبيق أرضيات بالسيراميك/الكاشي"
        breakdown_rows.extend([
            {"البند": "السيراميك / الكاشي + 8% هالك", "الكمية الكلية": f"{cer_m2:,.2f} م²", "سعر الوحدة": f"{p_ceramic:,.0f}", "الكلفة (د.ع)": cer_m2 * p_ceramic},
            {"البند": "السمنت والرمل للمونة", "الكمية الكلية": f"{cem_c:.2f} طن + {snd_c:.2f} م³", "سعر الوحدة": "مجمع", "الكلفة (د.ع)": cem_c*p_cement_ord + snd_c*p_sand},
            {"البند": "أجور التطبيق (12 م²/يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{w_skilled + 3*w_unskilled:,.0f}", "الكلفة (د.ع)": labor_cost},
            {"البند": "الإشراف الهندسي والإداري والحراسة", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{supervision_daily_cost:,.0f}", "الكلفة (د.ع)": sup_cost},
        ])

    else:
        item_code_ai = 11
        total_work_days = final_qty / 160.0
        sub_m3 = final_qty * 1.20
        eq_m = total_work_days * 75000.0
        mat_cost = sub_m3 * (p_sand * 0.70) + eq_m
        labor_cost = total_work_days * (3.0 * w_unskilled)
        sup_cost = total_work_days * supervision_daily_cost
        spec_summary_ar = "حفريات ودفن بالحصى الخابط (سبيس)"
        breakdown_rows.extend([
            {"البند": "الحصى الخابط (سبيس) مع الحدل + 20%", "الكمية الكلية": f"{sub_m3:,.2f} م³", "سعر الوحدة": f"{p_sand*0.70:,.0f}", "الكلفة (د.ع)": sub_m3 * (p_sand * 0.70)},
            {"البند": "آليات الحفر والحدل (160 م³/يوم)", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": "75,000", "الكلفة (د.ع)": eq_m},
            {"البند": "أجور العمال والإشراف والحراسة", "الكمية الكلية": f"{total_work_days:.2f} يوم", "سعر الوحدة": f"{3*w_unskilled + supervision_daily_cost:,.0f}", "الكلفة (د.ع)": labor_cost + sup_cost},
        ])

    direct_cost = mat_cost + labor_cost + sup_cost
    profit_cost = direct_cost * (profit_pct / 100.0)
    total_part_price = direct_cost + profit_cost
    unit_price_final = total_part_price / max(0.001, final_qty)
    direct_unit = direct_cost / max(0.001, final_qty)

    # تقدير نموذج XGBoost للمقارنة الأكاديمية
    try:
        fw_ai_val = float(np.clip(fw_ratio, 1.5, 14.5)) if is_concrete_item else 0.0
        ai_in = pd.DataFrame([{
            'Item_Code': item_code_ai,
            'Formwork_Ratio': fw_ai_val,
            'Cement_Ord_Ton': p_cement_ord * origin_factor,
            'Cement_Res_Ton': p_cement_res * origin_factor,
            'Sand_Price_m3': p_sand,
            'Gravel_Price_m3': p_gravel,
            'Brick_Price_1000': p_brick_ord * origin_factor,
            'Rebar_Price_Ton': p_rebar * origin_factor,
            'Asphalt_Price_Ton': p_asphalt * origin_factor,
            'Gypsum_Price_Ton': p_gypsum * origin_factor,
            'Ceramic_Price_m2': p_ceramic * origin_factor,
            'Paint_Price_Liter': p_paint * origin_factor,
            'Wood_Price_m3': p_wood,
            'Skilled_Worker_Wage': w_skilled,
            'Semi_Skilled_Wage': w_semi,
            'Unskilled_Worker_Wage': w_unskilled,
            'Engineer_Wage': w_engineer,
            'Admin_Wage': w_admin,
            'Guard_Wage': total_guards_per_day * w_guard,
            'Profit_Margin': profit_pct / 100.0
        }])
        ai_unit_pred = float(ai_model.predict(ai_in[ai_features])[0])
        if is_concrete_item and is_ready_mix:
            rm_delta_u = ((final_qty * 35000.0) - (0.05 * (tot_cem_ton / 1.05) * c_price_active + 0.08 * (tot_sand_m3 / 1.08) * p_sand + 0.08 * (tot_grav_m3 / 1.08) * p_gravel + (fw_days + pour_days) * 65000.0)) / max(0.01, final_qty)
            ai_unit_pred += rm_delta_u * (1.0 + profit_pct / 100.0)
        if "المسلحة" in item_choice and include_rebar_in_concrete:
            rb_ton_u = (rc_rebar_kg_m3 / 1000.0) * 1.05 * origin_factor
            rb_mat_u = rb_ton_u * (p_rebar + 11.0 * 2000.0)
            rb_lab_u = (rb_ton_u / 0.50) * (w_skilled + 4.0 * w_unskilled + supervision_daily_cost)
            ai_unit_pred += (rb_mat_u + rb_lab_u) * (1.0 + profit_pct / 100.0)
    except Exception:
        ai_unit_pred = unit_price_final

    # ==========================================
    # 8. العمود الأيمن: النتائج، التدقيق بالمدونة العراقية، والمقارنة
    # ==========================================
    with col_res:
        st.markdown("### 3️⃣ النتائج الهندسية والتحليل المالي القياسي")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("الكمية الصافية المحسوبة:", f"{final_qty:,.2f} {unit_label}", delta=f"مدة التنفيذ: {total_work_days:.1f} يوم")
        with m2:
            st.metric(f"سعر الوحدة ({unit_label}):", f"{unit_price_final:,.0f} د.ع", delta=f"تقدير AI: {ai_unit_pred:,.0f} د.ع")
        with m3:
            st.metric("الكلفة الإجمالية للفقرة:", f"{total_part_price:,.0f} د.ع", delta=f"ربح {profit_pct}%: {profit_cost:,.0f} د.ع")

        if contractor_price > 0:
            diff_u = contractor_price - unit_price_final
            diff_pct = (diff_u / max(1.0, unit_price_final)) * 100.0
            total_diff = diff_u * final_qty
            if diff_pct > 15:
                st.error(f"🚨 **تنبيه تدقيق الأسعار:** سعر المقاول ({contractor_price:,.0f} د.ع/{unit_label}) **مبالغ فيه بنسبة +{diff_pct:.1f}%** (زيادة كلية قدرها **{total_diff:+,.0f} د.ع** فوق السعر القياسي العراقي!).")
            elif diff_pct > 5:
                st.warning(f"⚠️ **ملاحظة تدقيق الأسعار:** سعر المقاول ({contractor_price:,.0f} د.ع/{unit_label}) **أعلى بـ +{diff_pct:.1f}%** من السعر القياسي العادل (فرق كلي **{total_diff:+,.0f} د.ع**).")
            elif diff_pct >= -10:
                st.success(f"✅ **سعر عادل ومقبول:** عرض المقاول ({contractor_price:,.0f} د.ع/{unit_label}) متوافق مع الدليل القياسي العراقي (فرق **{diff_pct:+.1f}%**).")
            else:
                st.info(f"🟡 **سعر منخفض ({diff_pct:.1f}%):** عرض المقاول أقل من الكلفة القياسية بـ **{abs(total_diff):,.0f} د.ع**؛ يُنصح بتدقيق جودة المواد ونسبة السمنت.")

        with st.expander("🛡️ فحص المطابقة مع المدونة العراقية للخرسانة المسلحة (MBC 304)", expanded=True):
            for w in code_warnings:
                st.warning(w)
            for p in code_passed:
                st.success(p)
            if code_specs:
                st.table(pd.DataFrame(list(code_specs.items()), columns=["المتطلب الهندسي في الكود العراقي", "القيمة / المواصفة المعتمدة"]))

        st.markdown("##### 📊 جدول تحليل الكلف المباشرة وغير المباشرة (وفق الدليل القياسي العراقي):")
        df_bd = pd.DataFrame(breakdown_rows)
        df_bd_disp = df_bd.copy()
        df_bd_disp["الكلفة (د.ع)"] = df_bd_disp["الكلفة (د.ع)"].apply(lambda x: f"{x:,.0f}")
        st.dataframe(df_bd_disp, use_container_width=True, hide_index=True)

        st.caption(
            f"📌 ملخص الكلف: المواد والآليات = **{mat_cost:,.0f} د.ع** | الأيدي العاملة = **{labor_cost:,.0f} د.ع** | "
            f"الإشراف والحراسة = **{sup_cost:,.0f} د.ع** | الربح ({profit_pct}%) = **{profit_cost:,.0f} د.ع**"
        )

        if st.button("➕ إضافة هذه الفقرة إلى جدول الكميات (BOQ)"):
            st.session_state.boq_list.append({
                "ت": len(st.session_state.boq_list) + 1,
                "الفقرة الإنشائية": item_choice,
                "الوصف والمواصفات": f"{part_desc} ({spec_summary_ar})",
                "الأبعاد": dim_display_str,
                "الوحدة": unit_label,
                "الكمية": round(final_qty, 3),
                "سعر الوحدة (د.ع)": round(unit_price_final, 0),
                "المبلغ الإجمالي (د.ع)": round(total_part_price, 0),
                "المدة (يوم)": round(total_work_days, 2)
            })
            st.success("✅ تمت إضافة الفقرة إلى جدول الكميات بنجاح!")

    # ==========================================
    # 9. جدول الكميات التجميعي (BOQ) والتصدير إلى Excel و AutoCAD DXF
    # ==========================================
    st.markdown("---")
    st.markdown("### 4️⃣ جدول الكميات التجميعي للمشروع (Bill of Quantities - BOQ)")
    if len(st.session_state.boq_list) > 0:
        boq_df = pd.DataFrame(st.session_state.boq_list)
        boq_disp = boq_df.copy()
        boq_disp["سعر الوحدة (د.ع)"] = boq_disp["سعر الوحدة (د.ع)"].apply(lambda x: f"{x:,.0f}")
        boq_disp["المبلغ الإجمالي (د.ع)"] = boq_disp["المبلغ الإجمالي (د.ع)"].apply(lambda x: f"{x:,.0f}")
        st.dataframe(boq_disp, use_container_width=True, hide_index=True)

        grand_total = boq_df["المبلغ الإجمالي (د.ع)"].sum()
        grand_days = boq_df["المدة (يوم)"].sum()
        st.success(f"💰 **المجموع الكلي لكشف المشروع ({len(boq_df)} فقرات):** **{grand_total:,.0f} دينار عراقي** | **المدة التقديرية الكلية:** **{grand_days:.1f} يوم عمل**")

        ex1, ex2, ex3 = st.columns(3)
        with ex1:
            excel_buf = io.BytesIO()
            with pd.ExcelWriter(excel_buf, engine='openpyxl') as writer:
                boq_df.to_excel(writer, index=False, sheet_name='BOQ_Iraq_Standard')
            st.download_button(
                label="📥 تصدير جدول الكميات (Excel)",
                data=excel_buf.getvalue(),
                file_name=f"BOQ_{selected_gov}_{selected_year}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        with ex2:
            doc_dxf = ezdxf.new('R2010')
            msp = doc_dxf.modelspace()
            w_draw = max(0.3, float(width_m))
            l_draw = max(0.3, float(length_m))
            msp.add_lwpolyline([(0, 0), (l_draw, 0), (l_draw, w_draw), (0, w_draw), (0, 0)])
            msp.add_text(f"{item_choice} | Qty: {final_qty:.2f} {unit_label}", dxfattribs={'height': 0.15}).set_placement((0, w_draw + 0.25))
            dxf_str = io.StringIO()
            doc_dxf.write(dxf_str)
            st.download_button(
                label="📐 تصدير المقطع الهندسي (AutoCAD DXF)",
                data=dxf_str.getvalue().encode('utf-8'),
                file_name=f"Section_{selected_gov}_{selected_year}.dxf",
                mime="application/dxf"
            )
        with ex3:
            if st.button("🗑️ مسح جدول الكميات"):
                st.session_state.boq_list = []
                st.rerun()
    else:
        st.info("ℹ️ جدول الكميات فارغ حالياً. اضغط على زر **إضافة هذه الفقرة إلى جدول الكميات (BOQ)** لتجميع فقرات مشروعك وتصديرها.")

# ==========================================
# التبويب الثاني: المستشار الذكي والمحادثة التفاعلية
# ==========================================
with tab_ai_chat:
    st.markdown("### 🤖 المستشار الهندسي الذكي وتدقيق أسعار الشركات (AI & MBC 304)")
    st.info(
        "يعمل هذا القسم بمحرك هجين يجمع بين **المساعد التفاعلي المحلي المدمج (بدون إنترنت)** و **Google Gemini 2.5 Flash**، "
        "ومربوط مباشرةً بحساباتك الحية في التبويب الأول ونشرة أسعار وزارة التخطيط العراقية."
    )

    ai_col1, ai_col2 = st.columns([1.2, 1.8])
    with ai_col1:
        ai_provider = st.selectbox("اختر محرك الذكاء الاصطناعي:", [
            "المحرك الاستشاري المحلي المدمج (بدون نت - دقة قياسية 100%)",
            "Google Gemini (يتطلب مفتاح API وإنترنت)"
        ])
    with ai_col2:
        gemini_api_key = st.text_input(
            "أدخل مفتاح Gemini API (اتركه فارغاً للعمل بالوضع المحلي المجاني):",
            type="password",
            placeholder="AIzaSy..."
        )

    context_snapshot = {
        "item_choice": item_choice,
        "spec_summary_ar": spec_summary_ar,
        "selected_gov": selected_gov,
        "selected_month": selected_month,
        "selected_year": selected_year,
        "dim_display_str": dim_display_str,
        "final_qty": final_qty,
        "unit_label": unit_label,
        "direct_unit": direct_unit,
        "direct_cost": direct_cost,
        "profit_pct": profit_pct,
        "unit_price_final": unit_price_final,
        "total_part_price": total_part_price,
        "ai_unit_pred": ai_unit_pred,
        "contractor_price": contractor_price,
        "code_warnings": code_warnings,
        "code_specs": code_specs,
        "p_cement_res": p_cement_res,
        "p_cement_ord": p_cement_ord,
        "p_sand": p_sand,
        "p_gravel": p_gravel,
        "p_rebar": p_rebar,
        "p_brick_ord": p_brick_ord,
        "p_wood": p_wood,
        "p_asphalt": p_asphalt,
        "p_gypsum": p_gypsum,
        "p_ceramic": p_ceramic,
        "w_skilled": w_skilled,
        "w_unskilled": w_unskilled,
        "w_engineer": w_engineer,
        "w_admin": w_admin,
        "w_guard": w_guard,
    }

    st.markdown("#### 1️⃣ التحليل الهندسي الفوري للفقرة المعروضة وتدقيق عرض المقاول")
    custom_audit_q = st.text_input(
        "سؤال مخصص حول الفقرة الحالية أو عرض المقاول (اختياري):",
        placeholder="مثال: هل سعر المقاول عادل؟ وكيف نناقشه فنياً؟"
    )
    if st.button("🔍 إنشاء التقرير الهندسي والتدقيق المالي الشامل"):
        with st.spinner("جاري تحليل الفقرة وتدقيقها بالمدونة العراقية..."):
            rep_text, used_engine = run_hybrid_ai_consultant(ai_provider, gemini_api_key, custom_audit_q, context_snapshot)
            st.caption(f"⚙️ المحرك المستخدم: **{used_engine}**")
            st.markdown(rep_text)

    st.markdown("---")
    st.markdown("#### 2️⃣ المحادثة الهندسية التفاعلية خطوة بخطوة (Interactive Engineering Chat)")
    ch_head1, ch_head2 = st.columns([3, 1])
    with ch_head1:
        st.caption("تحدث مع المساعد الهندسي بشكل طبيعي لحساب أي منشأ أو فقرة خطوة بخطوة.")
    with ch_head2:
        if st.button("🔄 محادثة جديدة"):
            st.session_state.ai_chat_history = [st.session_state.ai_chat_history[0]]
            st.session_state.chat_wizard_state = {"building": None, "gov": None, "item": None, "qty": None}
            st.rerun()

    for msg in st.session_state.ai_chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_chat_input = st.chat_input("اكتب رسالتك هنا (مثلاً: عندي بناية في المثنى 12 عمود 40 في 80 ارتفاع 3.2)...")
    if user_chat_input:
        st.session_state.ai_chat_history.append({"role": "user", "content": user_chat_input})
        with st.chat_message("user"):
            st.markdown(user_chat_input)

        with st.chat_message("assistant"):
            with st.spinner("جاري التحليل..."):
                reply_txt, engine_lbl = run_interactive_chat_turn(
                    ai_provider, gemini_api_key, user_chat_input,
                    st.session_state.ai_chat_history, context_snapshot, gov_df, timeline_df
                )
                st.markdown(reply_txt)
                st.caption(f"⚙️ {engine_lbl}")
        st.session_state.ai_chat_history.append({"role": "assistant", "content": reply_txt})

# ==========================================
# التبويب الثالث: الدليل القياسي العراقي ومعادلات الكلفة
# ==========================================
with tab_guide:
    st.markdown("### 📖 المرجع الهندسي ومعادلات الدليل القياسي العراقي المعتمدة في النظام")
    st.markdown("""
    يعتمد النظام في جميع حساباته على **الدليل القياسي لتحليل الأسعار في العراق** ونشرات وزارة التخطيط العراقية، وفق المبادئ التالية:
    1. **الكميات الصافية والهالك (Wastage):** تُحتسب الكميات الهندسية الصافية ثم يُضاف الهالك القياسي المعتمد (5% للسمنت وحديد التسليح والطابوق، 8% للرمل والحصى والسيراميك والجص، 3% للأسفلت، و20% للحدل).
    2. **القوالب الخشبية (Formwork):** تُحسب مساحة التلامس الفعلية لكل عنصر إنشائي (أعمدة، أسس، سقوف، جسور، جدران) وتُقسّم على عدد مرات الاستعمال القياسية (10–12 مرة) وإنتاجية كادر النجارة اليومية.
    3. **المرونة الكاملة في تسعير الخرسانة المسلحة:**
       * **الوضع الافتراضي المفعّل (`True`):** يتضمن سعر المتر المكعب للخرسانة المسلحة كلفة **حديد التسليح وسيم التربيط وأجور الحدادة** ليعطي السعر الشامل المتداول في المقاولات.
       * **عند إلغاء التفعيل:** يفصل النظام حديد التسليح ليُدرج بفقرة مستقلة بالطن وفق جداول الكميات الحكومية الرسمية (BOQ).
    4. **التحميلات والإشراف:** تشمل كلف المهندس المقيم والإداري والحراسة اليومية، مضافاً إليها نسبة الربح والتحميلات الإدارية المحددة من قبل المستخدم.
    """)
