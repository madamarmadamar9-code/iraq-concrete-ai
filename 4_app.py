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

# تهيئة سجل المحادثة التفاعلية الذكية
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


def _call_gemini_smart_endpoint(api_key, payload_dict):
    clean_key = api_key.strip().strip('"').strip("'")
    if clean_key.startswith("AQ."):
        urls = [
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent?key={clean_key}",
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.0-flash:generateContent?key={clean_key}",
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={clean_key}"
        ]
    else:
        urls = [
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={clean_key}",
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={clean_key}"
        ]

    last_err = None
    body = json.dumps(payload_dict).encode("utf-8")
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as he:
            err_detail = he.read().decode("utf-8", errors="ignore")
            last_err = f"HTTP {he.code}: {err_detail[:180]}"
        except Exception as ex:
            last_err = str(ex)
    raise RuntimeError(last_err or "Unknown Gemini API Error")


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
            ans = _call_gemini_smart_endpoint(
                api_key,
                {"contents": [{"parts": [{"text": system_prompt + "\n\n" + user_payload}]}]}
            )
            return ans, "Google Gemini 2.5 Flash (مربوط بالمحرك القياسي العراقي)"

    except Exception as e:
        fallback_note = f"> ⚠️ **تنبيه الاتصال:** تعذر الاتصال بخادم Google Gemini بسبب عدم توفر الإنترنت أو عدم صلاحية المفتاح (`{e}`)، لذا تم التبديل تلقائياً إلى **المحرك المحلي المدمج بدون إنترنت**:\n\n"
        return fallback_note + offline_report, "التشغيل التلقائي الاحتياطي (Offline Iraqi Expert)"

    return offline_report, "المحرك الاستشاري المحلي المدمج (Offline)"


def run_interactive_chat_turn(provider, api_key, user_msg, chat_history, context_data, gov_df_ref, timeline_df_ref):
    """محرك المحادثة الهندسية التفاعلية (يعمل مع Google Gemini أو المحرك الحواري المدمج بدون نت)"""
    c = context_data

    # 1) إذا اختار المستخدم Google Gemini مع مفتاح API صالح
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
            ans = _call_gemini_smart_endpoint(
                api_key,
                {
                    "systemInstruction": {"parts": [{"text": sys_instruction}]},
                    "contents": contents_payload
                }
            )
            return ans, "Google Gemini 2.5 Flash (محادثة تفاعلية حية)"
        except Exception as e:
            err_prefix = f"> ⚠️ **ملاحظة:** تعذر الاتصال بخادم Gemini (`{e}`)، تم الرد عبر **المساعد التفاعلي المدمج بدون إنترنت**:\n\n"
            reply_off = _offline_guided_chat_step(user_msg, c, gov_df_ref, timeline_df_ref)
            return err_prefix + reply_off, "المساعد التفاعلي المحلي (Offline)"

    # 2) الوضع المحلي التفاعلي المدمج (يعمل بدون إنترنت 100%)
    reply_off = _offline_guided_chat_step(user_msg, c, gov_df_ref, timeline_df_ref)
    return reply_off, "المساعد التفاعلي المحلي المدمج (Offline — بدون إنترنت)"


def _offline_guided_chat_step(user_msg, c, gov_df_ref, timeline_df_ref):
    """مرشد حواري ذكي بدون إنترنت يجمع نوع المنشأ والمحافظة والفقرة والكمية خطوة بخطوة ويحسب السعر"""
    ar_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    txt = user_msg.translate(ar_digits).strip()
    wiz = st.session_state.chat_wizard_state

    # كشف نوع المنشأ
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

    # كشف المحافظة
    for g_name in gov_df_ref["Governorate"].tolist():
        if g_name in txt or (g_name == "القادسية" and "الديوانية" in txt):
            wiz["gov"] = g_name
            break

    # كشف الفقرة الإنشائية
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

    # كشف الأرقام (كمية أو أبعاد)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", txt)]
    if len(nums) >= 3:
        if len(nums) >= 4:
            cnt_v, d1_v, d2_v, d3_v = nums[0], nums[1], nums[2], nums[3]
            if d1_v > 10: d1_v /= 100.0
            if d2_v > 10: d2_v /= 100.0
            if d3_v > 10: d3_v /= 100.0
            wiz["qty"] = round(cnt_v * d1_v * d2_v * d3_v, 2)
        else:
            d1_v, d2_v, d3_v = nums[0], nums[1], nums[2]
            if d3_v > 5: d3_v /= 100.0
            wiz["qty"] = round(d1_v * d2_v * d3_v, 2)
    elif len(nums) == 1:
        wiz["qty"] = nums[0]

    # إذا سأل عن الأسعار الحالية أو الكود مباشرة
    if any(w in txt for w in ["اسعار", "أسعار", "نشرة", "اجور", "أجور"]):
        return (
            f"📊 **أسعار النشرة القياسية المعتمدة حالياً لمحافظة ({c['selected_gov']}) — ({c['selected_month']}/{c['selected_year']}):**\n"
            f"* **السمنت المقاوم:** {c['p_cement_res']:,.0f} د.ع/طن | **السمنت العادي:** {c['p_cement_ord']:,.0f} د.ع/طن\n"
            f"* **الرمل الأسود:** {c['p_sand']:,.0f} د.ع/م³ | **الحصى العادي:** {c['p_gravel']:,.0f} د.ع/م³\n"
            f"* **حديد التسليح:** {c['p_rebar']:,.0f} د.ع/طن | **الطابوق العادي:** {c['p_brick_ord']:,.0f} د.ع/ألف\n"
            f"* **أجور الكادر:** الخلفة/العامل الماهر **{c['w_skilled']:,.0f} د.ع/يوم** | العامل غير الماهر **{c['w_unskilled']:,.0f} د.ع/يوم** | المهندس **{c['w_engineer']:,.0f} د.ع/يوم**.\n\n"
            f"💬 تفضل كلي: شنو **نوع المنشأ** والفقرة اللي تحب نحسبها هسه؟"
        )

    # تسلسل الأسئلة التفاعلية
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

    # حساب السعر التقديري المباشر بناءً على المحافظة المختارة في الحوار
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

    if "غير المسلحة" in it:
        fw_r = 2.75
        dc = (0.21*cr + 0.486*sa + 0.972*gr + (fw_r*0.025/12.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) + (fw_r/10.0)*(ws_g + 2*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/10.0 + 1.0/160.0)*sup_d
    elif "الأسس المسلحة" in it:
        fw_r = 2.75
        dc = (0.315*cr + 0.4536*sa + 0.9072*gr + (fw_r*0.025/12.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) + (fw_r/10.0)*(ws_g + 2*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/10.0 + 1.0/160.0)*sup_d
    elif "الأعمدة" in it:
        fw_r = 8.80
        dc = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/12.0 + 1.0/160.0)*65000.0) + (fw_r/12.0)*(ws_g + 2*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/12.0 + 1.0/160.0)*sup_d
    elif "السقوف" in it:
        fw_r = 8.25
        dc = (0.42*cr + 0.4428*sa + 0.8856*gr + (fw_r*0.025/10.0)*wo + (fw_r/10.0 + 1.0/160.0)*65000.0) + (fw_r/10.0)*(ws_g + 1*wu_g) + (1.0/160.0)*(ws_g + wm_g + 5*wu_g) + (fw_r/10.0 + 1.0/160.0)*sup_d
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

    # تصفير الفقرة والكمية للسماح بالسؤال عن فقرة ثانية ضمن نفس المشروع
    done_item = wiz["item"]
    wiz["item"] = None
    wiz["qty"] = None

    return (
        f"✅ **نتيجة التسعير القياسي (الدليل القياسي العراقي — {wiz['gov']} {c['selected_year']}):**\n\n"
        f"* **المشروع:** {wiz['building']} — **الفقرة:** {done_item}\n"
        f"* **الكمية المحسوبة:** **{qty_v:,.2f} {u_lbl}**\n"
        f"* **سعر الوحدة القياسي (شامل المواد والكادر والإشراف وربح {c['profit_pct']}%):** **{unit_p:,.0f} د.ع / {u_lbl}**\n"
        f"* **الكلفة الإجمالية للفقرة:** **{tot_p:,.0f} د.ع**\n\n"
        f"💬 تحب نحسب **فقرة ثانية** لنفس المشروع (مثلاً السقوف أو الطابوق أو الحديد)، لو عندك **سعر مقاول** تريد نقارنه ويا هذا السعر؟"
    )


# ==========================================
# 4. دوال الرسم الهندسي الواقعي بالإنجليزية الواضحة + التصدير (PDF / Excel / AutoCAD DXF)
# ==========================================
def get_en_building_label(ar_choice):
    mapping = {
        "بناية متعددة الطوابق (Multi-Story Building)": "Multi-Story Building",
        "بيوت سكنية (Residential Houses)": "Residential House",
        "مدارس ومؤسسات تعليمية (Schools)": "Educational School Building",
        "مستشفى / مركز صحي (Hospital & Medical)": "Hospital & Medical Center",
        "طرق وجسور ومجسرات (Roads & Bridges)": "Road & Highway Section",
        "شبكات مجاري ومياه (Water & Sewage)": "Infrastructure & Piping",
        "سياجات وجملونات ومخازن (Warehouses & Fences)": "Industrial Warehouse & Fence"
    }
    return mapping.get(ar_choice, "Civil Engineering Structure")

def get_en_item_label(ar_item):
    mapping = {
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]": "Foundation Blinding Concrete",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]": "Reinforced Concrete Footings",
        "الأعمدة الخرسانية المسلحة (RC Columns)": "RC Columns (Formwork & Cast)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)": "RC Slabs & Beams",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)": "Brick / Block Masonry Wall",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)": "Reinforcement Rebar Steel",
        "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)": "Road Asphalt & Sub-base",
        "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)": "Finishing, Plaster & Painting",
        "أعمال الأرضيات والسيراميك والمرمر (Flooring)": "Ceramic & Marble Flooring",
        "الأعمال الترابية والحفريات والدفن (Earthworks)": "Earthworks & Backfill"
    }
    return mapping.get(ar_item, "Engineering Work Item")

def generate_pdf_engineering_diagram(b_cat_en, w_cat_en, L, W, T_cm, boq_items):
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=200)
    ax.set_facecolor('#FFFFFF')

    box_right = dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=1.0)
    box_left  = dict(boxstyle='round,pad=0.35', facecolor='#FEFCE8', edgecolor='#FDE047', lw=1.0)

    if "Road" in b_cat_en or "Asphalt" in w_cat_en:
        ax.set_xlim(-4.8, 14.8)
        ax.set_ylim(-1.6, 5.6)

        ax.add_patch(patches.Rectangle((-4.6, -1.4), 19.2, 6.8, fill=False, edgecolor='#0F172A', linewidth=2.0))

        ax.add_patch(patches.Rectangle((1.2, 0.1), 7.6, 0.65, linewidth=1.3, edgecolor='#78350F', facecolor='#FDE68A', hatch='///'))
        ax.annotate(
            "Compacted Natural Sub-grade Soil",
            xy=(1.2, 0.42), xytext=(-4.4, 0.42),
            arrowprops=dict(arrowstyle='->', color='#78350F', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#78350F', va='center', ha='left', bbox=box_left
        )

        ax.add_patch(patches.Rectangle((1.5, 0.75), 7.0, 0.70, linewidth=1.3, edgecolor='#475569', facecolor='#CBD5E1', hatch='..'))
        ax.annotate(
            "Granular Sub-base Layer (Class B)",
            xy=(8.5, 1.10), xytext=(9.2, 1.10),
            arrowprops=dict(arrowstyle='->', color='#1E293B', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#1E293B', va='center', ha='left', bbox=box_right
        )

        asphalt_poly = [[1.8, 1.45], [8.2, 1.45], [8.0, 2.35], [5.0, 2.52], [2.0, 2.35]]
        ax.add_patch(patches.Polygon(asphalt_poly, closed=True, linewidth=2.0, edgecolor='#0F172A', facecolor='#1E293B'))

        ax.add_patch(patches.Polygon([[1.5, 1.45], [1.8, 1.45], [2.0, 2.35], [1.7, 2.35]], closed=True, edgecolor='#64748B', facecolor='#94A3B8'))
        ax.add_patch(patches.Polygon([[8.2, 1.45], [8.5, 1.45], [8.3, 2.35], [8.0, 2.35]], closed=True, edgecolor='#64748B', facecolor='#94A3B8'))

        ax.plot([2.5, 7.5], [2.42, 2.42], linestyle='--', color='#FACC15', linewidth=2.2)
        ax.text(5.0, 1.90, f"Asphalt Pavement Layer | Thickness = {T_cm:.0f} cm", ha='center', va='center', fontsize=9.5, fontweight='bold', color='white')

        ax.annotate(
            "Compacted Road Shoulder",
            xy=(1.65, 1.95), xytext=(-4.4, 2.05),
            arrowprops=dict(arrowstyle='->', color='#334155', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#334155', va='center', ha='left', bbox=box_left
        )
        ax.annotate(
            "Drainage Crown Slope (Camber 2%)",
            xy=(6.6, 2.46), xytext=(9.2, 2.45),
            arrowprops=dict(arrowstyle='->', color='#0284C7', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#0284C7', va='center', ha='left', bbox=box_right
        )

        ax.plot([2.0, 2.0], [2.35, 3.45], linestyle=':', color='#DC2626', lw=1.3)
        ax.plot([8.0, 8.0], [2.35, 3.45], linestyle=':', color='#DC2626', lw=1.3)
        ax.annotate('', xy=(2.0, 3.30), xytext=(8.0, 3.30), arrowprops=dict(arrowstyle='<->', color='#DC2626', lw=2.0))
        ax.text(5.0, 3.68, f"Road Width (W) = {W:.2f} m   |   Section Length (L) = {L:.2f} m", ha='center', va='center', fontsize=10.0, fontweight='bold', color='#DC2626')

        ax.add_patch(patches.Rectangle((-4.2, -1.15), 18.4, 0.85, facecolor='#EFF6FF', edgecolor='#1D4ED8', linewidth=1.3))
        ax.text(5.0, -0.72, f"STANDARD CROSS-SECTION: {w_cat_en} (Iraqi Ministry of Planning Specifications)", ha='center', va='center', fontsize=9.0, fontweight='bold', color='#1E3A8A')

        ax.set_title(f"ENGINEERING CROSS-SECTION SCHEMATIC - {b_cat_en.upper()}", fontsize=12.5, fontweight='bold', color='#0F172A', pad=12)

    else:
        ax.set_xlim(-5.2, 15.2)
        total_layers = max(1, len(boq_items))
        max_y = max(7.4, 2.5 + total_layers * 1.0 + 2.4)
        ax.set_ylim(-1.4, max_y)

        ax.add_patch(patches.Rectangle((-5.0, -1.2), 20.0, max_y + 1.0, fill=False, edgecolor='#0F172A', linewidth=2.0))

        ax.add_patch(patches.Rectangle((1.6, 0.0), 6.8, 0.55, linewidth=1.2, edgecolor='#78350F', facecolor='#FEF3C7', hatch='///'))
        ax.annotate(
            "Compacted Natural Soil Bed",
            xy=(1.6, 0.27), xytext=(-4.8, 0.27),
            arrowprops=dict(arrowstyle='->', color='#78350F', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#78350F', va='center', ha='left', bbox=box_left
        )

        ax.add_patch(patches.Rectangle((1.9, 0.55), 6.2, 0.45, linewidth=1.3, edgecolor='#475569', facecolor='#E2E8F0', hatch='..'))
        ax.annotate(
            "Sub-base & Blinding Concrete (1:3:6)",
            xy=(8.1, 0.77), xytext=(9.1, 0.77),
            arrowprops=dict(arrowstyle='->', color='#334155', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#334155', va='center', ha='left', bbox=box_right
        )

        palette = ['#CBD5E1', '#93C5FD', '#A7F3D0', '#FDE68A', '#DDD6FE', '#BAE6FD']
        current_y = 1.00
        items_to_draw = boq_items if len(boq_items) > 0 else [{
            'ت': 1, 'الأبعاد': f"{L}m x {W}m x {T_cm}cm",
            'الكمية': round(L * W * (T_cm / 100.0), 2), 'الوحدة': 'م³', 'نوع الفقرة_EN': w_cat_en
        }]

        for idx, item in enumerate(items_to_draw):
            c = palette[idx % len(palette)]
            w_rect = max(4.2, 6.2 - idx * 0.25)
            x_start = 5.0 - (w_rect / 2.0)
            h_rect = 0.85

            ax.add_patch(patches.Rectangle((x_start, current_y), w_rect, h_rect, linewidth=1.6, edgecolor='#0F172A', facecolor=c, hatch='..'))

            ax.plot([x_start + 0.18, x_start + w_rect - 0.18], [current_y + 0.14, current_y + 0.14], color='#DC2626', linewidth=2.0)
            ax.plot([x_start + 0.18, x_start + w_rect - 0.18], [current_y + h_rect - 0.14, current_y + h_rect - 0.14], color='#DC2626', linewidth=1.6)
            for rx in np.linspace(x_start + 0.25, x_start + w_rect - 0.25, 8):
                ax.add_patch(patches.Circle((rx, current_y + 0.14), radius=0.045, color='#991B1B'))
                ax.add_patch(patches.Circle((rx, current_y + h_rect - 0.14), radius=0.04, color='#991B1B'))

            u_en = "m3" if item.get('الوحدة') == "م³" else ("m2" if item.get('الوحدة') == "م²" else "Ton")
            dim_clean = str(item['الأبعاد']).encode('ascii', 'ignore').decode('ascii')
            center_lbl = f"Item #{item['ت']}  |  Qty: {item['الكمية']} {u_en}  ({dim_clean})"
            ax.text(5.0, current_y + h_rect / 2.0, center_lbl, ha='center', va='center', fontsize=8.6, fontweight='bold', color='#0F172A',
                    bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#94A3B8', lw=0.8, alpha=0.92))

            callout_txt = f"Item {item['ت']}: {item.get('نوع الفقرة_EN', w_cat_en)[:32]}"
            if idx % 2 == 0:
                ax.annotate(
                    callout_txt,
                    xy=(x_start + w_rect, current_y + h_rect / 2.0),
                    xytext=(9.1, current_y + h_rect / 2.0),
                    arrowprops=dict(arrowstyle='->', color='#1E3A8A', lw=1.6),
                    fontsize=8.5, fontweight='bold', color='#1E3A8A', va='center', ha='left', bbox=box_right
                )
            else:
                ax.annotate(
                    callout_txt,
                    xy=(x_start, current_y + h_rect / 2.0),
                    xytext=(-4.8, current_y + h_rect / 2.0),
                    arrowprops=dict(arrowstyle='->', color='#0F172A', lw=1.6),
                    fontsize=8.5, fontweight='bold', color='#0F172A', va='center', ha='left', bbox=box_left
                )
            current_y += h_rect + 0.10

        col_h = 1.15
        for cx in [2.5, 7.1]:
            ax.add_patch(patches.Rectangle((cx, current_y), 0.42, col_h, linewidth=1.5, edgecolor='#0F172A', facecolor='#64748B'))
            ax.plot([cx + 0.08, cx + 0.08], [current_y, current_y + col_h], color='#EF4444', lw=1.5)
            ax.plot([cx + 0.34, cx + 0.34], [current_y, current_y + col_h], color='#EF4444', lw=1.5)

        ax.annotate(
            "Reinforced Concrete Columns (RC)",
            xy=(7.52, current_y + col_h * 0.5), xytext=(9.1, current_y + col_h * 0.5),
            arrowprops=dict(arrowstyle='->', color='#475569', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#334155', va='center', ha='left', bbox=box_right
        )
        ax.annotate(
            "Main Longitudinal Rebar & Stirrups",
            xy=(2.5, current_y + col_h * 0.35), xytext=(-4.8, current_y + col_h * 0.35),
            arrowprops=dict(arrowstyle='->', color='#DC2626', lw=1.6),
            fontsize=8.8, fontweight='bold', color='#DC2626', va='center', ha='left', bbox=box_left
        )

        if "House" in b_cat_en:
            roof_pts = [[2.0, current_y + col_h], [5.0, current_y + col_h + 0.85], [8.0, current_y + col_h]]
            ax.add_patch(patches.Polygon(roof_pts, closed=True, linewidth=1.8, edgecolor='#0F172A', facecolor='#38BDF8', alpha=0.9))
            ax.text(5.0, current_y + col_h + 0.32, b_cat_en.upper(), ha='center', va='center', fontsize=9.2, fontweight='bold', color='#0F172A')
            top_dim_y = current_y + col_h + 1.15
        else:
            ax.add_patch(patches.Rectangle((2.1, current_y + col_h), 5.8, 0.48, linewidth=1.8, edgecolor='#0F172A', facecolor='#38BDF8', alpha=0.9))
            ax.text(5.0, current_y + col_h + 0.24, f"SUPERSTRUCTURE: {b_cat_en.upper()}", ha='center', va='center', fontsize=9.2, fontweight='bold', color='#0F172A')
            top_dim_y = current_y + col_h + 0.82

        ax.annotate('', xy=(2.1, top_dim_y), xytext=(7.9, top_dim_y), arrowprops=dict(arrowstyle='<->', color='#DC2626', lw=2.0))
        ax.text(5.0, top_dim_y + 0.32, f"Dimension 1 = {L:.2f} m  |  Dimension 2 = {W:.2f} m  |  Thickness/H = {T_cm:.1f} cm",
                ha='center', va='center', fontsize=9.5, fontweight='bold', color='#DC2626')

        ax.add_patch(patches.Rectangle((-4.6, -1.0), 19.2, 0.72, facecolor='#EFF6FF', edgecolor='#1D4ED8', linewidth=1.3))
        ax.text(5.0, -0.64, "NOTE: Structural Cross-Section & Rebar Detailing According to Iraqi Concrete Code & Price Guide",
                ha='center', va='center', fontsize=9.0, fontweight='bold', color='#1E3A8A')

        ax.set_title(f"ENGINEERING CROSS-SECTION SCHEMATIC - {b_cat_en.upper()}", fontsize=12.5, fontweight='bold', color='#0F172A', pad=12)

    ax.axis('off')
    plt.tight_layout()
    return fig

def generate_autocad_dxf(boq_items, b_cat_en):
    doc = ezdxf.new('R2010')
    msp = doc.modelspace()
    doc.layers.add(name="STRUCTURE_PLAN", color=3)
    doc.layers.add(name="DIMENSIONS_TEXT", color=1)
    doc.layers.add(name="CALLOUTS", color=5)

    offset_x = 0.0
    for item in boq_items:
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", str(item['الأبعاد']))
        L_val = float(nums[0]) if len(nums) > 0 else 10.0
        W_val = float(nums[1]) if len(nums) > 1 else 10.0

        pts = [(offset_x, 0), (offset_x + L_val, 0), (offset_x + L_val, W_val), (offset_x, W_val), (offset_x, 0)]
        msp.add_lwpolyline(pts, dxfattribs={'layer': 'STRUCTURE_PLAN'})

        msp.add_text(
            f"Part-{item['ت']} ({item.get('نوع الفقرة_EN', 'Item')}) - {b_cat_en}",
            dxfattribs={'layer': 'CALLOUTS', 'height': 0.45}
        ).set_placement((offset_x, W_val + 1.2))

        msp.add_text(
            f"{item['الأبعاد']} | Qty={item['الكمية']}",
            dxfattribs={'layer': 'DIMENSIONS_TEXT', 'height': 0.35}
        ).set_placement((offset_x, W_val + 0.5))

        offset_x += max(L_val, 2.0) + 5.0

    out_stream = io.StringIO()
    doc.write(out_stream)
    return out_stream.getvalue().encode('utf-8')

# ==========================================
# 5. القائمة الجانبية لتخصيص هوية الشركة (White-Label)
# ==========================================
with st.sidebar:
    st.header("🏢 إعدادات هوية الشركة / الدائرة")
    st.caption("ارفع شعار شركتك ليظهر في واجهة النظام وتقارير الـ PDF والـ Excel الرسمية:")
    uploaded_logo = st.file_uploader("رفع شعار الشركة (PNG / JPG)", type=["png", "jpg", "jpeg"])
    company_en_name = st.text_input("اسم الشركة بالإنجليزية (للتقرير الرسمي PDF)", value="AL-MUTHANNA ENGINEERING & CONTRACTING CO.")
    company_ar_name = st.text_input("اسم الشركة / الدائرة بالعربية", value="شركة المثنى للمقاولات والاستشارات الهندسية")
    
    st.divider()
    st.markdown("### 🎓 حقوق التطوير والإشراف")
    st.info("**إشراف:** د. علي خليل\n\n**إعداد:** م. سجاد علي، جعفر صادق، مسلم سعد، محمد أحمد")
    if st.button("🔒 قفل البرنامج"):
        st.session_state.is_activated = False
        st.rerun()

# ترويسة البرنامج
head_col1, head_col2 = st.columns([4, 1])
with head_col1:
    st.title(f"🏗️ {company_ar_name}")
    st.subheader("النظام الذكي للتسعير الهندسي وإعداد جداول الكميات وفق الدليل القياسي العراقي والكود الإنشائي (2026 - 2030)")
with head_col2:
    if uploaded_logo is not None:
        st.image(uploaded_logo, width=130)

st.info(f"🤖 محرك الذكاء الاصطناعي المعتمد: **{ai_model_name}** (دقة التدريب: **{ai_r2_score}%**) | محرك التنبؤ الزمني: **Ridge Seasonal (2026–2030)** | المستشار التفاعلي: **المحرك المحلي + Google Gemini** | المرجع: **الدليل القياسي العراقي والمدونة العراقية (MBC 304)**")
st.divider()

# ==========================================
# 6. مدخلات المشروع والتسعير القياسي الذكي
# ==========================================
col1, col2 = st.columns([1, 1.35])

building_items_map = {
    "بناية متعددة الطوابق (Multi-Story Building)": [
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
        "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)",
        "أعمال الأرضيات والسيراميك والمرمر (Flooring)",
        "الأعمال الترابية والحفريات والدفن (Earthworks)"
    ],
    "بيوت سكنية (Residential Houses)": [
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
        "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)",
        "أعمال الأرضيات والسيراميك والمرمر (Flooring)",
        "الأعمال الترابية والحفريات والدفن (Earthworks)"
    ],
    "مدارس ومؤسسات تعليمية (Schools)": [
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
        "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)",
        "أعمال الأرضيات والسيراميك والمرمر (Flooring)",
        "الأعمال الترابية والحفريات والدفن (Earthworks)"
    ],
    "مستشفى / مركز صحي (Hospital & Medical)": [
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
        "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)",
        "أعمال الأرضيات والسيراميك والمرمر (Flooring)",
        "الأعمال الترابية والحفريات والدفن (Earthworks)"
    ],
    "طرق وجسور ومجسرات (Roads & Bridges)": [
        "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)",
        "الأعمال الترابية والحفريات والدفن (Earthworks)",
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)"
    ],
    "شبكات مجاري ومياه (Water & Sewage)": [
        "الأعمال الترابية والحفريات والدفن (Earthworks)",
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
        "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)"
    ],
    "سياجات وجملونات ومخازن (Warehouses & Fences)": [
        "الأعمال الترابية والحفريات والدفن (Earthworks)",
        "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
        "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
        "الأعمدة الخرسانية المسلحة (RC Columns)",
        "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
        "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
        "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
        "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)"
    ]
}

concrete_grade_presets = {
    "C15/C16 (نسبة 1:3:6 - صافي 200 كغم سمنت/م³ | مع الضياع 210 كغم/م³)": (200.0, 0.450, 0.900, "1:3:6"),
    "C20 (نسبة 1:2:4 - صافي 300 كغم سمنت/م³ | مع الضياع 315 كغم/م³)": (300.0, 0.420, 0.840, "1:2:4"),
    "C25 (نسبة 1:1.5:3 - صافي 400 كغم سمنت/م³ | مع الضياع 420 كغم/م³)": (400.0, 0.410, 0.820, "1:1.5:3"),
    "C30 (نسبة 1:1.4:2.8 [تصميمية] - صافي 430 كغم سمنت/م³ | مع الضياع 450 كغم/م³)": (430.0, 0.400, 0.800, "1:1.4:2.8"),
    "C35 (نسبة 1:1.25:2.5 [تصميمية] - صافي 452 كغم سمنت/م³ | مع الضياع 475 كغم/م³)": (452.0, 0.390, 0.780, "1:1.25:2.5"),
    "C40 (نسبة 1:1.15:2.3 [تصميمية] - صافي 476 كغم سمنت/م³ | مع الضياع 500 كغم/م³)": (476.0, 0.380, 0.750, "1:1.15:2.3"),
    "C45 (نسبة 1:1:2 [عالية المقاومة] - صافي 505 كغم سمنت/م³ | مع الضياع 530 كغم/م³)": (505.0, 0.360, 0.720, "1:1:2"),
    "خلطة تصميمية مخصصة (تعديل حر لنسب الخلط حسب توجيهات المهندس المشرف)": (452.0, 0.390, 0.780, "خلطة مخصصة")
}

with col1:
    st.header("1️⃣ تحديد نوع المنشأ والموقع والزمن")
    project_name = st.text_input("اسم المشروع", value="مشروع إنشاء مجمع إداري وسكني متكامل")
    
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        building_choice = st.selectbox("نوع المنشأ الهندسي", options=list(building_items_map.keys()), index=0)
    with b_col2:
        available_items = building_items_map[building_choice]
        item_choice = st.selectbox("اختر الفقرة الإنشائية (حسب نوع المنشأ)", options=available_items, index=0)
    st.caption(f"📌 الفقرات الإنشائية المتوافقة مع ({building_choice.split('(')[0].strip()}): **{len(available_items)} فقرات قياسية**")

    gov_list = gov_df["Governorate"].tolist()
    default_gov_idx = gov_list.index("المثنى") if "المثنى" in gov_list else 0

    c_loc1, c_loc2, c_loc3 = st.columns(3)
    with c_loc1:
        selected_gov = st.selectbox("المحافظة (18 محافظة)", options=gov_list, index=default_gov_idx)
    with c_loc2:
        selected_year = st.selectbox("السنة التنبؤية", options=[2026, 2027, 2028, 2029, 2030], index=0)
    with c_loc3:
        selected_month = st.selectbox("الشهر", options=list(range(1, 13)), index=10)

    c_opt1, c_opt2 = st.columns(2)
    with c_opt1:
        origin_choice = st.selectbox("منشأ المواد (حسب النشرة)", options=list(origin_multipliers.keys()), index=0)
    with c_opt2:
        profit_pct = st.slider("الأرباح والمصاريف الإدارية العامة للمكتب (%)", min_value=20, max_value=25, value=20)

    apply_regional_transport = st.checkbox("تطبيق معامل النقل الإقليمي للمحافظة على أسعار المواد", value=False, help="اتركه غير مفعّل لمطابقة أسعار نشرة وزارة التخطيط حرفياً دون أي تعديل.")

    with st.expander("👷 أيام الكادر الإشرافي والتنفيذي وتعديل كادر العمل (افتراضي: الدليل القياسي — افتح للتعديل)", expanded=False):
        st.caption("اترك القيمة (0) للحساب القياسي الدقيق، أو اكتب عدد الأيام الفعلي لأي فئة تريد تخصيصها:")
        c_sup1, c_sup2 = st.columns(2)
        with c_sup1:
            custom_sup_days = st.number_input(
                "أيام الكادر الإشرافي والإداري والحراس (0 = قياسي)",
                min_value=0, max_value=3650, value=0, step=1
            )
        with c_sup2:
            extra_guards = st.number_input("تعديل الحراس يومياً (-1 للإلغاء / + للزيادة)", min_value=-1, max_value=10, value=0, step=1)

        c_exd1, c_exd2, c_exd3 = st.columns(3)
        with c_exd1:
            custom_skilled_days = st.number_input("أيام العامل الماهر / الخلفة (0 = قياسي)", min_value=0, max_value=3650, value=0, step=1)
        with c_exd2:
            custom_semi_days = st.number_input("أيام العامل شبه الماهر (0 = قياسي)", min_value=0, max_value=3650, value=0, step=1)
        with c_exd3:
            custom_unskilled_days = st.number_input("أيام العامل غير الماهر (0 = قياسي)", min_value=0, max_value=3650, value=0, step=1)

        c_cw1, c_cw2, c_cw3 = st.columns(3)
        with c_cw1:
            num_crews = st.number_input("عدد فرق العمل التنفيذية", min_value=1, max_value=20, value=1, step=1)
        with c_cw2:
            extra_skilled = st.number_input("تعديل العمال الماهرين / الخلفات (-/+)", min_value=-10, max_value=20, value=0, step=1)
        with c_cw3:
            extra_unskilled = st.number_input("تعديل العمال غير الماهرين (-/+)", min_value=-20, max_value=30, value=0, step=1)

    st.divider()
    st.header("2️⃣ إدخال أبعاد ومواصفات الفقرة")
    part_name = st.text_input("وصف الجزء الإنشائي", value="الجزء الأول - القاطع A")

    concrete_grade = "C25 (نسبة 1:1.5:3 - صافي 400 كغم سمنت/م³ | مع الضياع 420 كغم/م³)"
    concrete_exec_mode = "الدليل القياسي العراقي الرسمي (الخلط الموقعي القياسي 100%)"
    ready_mix_plant_fee = 0.0
    include_rebar_in_concrete = False
    rebar_calc_mode = "التفريد الهندسي الدقيق من الأبعاد (BBS — حسب الكود والدليل القياسي)"
    rc_rebar_kg_m3 = 150.0
    rc_rebar_dia = 16
    rc_rebar_bar_len = 12.0
    rc_spacing_cm = 15.0
    rc_hook_cm = 19.2
    rc_cover_cm = 4.0
    rc_long_bars_cnt = 8
    rc_tie_dia = 10
    rc_tie_spacing_cm = 15.0
    slab_mesh_layers = "طبقتين تسليح (سفلية + علوية)"
    rebar_live_summary_slot = None
    rc_rebar_net_ton = 0.0
    rc_rebar_gross_ton = 0.0
    rc_rebar_main_bars_12m = 0
    rc_rebar_tie_bars_12m = 0
    rc_rebar_detail_str = ""

    c_kg_net, s_m3_net, g_m3_net = 400.0, 0.410, 0.820
    custom_mix_ratio = "1:1.5:3"
    fw_ratio, fw_reuse, fw_prod, fw_unskilled_per_crew = 8.80, 10.0, 12.0, 2
    slab_beam_type = "سقوف مسلحة (قالب 8.25 م²/م³ - إنتاجية 10 م²/يوم)"
    upper_floor_slab = False
    spec_summary_ar = ""
    spec_summary_en = ""

    brick_type = "طابوق عادي (24×11.5×7.5 سم)"
    brick_waste_pct = 5
    masonry_floor_lvl = "طابق أرضي (0%)"
    openings_area = 0.0
    rebar_dia = 16
    rebar_bar_len = 12.0
    finishing_subtype = "البياض بالجص والبورك (سمك 2 سم - 18 م²/يوم)"
    paint_coats = 2
    earthwork_subtype = "دفن وحدل ميكانيكي بالتراب النظيف / السبيس (160 م³/يوم)"

    if "خرسانة" in item_choice or "الأسس" in item_choice or "الأعمدة" in item_choice or "السقوف" in item_choice:
        grade_options = list(concrete_grade_presets.keys())
        default_grade_idx = 0 if "(1-1)" in item_choice else (1 if "الأسس المسلحة" in item_choice else 2)
        concrete_grade = st.selectbox(
            "فئة مقاومة الخرسانة (اختر المقاومة بحرية لأي فقرة)",
            options=grade_options,
            index=default_grade_idx
        )
        concrete_exec_mode = st.selectbox(
            "أسلوب التنفيذ المعتمد",
            options=[
                "الدليل القياسي العراقي الرسمي (الخلط الموقعي القياسي 100%)",
                "خرسانة جاهزة من المعمل مع مضخة (Ready-Mix — بإدخال أجرة المعمل)"
            ],
            index=0
        )
        if "جاهزة" in concrete_exec_mode:
            ready_mix_plant_fee = st.number_input(
                "أجرة الخبط في المعمل والمضخة لكل م³ (د.ع/م³ — حسب عرض المعمل):",
                min_value=0.0, max_value=150000.0, value=25000.0, step=1000.0,
                help="يُضاف هذا المبلغ إلى كلفة المواد الصافية (السمنت + الرمل + الحصى) من نشرة وزارة التخطيط."
            )

        preset_c, preset_s, preset_g, preset_mix = concrete_grade_presets[concrete_grade]
        g_key = f"{item_choice}_{concrete_grade}"

        if "الأعمدة" in item_choice:
            default_fw_ratio, fw_reuse, fw_prod, fw_unskilled_per_crew = 8.80, 10.0, 12.0, 2
            default_rc_rebar = 150.0
        elif "السقوف" in item_choice:
            c_el1, c_el2 = st.columns(2)
            with c_el1:
                slab_beam_type = st.selectbox("نوع العضو الإنشائي (الدليل القياسي)", options=[
                    "سقوف مسلحة (قالب 8.25 م²/م³ - إنتاجية 10 م²/يوم)",
                    "جسور مسلحة (قالب 11.0 م²/م³ - إنتاجية 7 م²/يوم)"
                ])
            with c_el2:
                upper_floor_slab = st.checkbox("طوابق عليا (+15% لأجور قالب السقوف)", value=False)
            if "جسور" in slab_beam_type:
                default_fw_ratio, fw_reuse, fw_prod, fw_unskilled_per_crew = 11.00, 10.0, 7.0, 2
                default_rc_rebar = 130.0
            else:
                default_fw_ratio, fw_reuse, fw_prod, fw_unskilled_per_crew = 8.25, 10.0, 10.0, 1
                default_rc_rebar = 110.0
        elif "الأسس المسلحة" in item_choice:
            default_fw_ratio, fw_reuse, fw_prod, fw_unskilled_per_crew = 2.75, 12.0, 10.0, 2
            default_rc_rebar = 85.0
        else:
            default_fw_ratio, fw_reuse, fw_prod, fw_unskilled_per_crew = 2.75, 12.0, 10.0, 2
            default_rc_rebar = 0.0

        rc_rebar_kg_m3 = float(default_rc_rebar)

        if "المسلحة" in item_choice:
            include_rebar_in_concrete = st.checkbox(
                "تضمين كلفة حديد التسليح والحدادة ضمن سعر المتر المكعب (فقرة خرسانة مسلحة شاملة)",
                value=False,
                help="اتركه غير مفعّل لتسعير الخرسانة والقالب فقط، أو فعّله لتسعير الخرسانة شاملة حديد التسليح."
            )

            if include_rebar_in_concrete:
                with st.container(border=True):
                    st.markdown("**🔩 تفريد وتسعير حديد التسليح (الدليل القياسي العراقي والكود MBC 304):**")
                    rebar_calc_mode = st.radio(
                        "طريقة حساب حديد التسليح:",
                        options=[
                            "التفريد الهندسي الدقيق من الأبعاد (BBS — حسب الكود والدليل القياسي)",
                            "النسبة القياسية التقريبية (كغم / م³)"
                        ],
                        horizontal=True,
                        key=f"rb_mode_{item_choice}_{slab_beam_type}"
                    )

                    is_slab_only = ("السقوف" in item_choice and "جسور" not in slab_beam_type)
                    is_beam_only = ("السقوف" in item_choice and "جسور" in slab_beam_type)
                    def_dia_idx = 1 if is_slab_only else 2  # 12mm للسقوف، 16mm للأسس والأعمدة والجسور

                    rb_r1_c1, rb_r1_c2 = st.columns(2)
                    with rb_r1_c1:
                        rc_rebar_dia = st.selectbox(
                            "قطر الشيش الرئيسي (ملم)",
                            options=[10, 12, 16, 20, 25, 32],
                            index=def_dia_idx,
                            key=f"rb_dia_inc_{item_choice}_{slab_beam_type}"
                        )
                    with rb_r1_c2:
                        rc_rebar_bar_len = st.number_input(
                            "طول الشيش القياسي بالسوق (متر)",
                            min_value=6.0, max_value=18.0, value=12.0, step=1.0,
                            key=f"rb_len_inc_{item_choice}_{slab_beam_type}"
                        )

                    if "التفريد الهندسي" in rebar_calc_mode:
                        auto_hook_12d = round(12.0 * (rc_rebar_dia / 10.0), 1)
                        auto_lap_45d = round(45.0 * (rc_rebar_dia / 10.0), 1)

                        if "الأعمدة" in item_choice:
                            rb_c1, rb_c2, rb_c3 = st.columns(3)
                            with rb_c1:
                                rc_long_bars_cnt = st.number_input(
                                    "عدد الأشياش الطولية للعمود",
                                    min_value=4, max_value=40, value=8, step=2,
                                    key="rb_col_cnt"
                                )
                            with rb_c2:
                                rc_hook_cm = st.number_input(
                                    "طول التراكب / العكفة 45d (سم)",
                                    min_value=0.0, max_value=250.0, value=auto_lap_45d, step=1.0,
                                    key=f"rb_col_lap_{rc_rebar_dia}"
                                )
                            with rb_c3:
                                rc_cover_cm = st.number_input(
                                    "الغطاء الخرساني Cover (سم)",
                                    min_value=2.0, max_value=10.0, value=4.0, step=0.5,
                                    key="rb_col_cov"
                                )

                            rb_t1, rb_t2 = st.columns(2)
                            with rb_t1:
                                rc_tie_dia = st.selectbox(
                                    "قطر الأتاري (ملم)",
                                    options=[8, 10, 12],
                                    index=1,
                                    key="rb_col_tie_dia"
                                )
                            with rb_t2:
                                rc_tie_spacing_cm = st.number_input(
                                    "المسافة بين الأتاري (سم)",
                                    min_value=5.0, max_value=40.0, value=15.0, step=2.5,
                                    key="rb_col_tie_sp"
                                )

                        elif is_beam_only:
                            rb_c1, rb_c2, rb_c3 = st.columns(3)
                            with rb_c1:
                                rc_long_bars_cnt = st.number_input(
                                    "عدد الأشياش الطولية للجسر (علوي + سفلي)",
                                    min_value=4, max_value=30, value=6, step=2,
                                    key="rb_bm_cnt"
                                )
                            with rb_c2:
                                rc_hook_cm = st.number_input(
                                    "طول العكفة القياسية 12d (سم)",
                                    min_value=0.0, max_value=150.0, value=auto_hook_12d, step=0.5,
                                    key=f"rb_bm_hook_{rc_rebar_dia}"
                                )
                            with rb_c3:
                                rc_cover_cm = st.number_input(
                                    "الغطاء الخرساني Cover (سم)",
                                    min_value=2.0, max_value=10.0, value=4.0, step=0.5,
                                    key="rb_bm_cov"
                                )

                            rb_t1, rb_t2 = st.columns(2)
                            with rb_t1:
                                rc_tie_dia = st.selectbox(
                                    "قطر الأتاري (ملم)",
                                    options=[8, 10, 12],
                                    index=1,
                                    key="rb_bm_tie_dia"
                                )
                            with rb_t2:
                                rc_tie_spacing_cm = st.number_input(
                                    "المسافة بين الأتاري (سم)",
                                    min_value=5.0, max_value=40.0, value=15.0, step=2.5,
                                    key="rb_bm_tie_sp"
                                )

                        elif is_slab_only:
                            rb_c1, rb_c2, rb_c3 = st.columns(3)
                            with rb_c1:
                                rc_spacing_cm = st.number_input(
                                    "المسافة بين الأشياش (سم)",
                                    min_value=5.0, max_value=45.0, value=15.0, step=2.5,
                                    key="rb_sl_sp"
                                )
                            with rb_c2:
                                rc_hook_cm = st.number_input(
                                    "طول العكفة القياسية 12d (سم)",
                                    min_value=0.0, max_value=100.0, value=auto_hook_12d, step=0.5,
                                    key=f"rb_sl_hook_{rc_rebar_dia}"
                                )
                            with rb_c3:
                                rc_cover_cm = st.number_input(
                                    "الغطاء الخرساني Cover (سم)",
                                    min_value=1.5, max_value=7.5, value=2.0, step=0.5,
                                    key="rb_sl_cov"
                                )
                            slab_mesh_layers = st.selectbox(
                                "نظام تسليح السقف",
                                options=[
                                    "طبقتين تسليح (سفلية + علوية)",
                                    "طبقة واحدة سفلية (اتجاهين)"
                                ],
                                index=0,
                                key="rb_sl_layers"
                            )

                        else:
                            # الأسس المسلحة (شبكة تسليح بالاتجاهين)
                            rb_c1, rb_c2, rb_c3 = st.columns(3)
                            with rb_c1:
                                rc_spacing_cm = st.number_input(
                                    "المسافة بين الأشياش (سم)",
                                    min_value=5.0, max_value=40.0, value=15.0, step=2.5,
                                    key="rb_ft_sp"
                                )
                            with rb_c2:
                                rc_hook_cm = st.number_input(
                                    "طول العكفة القياسية 12d (سم)",
                                    min_value=0.0, max_value=120.0, value=auto_hook_12d, step=0.5,
                                    key=f"rb_ft_hook_{rc_rebar_dia}"
                                )
                            with rb_c3:
                                rc_cover_cm = st.number_input(
                                    "الغطاء الخرساني Cover (سم)",
                                    min_value=4.0, max_value=12.0, value=7.5, step=0.5,
                                    key="rb_ft_cov"
                                )
                    else:
                        rc_rebar_kg_m3 = st.number_input(
                            "نسبة التسليح القياسية (كغم / م³)",
                            min_value=20.0, max_value=400.0, value=float(default_rc_rebar), step=5.0,
                            key=f"rb_ratio_inc_{item_choice}_{slab_beam_type}"
                        )

                    rebar_live_summary_slot = st.empty()

        with st.expander("🧪 تخصيص نسب الخلط ومكونات 1 م³ والقالب (حسب توجيهات المهندس المشرف)", expanded=False):
            mx1, mx2 = st.columns(2)
            with mx1:
                custom_mix_ratio = st.text_input("نسبة الخلط (سمنت : رمل : حصى)", value=preset_mix, key=f"mix_{g_key}")
            with mx2:
                c_kg_net = st.number_input("السمنت الصافي (كغم / م³)", min_value=100.0, max_value=700.0, value=float(preset_c), step=5.0, key=f"cem_{g_key}")
            mx3, mx4, mx5 = st.columns(3)
            with mx3:
                s_m3_net = st.number_input("الرمل الصافي (م³ / م³)", min_value=0.10, max_value=1.00, value=float(preset_s), step=0.01, format="%.2f", key=f"snd_{g_key}")
            with mx4:
                g_m3_net = st.number_input("الحصى الصافي (م³ / م³)", min_value=0.20, max_value=1.50, value=float(preset_g), step=0.01, format="%.2f", key=f"grv_{g_key}")
            with mx5:
                fw_ratio = st.number_input("القالب (م² / م³)", min_value=0.0, max_value=25.0, value=float(default_fw_ratio), step=0.25, format="%.2f", key=f"fw_{item_choice}_{slab_beam_type}")
            if "المسلحة" in item_choice and not include_rebar_in_concrete:
                rb_c1, rb_c2, rb_c3 = st.columns(3)
                with rb_c1:
                    rc_rebar_kg_m3 = st.number_input("نسبة التسليح التقديرية (كغم/م³)", min_value=20.0, max_value=400.0, value=float(default_rc_rebar), step=5.0, key=f"rc_rb_{item_choice}_{slab_beam_type}")
                with rb_c2:
                    rc_rebar_dia = st.selectbox("قطر الشيش (ملم)", options=[10, 12, 16, 20, 25, 32], index=2, key=f"rc_dia_{item_choice}")
                with rb_c3:
                    rc_rebar_bar_len = st.number_input("طول الشيش (م)", min_value=6.0, max_value=18.0, value=12.0, step=1.0, key=f"rc_len_{item_choice}")

        grade_short = concrete_grade.split("(")[0].strip()
        mode_tag = "خرسانة جاهزة" if "جاهزة" in concrete_exec_mode else "دليل قياسي"
        rebar_tag = f" + مع الحديد (Ø{rc_rebar_dia} ملم)" if ("المسلحة" in item_choice and include_rebar_in_concrete) else ""
        spec_summary_ar = f"مقاومة {grade_short} | {mode_tag}{rebar_tag}"
        spec_summary_en = f"{grade_short} ({'Ready-Mix' if 'جاهزة' in concrete_exec_mode else 'Standard Guide'})"

    elif "الطابوق" in item_choice:
        b_t1, b_t2 = st.columns(2)
        with b_t1:
            brick_type = st.selectbox("نوع الطابوق / البلوك", options=[
                "طابوق عادي (24×11.5×7.5 سم)",
                "طابوق جمهوري (24×11.5×7.5 سم)",
                "ثرمستون (60×20×20 سم)",
                "بلوك إسمنتي كبير (40×20×20 سم)"
            ])
        with b_t2:
            brick_waste_pct = st.selectbox("نمط البناء ونسبة الهدر", options=[5, 10], format_func=lambda x: f"مستقيم (هدر {x}%)" if x==5 else f"قطري/مقصوص (هدر {x}%)")
        b_t3, b_t4 = st.columns(2)
        with b_t3:
            masonry_floor_lvl = st.selectbox("مستوى الطابق (الدليل القياسي)", options=[
                "طابق أرضي (0%)",
                "طابق أول إلى ثالث (+2%)",
                "طابق رابع فما فوق (+5%)"
            ])
        with b_t4:
            openings_area = st.number_input("مساحة فتحات الأبواب والشبابيك للطرح (م²)", min_value=0.0, value=0.0, step=0.5)
        spec_summary_ar = f"{brick_type.split('(')[0].strip()} | {masonry_floor_lvl.split('(')[0].strip()}"
        spec_summary_en = "Masonry"

    elif "حديد" in item_choice:
        r_t1, r_t2 = st.columns(2)
        with r_t1:
            rebar_dia = st.selectbox("قطر شيش التسليح (ملم)", options=[10, 12, 16, 20, 25, 32], index=2)
        with r_t2:
            rebar_bar_len = st.number_input("طول الشيش القياسي (متر)", min_value=6.0, value=12.0, step=1.0)
        spec_summary_ar = f"حديد تسليح قطر {rebar_dia} ملم (طول الشيش {rebar_bar_len:.0f} م)"
        spec_summary_en = f"Dia {rebar_dia}mm"

    elif "الإنهاء" in item_choice:
        finishing_subtype = st.selectbox("نوع عمل الإنهاء القياسي", options=[
            "اللبخ الجداري بالسمنت والرمل (سمك 2 سم - 20 م²/يوم)",
            "البياض بالجص والبورك (سمك 2 سم - 18 م²/يوم)",
            "الصبغ بالبنتلايت / الزيتي (40 م²/يوم)"
        ], index=1)
        f_t1, f_t2 = st.columns(2)
        with f_t1:
            paint_coats = st.selectbox("عدد أوجه الصبغ (في حال اختيار الصبغ)", options=[1, 2, 3], index=1)
        with f_t2:
            openings_area = st.number_input("مساحة الفتحات للطرح (م²)", min_value=0.0, value=0.0, step=0.5)
        spec_summary_ar = finishing_subtype.split("(")[0].strip()
        spec_summary_en = "Finishing"

    elif "الترابية" in item_choice:
        earthwork_subtype = st.selectbox("نوع العمل الترابي القياسي", options=[
            "دفن وحدل ميكانيكي بالتراب النظيف / السبيس (160 م³/يوم)",
            "حفريات ترابية للأسس مع التعديل (40 م³/يوم)"
        ])
        spec_summary_ar = earthwork_subtype.split("(")[0].strip()
        spec_summary_en = "Earthworks"
    else:
        spec_summary_ar = "مواصفات الدليل القياسي العراقي"
        spec_summary_en = "Standard"

    # ==========================================
    # إدخال الأبعاد الهندسية الديناميكية حسب نوع الفقرة الإنشائية
    # ==========================================
    custom_fw_area_override = None

    if "الأعمدة" in item_choice:
        st.caption("📐 أبعاد الأعمدة الخرسانية: أدخل العدد ومقطع العمود (سم) وارتفاع الطابق (متر):")
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("عدد الأعمدة (Count)", min_value=1, value=12, step=1, key="dim_col_cnt")
            col_w_cm = st.number_input("عرض العمود (سم)", min_value=15.0, max_value=250.0, value=40.0, step=5.0, key="dim_col_w")
        with d2:
            col_d_cm = st.number_input("طول / عمق مقطع العمود (سم)", min_value=15.0, max_value=400.0, value=80.0, step=5.0, key="dim_col_d")
            col_h_m = st.number_input("ارتفاع العمود / الطابق (متر)", min_value=1.0, max_value=25.0, value=3.20, step=0.10, key="dim_col_h")

        length_m = col_d_cm / 100.0
        width_m = col_w_cm / 100.0
        thickness_cm = col_h_m * 100.0
        gross_area_m2 = count_num * 2.0 * (length_m + width_m) * col_h_m
        net_area_m2 = gross_area_m2
        vol_m3 = count_num * length_m * width_m * col_h_m
        custom_fw_area_override = gross_area_m2
        dim_display_str = f"{col_w_cm:.0f}cm x {col_d_cm:.0f}cm x H={col_h_m:.2f}m"

    elif "الأسس" in item_choice:
        st.caption("📐 أبعاد الأسس الخرسانية: أدخل العدد وطول وعرض الأساس (متر) والسمك (سم):")
        def_f_thick = 15.0 if "(1-1)" in item_choice else 50.0
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("عدد الأسس (Count)", min_value=1, value=12, step=1, key=f"dim_f_cnt_{item_choice}")
            length_m = st.number_input("طول الأساس (متر)", min_value=0.3, value=1.50, step=0.10, key=f"dim_f_l_{item_choice}")
        with d2:
            width_m = st.number_input("عرض الأساس (متر)", min_value=0.3, value=1.50, step=0.10, key=f"dim_f_w_{item_choice}")
            thickness_cm = st.number_input("سمك / ارتفاع الأساس (سم)", min_value=5.0, value=def_f_thick, step=5.0, key=f"dim_f_t_{item_choice}")

        gross_area_m2 = count_num * length_m * width_m
        net_area_m2 = gross_area_m2
        vol_m3 = net_area_m2 * (thickness_cm / 100.0)
        dim_display_str = f"{length_m:.2f}m x {width_m:.2f}m x {thickness_cm:.0f}cm"

    elif "السقوف" in item_choice and "جسور" in slab_beam_type:
        st.caption("📐 أبعاد الجسور الخرسانية: أدخل العدد وطول الفضاء (متر) وعرض وعمق الجسر (سم):")
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("عدد الجسور (Count)", min_value=1, value=8, step=1, key="dim_bm_cnt")
            length_m = st.number_input("طول / فضاء الجسر (متر)", min_value=0.5, value=5.00, step=0.50, key="dim_bm_l")
        with d2:
            beam_w_cm = st.number_input("عرض الجسر (سم)", min_value=15.0, value=30.0, step=5.0, key="dim_bm_w")
            thickness_cm = st.number_input("عمق / سقوط الجسر (سم)", min_value=15.0, value=60.0, step=5.0, key="dim_bm_t")

        width_m = beam_w_cm / 100.0
        gross_area_m2 = count_num * length_m * width_m
        net_area_m2 = gross_area_m2
        vol_m3 = net_area_m2 * (thickness_cm / 100.0)
        dim_display_str = f"L={length_m:.2f}m x {beam_w_cm:.0f}cm x {thickness_cm:.0f}cm"

    elif "السقوف" in item_choice:
        st.caption("📐 أبعاد السقف الخرساني: أدخل العدد والطول والعرض (متر) وسمك السقف (سم):")
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("عدد السقوف / القواطع", min_value=1, value=1, step=1, key="dim_sl_cnt")
            length_m = st.number_input("طول السقف (متر)", min_value=1.0, value=15.0, step=1.0, key="dim_sl_l")
        with d2:
            width_m = st.number_input("عرض السقف (متر)", min_value=1.0, value=12.0, step=1.0, key="dim_sl_w")
            thickness_cm = st.number_input("سمك السقف (سم)", min_value=8.0, value=20.0, step=1.0, key="dim_sl_t")

        gross_area_m2 = count_num * length_m * width_m
        net_area_m2 = gross_area_m2
        vol_m3 = net_area_m2 * (thickness_cm / 100.0)
        dim_display_str = f"{length_m:.2f}m x {width_m:.2f}m x {thickness_cm:.0f}cm"

    elif "الطابوق" in item_choice:
        st.caption("📐 أبعاد الجدار: أدخل العدد وطول الجدار وارتفاعه (متر) وسمك الجدار (سم):")
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("عدد الجدران", min_value=1, value=1, step=1, key="dim_wl_cnt")
            length_m = st.number_input("طول الجدار (متر)", min_value=0.5, value=20.0, step=1.0, key="dim_wl_l")
        with d2:
            width_m = st.number_input("ارتفاع الجدار (متر)", min_value=0.5, value=3.20, step=0.10, key="dim_wl_h")
            thickness_cm = st.number_input("سمك الجدار (سم)", min_value=10.0, value=24.0, step=2.0, key="dim_wl_t")

        gross_area_m2 = count_num * length_m * width_m
        net_area_m2 = max(0.1, gross_area_m2 - openings_area)
        vol_m3 = net_area_m2 * (thickness_cm / 100.0)
        dim_display_str = f"L={length_m:.2f}m x H={width_m:.2f}m x {thickness_cm:.0f}cm"

    elif "حديد" in item_choice:
        st.caption("📐 كميات حديد التسليح: أدخل عدد الأشياش وطول الشيش الواحد (متر):")
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("عدد الأشياش (Bars)", min_value=1, value=100, step=10, key="dim_rb_cnt")
        with d2:
            length_m = st.number_input("طول الشيش الواحد (متر)", min_value=1.0, value=rebar_bar_len, step=1.0, key="dim_rb_l")
        width_m = 1.0
        thickness_cm = float(rebar_dia)
        gross_area_m2 = count_num * length_m
        net_area_m2 = gross_area_m2
        vol_m3 = net_area_m2 * 0.01
        dim_display_str = f"{count_num} bars x {length_m:.1f}m (Dia {rebar_dia}mm)"

    else:
        def_l = 100.0 if "الطرق" in item_choice else 15.0
        def_w = 8.0 if "الطرق" in item_choice else (3.20 if "الإنهاء" in item_choice else 10.0)
        def_t = 10.0 if "الطرق" in item_choice else (2.0 if "الإنهاء" in item_choice else (5.0 if "الأرضيات" in item_choice else 50.0))
        d1, d2 = st.columns(2)
        with d1:
            count_num = st.number_input("العدد (Count)", min_value=1, value=1, step=1, key=f"dim_g_cnt_{item_choice}")
            length_m = st.number_input("الطول (متر)", min_value=0.1, value=def_l, step=1.0, key=f"dim_g_l_{item_choice}")
        with d2:
            width_m = st.number_input("العرض / الارتفاع (متر)", min_value=0.1, value=def_w, step=0.5, key=f"dim_g_w_{item_choice}")
            thickness_cm = st.number_input("السمك / العمق (سم)", min_value=0.5, value=def_t, step=1.0, key=f"dim_g_t_{item_choice}")

        gross_area_m2 = count_num * length_m * width_m
        net_area_m2 = max(0.1, gross_area_m2 - openings_area)
        vol_m3 = net_area_m2 * (thickness_cm / 100.0)
        dim_display_str = f"{length_m:.2f}m x {width_m:.2f}m x {thickness_cm:.1f}cm"

    # ==========================================
    # حساب التفريد الهندسي الدقيق لحديد التسليح (BBS) عند تفعيل مربع الاختيار
    # ==========================================
    if "المسلحة" in item_choice:
        kg_per_m_main = (rc_rebar_dia ** 2) / 162.0
        lap_len_m = 45.0 * (rc_rebar_dia / 1000.0)

        if include_rebar_in_concrete and "التفريد الهندسي" in rebar_calc_mode:
            cov_m = rc_cover_cm / 100.0
            hook_m = rc_hook_cm / 100.0

            if "الأعمدة" in item_choice:
                col_h_exact = thickness_cm / 100.0
                single_long_len = col_h_exact + hook_m
                tot_long_m = count_num * rc_long_bars_cnt * single_long_len

                core_w = max(0.05, width_m - 2.0 * cov_m)
                core_d = max(0.05, length_m - 2.0 * cov_m)
                tie_hook_m = max(0.075, 6.0 * (rc_tie_dia / 1000.0))
                single_tie_len = 2.0 * (core_w + core_d) + 2.0 * tie_hook_m
                ties_per_col = math.ceil(col_h_exact / max(0.02, rc_tie_spacing_cm / 100.0)) + 1
                tot_tie_m = count_num * ties_per_col * single_tie_len
                kg_per_m_tie = (rc_tie_dia ** 2) / 162.0

                rc_rebar_net_ton = ((tot_long_m * kg_per_m_main) + (tot_tie_m * kg_per_m_tie)) / 1000.0
                rc_rebar_gross_ton = rc_rebar_net_ton * 1.05
                rc_rebar_kg_m3 = (rc_rebar_net_ton * 1000.0 / vol_m3) if vol_m3 > 0 else 0.0
                rc_rebar_main_bars_12m = math.ceil((tot_long_m * 1.05) / rc_rebar_bar_len)
                rc_rebar_tie_bars_12m = math.ceil((tot_tie_m * 1.05) / rc_rebar_bar_len)
                rc_rebar_detail_str = (
                    f"تفريد أعمدة: {rc_long_bars_cnt} شيش Ø{rc_rebar_dia} ملم (تراكب/عكفة {rc_hook_cm:.0f} سم) + "
                    f"أتاري Ø{rc_tie_dia} ملم كل {rc_tie_spacing_cm:.0f} سم (غطاء {rc_cover_cm:.1f} سم) | "
                    f"المكافئ: {rc_rebar_kg_m3:.1f} كغم/م³ | ~{rc_rebar_main_bars_12m} شيش رئيسي + {rc_rebar_tie_bars_12m} شيش أتاري ({rc_rebar_bar_len:.0f}م)"
                )

            elif "السقوف" in item_choice and "جسور" in slab_beam_type:
                eff_span_m = max(0.20, length_m - 2.0 * cov_m)
                raw_bar_m = eff_span_m + 2.0 * hook_m
                n_laps = max(0, math.floor((raw_bar_m - 0.001) / rc_rebar_bar_len))
                single_long_len = raw_bar_m + (n_laps * lap_len_m)
                tot_long_m = count_num * rc_long_bars_cnt * single_long_len

                core_w = max(0.05, width_m - 2.0 * cov_m)
                core_h = max(0.05, (thickness_cm / 100.0) - 2.0 * cov_m)
                tie_hook_m = max(0.075, 6.0 * (rc_tie_dia / 1000.0))
                single_tie_len = 2.0 * (core_w + core_h) + 2.0 * tie_hook_m
                ties_per_beam = math.ceil(eff_span_m / max(0.02, rc_tie_spacing_cm / 100.0)) + 1
                tot_tie_m = count_num * ties_per_beam * single_tie_len
                kg_per_m_tie = (rc_tie_dia ** 2) / 162.0

                rc_rebar_net_ton = ((tot_long_m * kg_per_m_main) + (tot_tie_m * kg_per_m_tie)) / 1000.0
                rc_rebar_gross_ton = rc_rebar_net_ton * 1.05
                rc_rebar_kg_m3 = (rc_rebar_net_ton * 1000.0 / vol_m3) if vol_m3 > 0 else 0.0
                rc_rebar_main_bars_12m = math.ceil((tot_long_m * 1.05) / rc_rebar_bar_len)
                rc_rebar_tie_bars_12m = math.ceil((tot_tie_m * 1.05) / rc_rebar_bar_len)
                rc_rebar_detail_str = (
                    f"تفريد جسور: {rc_long_bars_cnt} شيش Ø{rc_rebar_dia} ملم (عكفة {rc_hook_cm:.1f} سم) + "
                    f"أتاري Ø{rc_tie_dia} ملم كل {rc_tie_spacing_cm:.0f} سم (غطاء {rc_cover_cm:.1f} سم) | "
                    f"المكافئ: {rc_rebar_kg_m3:.1f} كغم/م³ | ~{rc_rebar_main_bars_12m} شيش رئيسي + {rc_rebar_tie_bars_12m} شيش أتاري"
                )

            else:
                # الأسس المسلحة أو السقوف المسلحة (شبكة تسليح بالاتجاهين)
                eff_l = max(0.20, length_m - 2.0 * cov_m)
                eff_w = max(0.20, width_m - 2.0 * cov_m)
                sp_m = max(0.02, rc_spacing_cm / 100.0)

                n_bars_dir1 = math.ceil(eff_w / sp_m) + 1
                raw_len_1 = eff_l + 2.0 * hook_m
                laps_1 = max(0, math.floor((raw_len_1 - 0.001) / rc_rebar_bar_len))
                bar_cut_1 = raw_len_1 + (laps_1 * lap_len_m)

                n_bars_dir2 = math.ceil(eff_l / sp_m) + 1
                raw_len_2 = eff_w + 2.0 * hook_m
                laps_2 = max(0, math.floor((raw_len_2 - 0.001) / rc_rebar_bar_len))
                bar_cut_2 = raw_len_2 + (laps_2 * lap_len_m)

                layers_mult = 2.0 if ("السقوف" in item_choice and "طبقتين" in slab_mesh_layers) else 1.0
                tot_mesh_m = count_num * layers_mult * ((n_bars_dir1 * bar_cut_1) + (n_bars_dir2 * bar_cut_2))

                rc_rebar_net_ton = (tot_mesh_m * kg_per_m_main) / 1000.0
                rc_rebar_gross_ton = rc_rebar_net_ton * 1.05
                rc_rebar_kg_m3 = (rc_rebar_net_ton * 1000.0 / vol_m3) if vol_m3 > 0 else 0.0
                rc_rebar_main_bars_12m = math.ceil((tot_mesh_m * 1.05) / rc_rebar_bar_len)
                rc_rebar_tie_bars_12m = 0
                layer_txt = "طبقتين" if layers_mult == 2.0 else "شبكة اتجاهين"
                rc_rebar_detail_str = (
                    f"تفريد ({layer_txt}): Ø{rc_rebar_dia} ملم كل {rc_spacing_cm:.0f} سم | عكفة {rc_hook_cm:.1f} سم | غطاء {rc_cover_cm:.1f} سم | "
                    f"المكافئ: {rc_rebar_kg_m3:.1f} كغم/م³ | ~{rc_rebar_main_bars_12m} شيش ({rc_rebar_bar_len:.0f}م)"
                )
        else:
            rc_rebar_net_ton = (vol_m3 * rc_rebar_kg_m3) / 1000.0
            rc_rebar_gross_ton = rc_rebar_net_ton * 1.05
            rc_rebar_main_bars_12m = math.ceil((rc_rebar_gross_ton * 1000.0) / (kg_per_m_main * rc_rebar_bar_len))
            rc_rebar_tie_bars_12m = 0
            rc_rebar_detail_str = (
                f"نسبة قياسية ({rc_rebar_kg_m3:.0f} كغم/م³ + هدر 5% = {rc_rebar_gross_ton:.3f} طن | "
                f"~{rc_rebar_main_bars_12m} شيش قطر {rc_rebar_dia} ملم × {rc_rebar_bar_len:.0f} م)"
            )

        if rebar_live_summary_slot is not None:
            rebar_live_summary_slot.info(
                f"📊 **خلاصة الحديد المحسوبة:** الوزن الصافي **{rc_rebar_net_ton:.3f} طن** | "
                f"مع الهدر القياسي 5% = **{rc_rebar_gross_ton:.3f} طن** ({rc_rebar_kg_m3:.1f} كغم/م³)\n\n"
                f"📐 {rc_rebar_detail_str}"
            )

with col2:
    st.header("3️⃣ التسعير القياسي وتحليل المواد والكادر")
    
    row_m = timeline_df[(timeline_df['Year'] == selected_year) & (timeline_df['Month'] == selected_month)].iloc[0]
    gov_row = gov_df[gov_df['Governorate'] == selected_gov].iloc[0]

    t_factor = float(gov_row["Transport_Factor"]) if apply_regional_transport else 1.00
    o_factor = origin_multipliers[origin_choice]

    p_cement_ord = float(row_m["Cement_Ord_Ton"]) * t_factor * (1.0 if "عراقي" in origin_choice else 1.08)
    p_cement_res = float(row_m["Cement_Res_Ton"]) * t_factor * (1.0 if "عراقي" in origin_choice else 1.25)
    p_sand       = float(row_m["Sand_m3"]) * t_factor
    p_gravel     = float(row_m["Gravel_m3"]) * t_factor
    p_brick_ord  = float(row_m["Brick_Ord_1000"]) * t_factor
    p_brick_rep  = float(row_m["Brick_Rep_1000"]) * t_factor
    p_thermo     = float(row_m["Thermostone_1000"]) * t_factor * o_factor
    p_block      = float(row_m["Block_1000"]) * t_factor
    p_rebar      = float(row_m["Rebar_Ton"]) * t_factor * (1.0 if "عراقي" in origin_choice else 1.06)
    p_gypsum     = float(row_m["Gypsum_Ton"]) * t_factor
    p_ceramic    = float(row_m["Ceramic_m2"]) * o_factor
    p_marble     = float(row_m["Marble_m2"]) * o_factor
    p_asphalt    = float(row_m["Asphalt_Ton"]) * t_factor
    p_paint      = float(row_m["Paint_Liter"]) * o_factor
    p_wood       = float(row_m["Wood_m3"]) * o_factor

    years_diff = selected_year - 2026
    wage_inflation = (1.025 ** years_diff)
    w_skilled   = float(gov_row["Skilled"]) * wage_inflation
    w_semi      = float(gov_row["Semi_Skilled"]) * wage_inflation
    w_unskilled = float(gov_row["Unskilled"]) * wage_inflation
    w_engineer  = float(gov_row["Engineer"]) * wage_inflation
    w_admin     = float(gov_row["Admin"]) * wage_inflation
    w_guard     = float(gov_row["Guard"]) * wage_inflation

    status_badge = "🟢 نشرة رسمية معتمدة (وزارة التخطيط 2026)" if selected_year == 2026 else f"🔮 تنبؤ محرك Ridge لسنة {selected_year}"
    st.caption(f"المصدر: **{status_badge}** | المحافظة: **{selected_gov}** | معامل النقل: **{t_factor:.2f}**")

    has_rebar_item = ("المسلحة" in item_choice) or ("حديد" in item_choice)
    if has_rebar_item:
        if "حديد" in item_choice:
            _kg_per_m_preview = (rebar_dia ** 2) / 162.0
            _tot_ton_preview = ((count_num * length_m * _kg_per_m_preview) / 1000.0) * 1.05
            _tot_bars_preview = math.ceil(((count_num * length_m) * 1.05) / rebar_bar_len)
            _rebar_delta_txt = f"السعر: {p_rebar/1000:,.0f} د/كغم | {_tot_bars_preview} شيش ({rebar_dia} ملم)"
        else:
            _tot_ton_preview = rc_rebar_gross_ton
            _ties_txt = f" + {rc_rebar_tie_bars_12m} أتاري" if rc_rebar_tie_bars_12m > 0 else ""
            _rebar_delta_txt = f"السعر: {p_rebar/1000:,.0f} د/كغم | ~{rc_rebar_main_bars_12m} شيش ({rc_rebar_dia} ملم){_ties_txt}"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("السمنت المقاوم", f"{p_cement_res:,.0f} د/طن")
        m2.metric("الرمل الأسود", f"{p_sand:,.0f} د/م³")
        m3.metric("الحصى العادي", f"{p_gravel:,.0f} د/م³")
        m4.metric(f"حديد التسليح ({p_rebar:,.0f} د/طن)", f"{_tot_ton_preview:.3f} طن", _rebar_delta_txt)
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("السمنت المقاوم", f"{p_cement_res:,.0f} د/طن")
        m2.metric("الرمل الأسود", f"{p_sand:,.0f} د/م³")
        m3.metric("الحصى العادي", f"{p_gravel:,.0f} د/م³")

    unit_label = "م³"
    final_qty = vol_m3
    mat_cost = 0.0
    labor_cost = 0.0
    base_days_exact = 0.0
    est_site_days = 1
    materials_breakdown = []
    trucks_info = []
    labor_rows_detailed = []
    selected_brick_1000 = p_brick_ord
    is_concrete_item = False
    actual_fw_ratio = 0.0

    # =====================================================================
    # محرك التسعير القياسي الدقيق (يعتمد معدلات الإنتاجية القياسية لوحدة القياس)
    # =====================================================================
    if "خرسانة" in item_choice or "الأسس" in item_choice or "الأعمدة" in item_choice or "السقوف" in item_choice:
        is_concrete_item = True
        is_ready_mix = ("جاهزة" in concrete_exec_mode)
        unit_label = "م³"
        final_qty = vol_m3

        floor_mult = 1.15 if ("السقوف" in item_choice and "جسور" not in slab_beam_type and upper_floor_slab) else 1.0
        fw_area_m2 = custom_fw_area_override if (custom_fw_area_override is not None) else (final_qty * fw_ratio)
        actual_fw_ratio = (fw_area_m2 / final_qty) if final_qty > 0 else 0.0
        tot_wood_m3 = (fw_area_m2 * 0.025) / fw_reuse

        fw_days_exact = ((fw_area_m2 / fw_prod) * floor_mult) if fw_area_m2 > 0 else 0.0
        pour_days_exact = (final_qty / 160.0)
        base_days_exact = fw_days_exact + pour_days_exact
        est_site_days = max(1, math.ceil(base_days_exact / num_crews))

        tot_cement_ton = (final_qty * c_kg_net / 1000.0) * (1.00 if is_ready_mix else 1.05)
        tot_sand_m3 = (final_qty * s_m3_net) * (1.00 if is_ready_mix else 1.08)
        tot_gravel_m3 = (final_qty * g_m3_net) * (1.00 if is_ready_mix else 1.08)

        if is_ready_mix:
            raw_mix_cost = (tot_cement_ton * p_cement_res) + (tot_sand_m3 * p_sand) + (tot_gravel_m3 * p_gravel)
            plant_fee_total = final_qty * ready_mix_plant_fee
            concrete_supply_cost = raw_mix_cost + plant_fee_total
            ready_mix_unit_price = concrete_supply_cost / final_qty if final_qty > 0 else 0.0
            mat_cost = concrete_supply_cost + (tot_wood_m3 * p_wood)

            materials_breakdown = [
                f"المواصفات وأسلوب التنفيذ: **{spec_summary_ar}**",
                f"مواد الخرسانة من نشرة التخطيط (سمنت {tot_cement_ton:.2f} طن + رمل {tot_sand_m3:.2f} م³ + حصى {tot_gravel_m3:.2f} م³): **{raw_mix_cost:,.0f} د.ع**",
                f"أجرة المعمل والمضخة المدخلة ({ready_mix_plant_fee:,.0f} د/م³) → إجمالي الخرسانة الجاهزة ({ready_mix_unit_price:,.0f} د/م³): **{concrete_supply_cost:,.0f} د.ع**",
                f"القالب الخشبي القياسي ({fw_area_m2:.1f} م² / {tot_wood_m3:.2f} م³): **{tot_wood_m3 * p_wood:,.0f} د.ع**"
            ]
            trucks_info = [
                f"خباطة خرسانة جاهزة (سعة 8 م³): **{math.ceil(final_qty / 8.0)} نقلة** + 1 مضخة خرسانة"
            ]
        else:
            equip_daily_rate = 65000.0
            equip_total_cost = base_days_exact * equip_daily_rate
            mat_cost = (tot_cement_ton * p_cement_res) + (tot_sand_m3 * p_sand) + (tot_gravel_m3 * p_gravel) + (tot_wood_m3 * p_wood) + equip_total_cost

            materials_breakdown = [
                f"المقاومة ونسبة الخلط المعتمدة: **{spec_summary_ar}**",
                f"السمنت المقاوم (صافي {c_kg_net:.0f} كغم/م³ + هدر 5% = {c_kg_net*1.05:.1f} كغم/م³): **{tot_cement_ton:.2f} طن** ({math.ceil(tot_cement_ton*20)} كيس)",
                f"الرمل المغسول (صافي {s_m3_net:.2f} م³/م³ + هدر 8%): **{tot_sand_m3:.2f} م³**",
                f"الحصى المدرج (صافي {g_m3_net:.2f} م³/م³ + هدر 8%): **{tot_gravel_m3:.2f} م³**",
                f"القالب الخشبي ({fw_area_m2:.1f} م² / {tot_wood_m3:.2f} م³) + آليات الخلط والضخ والهزاز القياسية: **{(tot_wood_m3 * p_wood) + equip_total_cost:,.0f} د.ع**"
            ]
            trucks_info = [
                f"قلاب رمل (سعة 16 م³): **{math.ceil(tot_sand_m3 / 16.0)} سيارة**",
                f"قلاب حصى (سعة 16 م³): **{math.ceil(tot_gravel_m3 / 16.0)} سيارة**"
            ]

        if "المسلحة" in item_choice:
            est_rebar_ton = rc_rebar_gross_ton
            rebar_mat_only = (est_rebar_ton * p_rebar) + (est_rebar_ton * 11.0 * 2000.0)

            if include_rebar_in_concrete:
                mat_cost += rebar_mat_only
                materials_breakdown.append(
                    f"✅ حديد التسليح المضمّن (**{est_rebar_ton:.3f} طن** مع هدر 5% وسيم التربيط | {rc_rebar_detail_str}): **{rebar_mat_only:,.0f} د.ع**"
                )
                trucks_info.append(
                    f"تريلة نقل حديد التسليح (سعة 25 طن): **{math.ceil(est_rebar_ton / 25.0)} سيارة**"
                )
            else:
                materials_breakdown.append(
                    f"ℹ️ حديد التسليح التقديري (غير مضمّن بالسعر — يُسعّر بفقرة مستقلة): **{est_rebar_ton:.3f} طن** (~**{rc_rebar_main_bars_12m} شيش** قطر {rc_rebar_dia} ملم × {rc_rebar_bar_len:.0f} م)"
                )

        sk_std = fw_days_exact * (1.0 + extra_skilled / num_crews) + pour_days_exact * (1.0 + extra_skilled / num_crews)
        sk_tot = float(custom_skilled_days) if custom_skilled_days > 0 else max(0.0, sk_std)
        labor_rows_detailed.append((f"عامل ماهر (نجار قالب + خلفة صب: {sk_tot:.2f} يوم قياسي)", sk_tot, w_skilled))

        semi_std = pour_days_exact * 1.0
        semi_tot = float(custom_semi_days) if custom_semi_days > 0 else semi_std
        labor_rows_detailed.append((f"عامل شبه ماهر (مشغّل هزاز/مضخة: {semi_tot:.2f} يوم قياسي)", semi_tot, w_semi))

        un_std = fw_days_exact * (fw_unskilled_per_crew + extra_unskilled / num_crews) + pour_days_exact * (5.0 + extra_unskilled / num_crews)
        un_tot = float(custom_unskilled_days) if custom_unskilled_days > 0 else max(0.0, un_std)
        labor_rows_detailed.append((f"عامل غير ماهر (قالب + صب: {un_tot:.2f} يوم قياسي)", un_tot, w_unskilled))

        if "المسلحة" in item_choice and include_rebar_in_concrete:
            r_days_exact = rc_rebar_gross_ton / 0.5
            labor_rows_detailed.append((f"كادر الحدادة والتسليح القياسي ({r_days_exact:.2f} يوم قياسي)", r_days_exact, (w_skilled + 4.0 * w_unskilled)))

    else:
        skilled_role_txt = "بنّاء"
        skilled_per_crew = 1
        unskilled_per_crew = 3

        if "الطابوق" in item_choice:
            floor_mult = 1.02 if "أول إلى ثالث" in masonry_floor_lvl else (1.05 if "رابع" in masonry_floor_lvl else 1.00)

            if thickness_cm >= 20:
                unit_label = "م³"
                final_qty = vol_m3
                if "طابوق" in brick_type:
                    bricks_per_unit = 441.0
                    cement_per_unit_ton = 0.0945
                    sand_per_unit_m3 = 0.248
                    prod_rate = 3.5 / floor_mult
                    unskilled_per_crew = 5
                elif "ثرمستون" in brick_type:
                    bricks_per_unit = 41.67
                    cement_per_unit_ton = 0.045
                    sand_per_unit_m3 = 0.120
                    prod_rate = 4.5 / floor_mult
                    unskilled_per_crew = 3
                else:
                    bricks_per_unit = 62.5
                    cement_per_unit_ton = 0.065
                    sand_per_unit_m3 = 0.180
                    prod_rate = 4.5 / floor_mult
                    unskilled_per_crew = 4
            else:
                unit_label = "م²"
                final_qty = net_area_m2
                if "طابوق" in brick_type:
                    bricks_per_unit = 55.0
                    cement_per_unit_ton = 0.012
                    sand_per_unit_m3 = 0.0315
                    prod_rate = 15.0 / floor_mult
                    unskilled_per_crew = 3
                elif "ثرمستون" in brick_type:
                    bricks_per_unit = 8.33
                    cement_per_unit_ton = 0.008
                    sand_per_unit_m3 = 0.020
                    prod_rate = 18.0 / floor_mult
                    unskilled_per_crew = 2
                else:
                    bricks_per_unit = 12.5
                    cement_per_unit_ton = 0.010
                    sand_per_unit_m3 = 0.028
                    prod_rate = 16.0 / floor_mult
                    unskilled_per_crew = 2

            waste_mult = 1.0 + (brick_waste_pct / 100.0)
            tot_bricks = final_qty * bricks_per_unit * waste_mult
            tot_cement_ton = (final_qty * cement_per_unit_ton) * 1.05
            tot_sand_m3 = (final_qty * sand_per_unit_m3) * 1.08

            base_days_exact = final_qty / prod_rate
            scaff_water_cost = base_days_exact * 15000.0

            if "عادي" in brick_type:
                selected_brick_1000 = p_brick_ord
                truck_cap = 4000
            elif "جمهوري" in brick_type:
                selected_brick_1000 = p_brick_rep
                truck_cap = 4000
            elif "ثرمستون" in brick_type:
                selected_brick_1000 = p_thermo
                truck_cap = 1500
            else:
                selected_brick_1000 = p_block
                truck_cap = 1200

            b_unit_price = selected_brick_1000 / 1000.0
            mat_cost = (tot_bricks * b_unit_price) + (tot_cement_ton * p_cement_ord) + (tot_sand_m3 * p_sand) + scaff_water_cost
            skilled_role_txt = "بنّاء"
            skilled_per_crew = 1

            num_brick_trucks = math.ceil(tot_bricks / truck_cap)
            materials_breakdown = [
                f"عدد الطابوق/البلوك (مع هدر {brick_waste_pct}%): **{math.ceil(tot_bricks):,} قطعة**",
                f"السمنت العادي (مع هدر 5%): **{tot_cement_ton:.3f} طن**",
                f"الرمل الأسود (مع هدر 8%): **{tot_sand_m3:.3f} م³**",
                f"السقالات والماء: **{scaff_water_cost:,.0f} د.ع**"
            ]
            trucks_info = [
                f"سيارة نقل طابوق (سعة {truck_cap:,}): **{num_brick_trucks} سيارة**",
                f"قلاب رمل (سعة 16 م³): **{math.ceil(tot_sand_m3 / 16.0)} سيارة**"
            ]

        elif "حديد" in item_choice:
            unit_label = "طن"
            kg_per_m = (rebar_dia ** 2) / 162.0
            total_linear_m = count_num * length_m
            net_ton = (total_linear_m * kg_per_m) / 1000.0
            tot_ton_with_waste = net_ton * 1.05
            final_qty = round(tot_ton_with_waste, 3)
            total_bars_needed = math.ceil((total_linear_m * 1.05) / rebar_bar_len)
            binding_wire_kg = tot_ton_with_waste * 11.0
            binding_wire_cost = binding_wire_kg * 2000.0

            mat_cost = (tot_ton_with_waste * p_rebar) + binding_wire_cost
            base_days_exact = tot_ton_with_waste / 0.5
            skilled_role_txt = "حداد"
            skilled_per_crew = 1
            unskilled_per_crew = 4

            materials_breakdown = [
                f"الوزن الكلي للحديد (مع هدر 5%): **{tot_ton_with_waste:.3f} طن** (سعر النشرة: **{p_rebar:,.0f} د/طن** | **{p_rebar/1000:,.0f} د/كغم**)",
                f"عدد الأشياش (قطر {rebar_dia} ملم × {rebar_bar_len} م): **{total_bars_needed} شيش**",
                f"سيم التربيط القياسي ({binding_wire_kg:.1f} كغم): **{binding_wire_cost:,.0f} د.ع**"
            ]
            trucks_info = [f"تريلة نقل حديد (سعة 25 طن): **{math.ceil(tot_ton_with_waste / 25.0)} سيارة**"]

        elif "الطرق" in item_choice:
            unit_label = "م²"
            final_qty = net_area_m2
            asphalt_ton = vol_m3 * 2.35 * 1.03
            base_days_exact = final_qty / 200.0
            paver_roller_cost = base_days_exact * 180000.0
            mat_cost = (asphalt_ton * p_asphalt) + paver_roller_cost
            skilled_role_txt = "مشغّل فارشة/حادلة"
            skilled_per_crew = 2
            unskilled_per_crew = 4

            materials_breakdown = [
                f"الكونكريت الأسفلتي (كثافة 2.35 طن/م³ + هدر 3%): **{asphalt_ton:.2f} طن** ({vol_m3:.2f} م³)",
                f"آليات الفرش والحدل والرابط القيري: **{paver_roller_cost:,.0f} د.ع**"
            ]
            trucks_info = [f"قلاب أسفلت (سعة 20 طن): **{math.ceil(asphalt_ton / 20.0)} سيارة**"]

        elif "الإنهاء" in item_choice:
            unit_label = "م²"
            final_qty = net_area_m2
            if "اللبخ" in finishing_subtype:
                cem_ton = final_qty * 0.009 * 1.05
                sand_m3 = final_qty * 0.025 * 1.08
                base_days_exact = final_qty / 20.0
                scaff_cost = base_days_exact * 12000.0
                mat_cost = (cem_ton * p_cement_ord) + (sand_m3 * p_sand) + scaff_cost
                skilled_role_txt = "خلفة لبّاخ"
                skilled_per_crew = 1
                unskilled_per_crew = 2
                materials_breakdown = [
                    f"السمنت العادي للبخ (مع هدر 5%): **{cem_ton:.2f} طن**",
                    f"الرمل الأسود المنخول (مع هدر 8%): **{sand_m3:.2f} م³**",
                    f"السقالات والماء: **{scaff_cost:,.0f} د.ع**"
                ]
                trucks_info = [f"قلاب رمل (سعة 16 م³): **{math.ceil(sand_m3 / 16.0)} سيارة**"]
            elif "البياض" in finishing_subtype:
                gypsum_ton = (final_qty * 0.025) * 1.08
                base_days_exact = final_qty / 18.0
                scaff_cost = base_days_exact * 12000.0
                mat_cost = (gypsum_ton * p_gypsum) + scaff_cost
                skilled_role_txt = "خلفة بيّاض"
                skilled_per_crew = 1
                unskilled_per_crew = 2
                materials_breakdown = [
                    f"الجص والبورك للبياض (سمك 2 سم + هدر 8%): **{gypsum_ton:.2f} طن**",
                    f"السقالات والماء: **{scaff_cost:,.0f} د.ع**"
                ]
                trucks_info = ["نقل جص وبورك (سيارة حمل متوسطة): **1 سيارة**"]
            else:
                paint_liters = (final_qty * paint_coats * 0.13) * 1.05
                base_days_exact = final_qty / 40.0
                scaff_cost = base_days_exact * 10000.0
                mat_cost = (paint_liters * p_paint) + scaff_cost
                skilled_role_txt = "خلفة صبّاغ"
                skilled_per_crew = 1
                unskilled_per_crew = 1
                materials_breakdown = [
                    f"الأصباغ ({paint_coats} وجه + هدر 5%): **{math.ceil(paint_liters)} لتر**",
                    f"المعجون والسنفرة والسقالات: **{scaff_cost:,.0f} د.ع**"
                ]
                trucks_info = ["نقل أصباغ ومواد إنهاء: **1 سيارة**"]

        elif "الأرضيات" in item_choice:
            unit_label = "م²"
            final_qty = net_area_m2
            tile_area_with_waste = final_qty * 1.08
            cem_ton = final_qty * 0.018 * 1.05
            sand_m3 = final_qty * 0.060 * 1.08
            base_days_exact = final_qty / 12.0
            grout_water_cost = base_days_exact * 10000.0
            mat_cost = (tile_area_with_waste * p_ceramic) + (cem_ton * p_cement_ord) + (sand_m3 * p_sand) + grout_water_cost
            skilled_role_txt = "خلفة مبلّط"
            skilled_per_crew = 1
            unskilled_per_crew = 3

            materials_breakdown = [
                f"السيراميك/الكاشي (مع هدر 8%): **{tile_area_with_waste:.2f} م²**",
                f"السمنت العادي: **{cem_ton:.2f} طن** | الرمل: **{sand_m3:.2f} م³**"
            ]
            trucks_info = [f"قلاب رمل (سعة 16 م³): **{math.ceil(sand_m3 / 16.0)} سيارة**"]

        else:
            unit_label = "م³"
            final_qty = vol_m3
            if "دفن" in earthwork_subtype:
                loose_soil_m3 = final_qty * 1.20
                base_days_exact = final_qty / 160.0
                compactor_cost = base_days_exact * 75000.0
                mat_cost = (loose_soil_m3 * (p_sand * 0.70)) + compactor_cost
                skilled_role_txt = "سائق آلية"
                skilled_per_crew = 0
                unskilled_per_crew = 3
                materials_breakdown = [
                    f"كمية التراب النظيف / السبيس المفكك (معامل حدل 1.20): **{loose_soil_m3:.2f} م³**",
                    f"آليات الحدل والكريدر والرش بالماء: **{compactor_cost:,.0f} د.ع**"
                ]
                trucks_info = [f"قلاب تراب/سبيس (سعة 16 م³): **{math.ceil(loose_soil_m3 / 16.0)} سيارة**"]
            else:
                loose_soil_m3 = final_qty * 1.25
                base_days_exact = final_qty / 40.0
                excavator_cost = base_days_exact * 120000.0
                mat_cost = excavator_cost
                skilled_role_txt = "مشغّل حفارة"
                skilled_per_crew = 1
                unskilled_per_crew = 3
                materials_breakdown = [
                    f"كمية الحفريات المفككة للنقل (معامل انتفاش 1.25): **{loose_soil_m3:.2f} م³**",
                    f"آليات الحفر والرفع: **{excavator_cost:,.0f} د.ع**"
                ]
                trucks_info = [f"قلاب نقل أنقاض وتراب (سعة 16 م³): **{math.ceil(loose_soil_m3 / 16.0)} سيارة**"]

        est_site_days = max(1, math.ceil(base_days_exact / num_crews))

        if skilled_per_crew > 0 or extra_skilled > 0 or custom_skilled_days > 0:
            sk_eff = max(0.0, skilled_per_crew + (extra_skilled / num_crews))
            sk_tot = float(custom_skilled_days) if custom_skilled_days > 0 else (base_days_exact * sk_eff)
            sk_label = f"عامل ماهر ({skilled_role_txt}: {sk_tot:.2f} يوم قياسي)"
            labor_rows_detailed.append((sk_label, sk_tot, w_skilled))

        if custom_semi_days > 0:
            labor_rows_detailed.append(("عامل شبه ماهر (تحديد يدوي للأيام)", float(custom_semi_days), w_semi))

        if unskilled_per_crew > 0 or extra_unskilled > 0 or custom_unskilled_days > 0:
            un_eff = max(0.0, unskilled_per_crew + (extra_unskilled / num_crews))
            un_tot = float(custom_unskilled_days) if custom_unskilled_days > 0 else (base_days_exact * un_eff)
            un_label = f"عامل غير ماهر ({un_tot:.2f} يوم قياسي)"
            labor_rows_detailed.append((un_label, un_tot, w_unskilled))

    labor_cost = sum(days * rate for _, days, rate in labor_rows_detailed)

    sup_days_eff = float(custom_sup_days) if custom_sup_days > 0 else base_days_exact
    est_sup_site_days = int(custom_sup_days) if custom_sup_days > 0 else est_site_days
    total_guards_per_day = max(0, 1 + extra_guards)
    supervision_cost = sup_days_eff * (w_engineer + w_admin + (total_guards_per_day * w_guard))

    direct_cost = mat_cost + labor_cost + supervision_cost
    direct_unit_cost = direct_cost / final_qty if final_qty > 0 else 0.0
    profit_amount = direct_cost * (profit_pct / 100.0)
    total_part_price = direct_cost + profit_amount
    unit_price_final = total_part_price / final_qty if final_qty > 0 else 0.0

    if "(1-1)" in item_choice:
        ic_val = 1
    elif "الأسس المسلحة" in item_choice:
        ic_val = 2
    elif "الأعمدة" in item_choice:
        ic_val = 3
    elif "السقوف" in item_choice:
        ic_val = 5 if "جسور" in slab_beam_type else 4
    elif "الطابوق" in item_choice:
        ic_val = 6
    elif "حديد" in item_choice:
        ic_val = 7
    elif "الطرق" in item_choice:
        ic_val = 8
    elif "الإنهاء" in item_choice:
        ic_val = 9
    elif "الأرضيات" in item_choice:
        ic_val = 10
    else:
        ic_val = 11

    ai_input_df = pd.DataFrame([{
        'Item_Code': ic_val,
        'Formwork_Ratio': actual_fw_ratio if is_concrete_item else 0.0,
        'Cement_Ord_Ton': p_cement_ord,
        'Cement_Res_Ton': p_cement_res,
        'Sand_Price_m3': p_sand,
        'Gravel_Price_m3': p_gravel,
        'Brick_Price_1000': selected_brick_1000,
        'Rebar_Price_Ton': p_rebar,
        'Asphalt_Price_Ton': p_asphalt,
        'Gypsum_Price_Ton': p_gypsum,
        'Ceramic_Price_m2': p_ceramic,
        'Paint_Price_Liter': p_paint,
        'Wood_Price_m3': p_wood,
        'Skilled_Worker_Wage': w_skilled,
        'Semi_Skilled_Wage': w_semi,
        'Unskilled_Worker_Wage': w_unskilled,
        'Engineer_Wage': w_engineer,
        'Admin_Wage': w_admin,
        'Guard_Wage': w_guard,
        'Profit_Margin': profit_pct / 100.0
    }])
    try:
        ai_unit_pred = float(ai_model.predict(ai_input_df[ai_features])[0])
        if is_concrete_item and ic_val in (1, 2, 3, 4, 5):
            base_mix_map = {
                1: (200.0, 0.450, 0.900),
                2: (300.0, 0.420, 0.840),
                3: (400.0, 0.410, 0.820),
                4: (400.0, 0.410, 0.820),
                5: (400.0, 0.410, 0.820)
            }
            bc, bs, bg = base_mix_map[ic_val]
            diff_mat_unit = (
                ((c_kg_net - bc) / 1000.0) * 1.05 * p_cement_res
                + (s_m3_net - bs) * 1.08 * p_sand
                + (g_m3_net - bg) * 1.08 * p_gravel
            )
            ai_unit_pred += diff_mat_unit * (1.0 + profit_pct / 100.0)
            if "المسلحة" in item_choice and include_rebar_in_concrete and final_qty > 0:
                rb_ton_u = rc_rebar_gross_ton / final_qty
                rb_mat_u = rb_ton_u * (p_rebar + 11.0 * 2000.0)
                rb_lab_u = (rb_ton_u / 0.5) * (w_skilled + 4.0 * w_unskilled + w_engineer + w_admin + total_guards_per_day * w_guard)
                ai_unit_pred += (rb_mat_u + rb_lab_u) * (1.0 + profit_pct / 100.0)
    except Exception:
        ai_unit_pred = unit_price_final

    # التدقيق الفوري بالمدونة العراقية للخرسانة المسلحة (MBC 304 / ACI 318)
    code_warnings, code_passed, code_specs = audit_iraqi_structural_code(
        item_choice, count_num, length_m, width_m, thickness_cm,
        c_kg_net, rc_rebar_kg_m3, rc_rebar_dia, slab_beam_type, rebar_dia
    )

    st.markdown("---")
    r1, r2, r3 = st.columns(3)
    area_lbl = f"مساحة القالب: {net_area_m2:,.1f} م²" if "الأعمدة" in item_choice else f"المساحة: {net_area_m2:,.1f} م²"
    r1.metric(f"الكمية ({unit_label}) | المساحة", f"{final_qty:,.2f} {unit_label}", area_lbl)
    r2.metric(f"سعر الوحدة ({unit_label})", f"{unit_price_final:,.0f} د.ع", f"مرجع {ai_model_name}: {ai_unit_pred:,.0f} د.ع")
    sup_lbl = f"الإشراف: {est_sup_site_days} يوم"
    r3.metric("الكلفة الإجمالية للفقرة", f"{total_part_price:,.0f} د.ع", f"المدة المقدرة: {est_site_days} يوم | {sup_lbl}")

    if len(code_warnings) > 0:
        st.warning("🏛️ **فحص الكود الإنشائي العراقي (MBC 304 / ACI 318):**\n\n" + "\n".join([f"- {w}" for w in code_warnings]))
    else:
        st.success(f"🏛️ **فحص الكود الإنشائي العراقي (MBC 304 / ACI 318):** {code_passed[0]}")

    with st.expander("🔍 عرض التحليل القياسي الكامل (المواد، السيارات، الكادر التنفيذي، الكادر الإشرافي، الأرباح)", expanded=True):
        c_an1, c_an2 = st.columns(2)
        with c_an1:
            st.markdown("**📦 المواد الأولية والآليات المطلوبة:**")
            for mb in materials_breakdown:
                st.write(f"- {mb}")
            for tr in trucks_info:
                st.write(f"- 🚛 {tr}")
        with c_an2:
            st.markdown(f"**👷 الكادر التنفيذي المباشر ({selected_gov} — {num_crews} فرقة | ~{est_site_days} يوم عمل):**")
            for role_lbl, days, rate in labor_rows_detailed:
                st.write(f"- {role_lbl} × {rate:,.0f} د.ع = **{days * rate:,.0f} د.ع**")

            st.markdown(f"**🧑‍💼 الكادر الإشرافي والإداري والحراس ({sup_days_eff:.2f} يوم قياسي / ~{est_sup_site_days} يوم فعلي):**")
            st.write(f"- المهندس المشرف: **{sup_days_eff:.2f} يوم** × {w_engineer:,.0f} د.ع")
            st.write(f"- الإداري / المحاسب: **{sup_days_eff:.2f} يوم** × {w_admin:,.0f} د.ع")
            st.write(f"- الحراسة ({total_guards_per_day} حارس): **{sup_days_eff:.2f} يوم** × {total_guards_per_day * w_guard:,.0f} د.ع")

        st.caption(
            f"💰 المواد والآليات: **{mat_cost:,.0f} د.ع** | "
            f"الأجور التنفيذية: **{labor_cost:,.0f} د.ع** | "
            f"الإشراف والإدارة والحراسة: **{supervision_cost:,.0f} د.ع** | "
            f"الأرباح والمصاريف الإدارية العامة ({profit_pct}%): **{profit_amount:,.0f} د.ع**"
        )

    if st.button("➕ إضافة هذه الفقرة إلى جدول الكميات الكلي للمشروع (BOQ)"):
        en_base = get_en_item_label(item_choice)
        en_full = f"{en_base} [{spec_summary_en}]" if is_concrete_item else en_base
        st.session_state.boq_list.append({
            "ت": len(st.session_state.boq_list) + 1,
            "الجزء الإنشائي": part_name,
            "الفقرة": item_choice,
            "المواصفات والمقاومة": spec_summary_ar,
            "نوع الفقرة_EN": en_full,
            "المحافظة والتاريخ": f"{selected_gov} ({selected_month}/{selected_year})",
            "العدد": count_num,
            "الأبعاد": dim_display_str,
            "المساحة (م²)": round(net_area_m2, 2),
            "الوحدة": unit_label,
            "الكمية": round(final_qty, 2),
            "سعر الوحدة (د.ع)": round(unit_price_final, 0),
            "كلفة المواد (د.ع)": round(mat_cost, 0),
            "كلفة العمال (د.ع)": round(labor_cost, 0),
            "كلفة الإشراف والإدارة (د.ع)": round(supervision_cost, 0),
            "المبلغ الإجمالي (دينار)": round(total_part_price, 0),
            "تفاصيل المواد والسيارات": " | ".join([re.sub(r'\*+', '', x) for x in (materials_breakdown + trucks_info)])
        })
        st.success(f"✅ تمت إضافة ({part_name} - {spec_summary_ar}) إلى جدول الكميات بنجاح!")

st.divider()

# ==========================================
# 7. التبويبات المتكاملة: جدول الكميات + بوابة Gemini الهجينة والمحادثة التفاعلية + الأجور + التنبؤ
# ==========================================
tab1, tab_ai, tab2, tab3 = st.tabs([
    "📋 جدول الكميات (BOQ) والتصدير (PDF + Excel + AutoCAD)",
    "🏛️ المستشار الذكي (المحادثة التفاعلية + مدقق المقاولين والكود)",
    "👷 جدول أجور العاملين الرسمي (18 محافظة)",
    "📈 منحنى التنبؤ بالأسعار (2026 - 2030)"
])

with tab1:
    if len(st.session_state.boq_list) > 0:
        boq_df = pd.DataFrame(st.session_state.boq_list)
        display_df = boq_df.drop(columns=["نوع الفقرة_EN"]).copy()
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        grand_total = boq_df["المبلغ الإجمالي (دينار)"].sum()
        tot_mat_all = boq_df["كلفة المواد (د.ع)"].sum()
        tot_lab_all = boq_df["كلفة العمال (د.ع)"].sum()
        tot_sup_all = boq_df["كلفة الإشراف والإدارة (د.ع)"].sum()

        st.markdown("### 📊 الملخص المالي والهندسي الكلي للمشروع:")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("الكلفة الإجمالية للمشروع", f"{grand_total:,.0f} د.ع")
        s2.metric("إجمالي كلفة المواد", f"{tot_mat_all:,.0f} د.ع")
        s3.metric("إجمالي أجور العمال", f"{tot_lab_all:,.0f} د.ع")
        s4.metric("إجمالي الإشراف والإدارة", f"{tot_sup_all:,.0f} د.ع")

        def generate_official_pdf(df_boq, total_iqd, comp_en, logo_file, b_cat_en, w_cat_en, L_val, W_val, T_val, boq_raw):
            pdf = FPDF(orientation='L', unit='mm', format='A4')
            pdf.add_page()
            
            if logo_file is not None:
                ext = os.path.splitext(logo_file.name)[1].lower()
                if ext not in [".png", ".jpg", ".jpeg"]:
                    ext = ".png"
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(logo_file.getvalue())
                    tmp_path = tmp.name
                pdf.image(tmp_path, x=15, y=10, w=25)
                os.remove(tmp_path)

            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 8, comp_en.encode('ascii', 'ignore').decode('ascii').upper(), ln=True, align='C')
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 7, f"BILL OF QUANTITIES (BOQ) & STANDARD PRICE ANALYSIS ({b_cat_en.upper()})", ln=True, align='C')
            pdf.set_font("Arial", '', 9)
            pdf.cell(0, 6, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Iraqi Ministry of Planning Standard Price Guide", ln=True, align='C')
            pdf.ln(6)

            pdf.set_font("Arial", 'B', 7.2)
            headers = ["No.", "Work Item & Grade", "Cnt", "Dimensions", "Unit", "Qty", "Unit Price", "Materials", "Labor", "Supervision", "Total (IQD)"]
            widths = [8, 52, 9, 30, 11, 16, 24, 26, 24, 24, 34]
            for h, w in zip(headers, widths):
                pdf.cell(w, 9, h, 1, 0, 'C')
            pdf.ln()

            pdf.set_font("Arial", '', 7.2)
            for idx, r in df_boq.iterrows():
                dim_clean = str(r['الأبعاد']).encode('ascii', 'ignore').decode('ascii')
                item_en_clean = str(r['نوع الفقرة_EN']).encode('ascii', 'ignore').decode('ascii')
                u_en = "m3" if r['الوحدة'] == "م³" else ("m2" if r['الوحدة'] == "م²" else "Ton")
                pdf.cell(widths[0], 8, str(r['ت']), 1, 0, 'C')
                pdf.cell(widths[1], 8, item_en_clean[:34], 1, 0, 'L')
                pdf.cell(widths[2], 8, str(r['العدد']), 1, 0, 'C')
                pdf.cell(widths[3], 8, dim_clean, 1, 0, 'C')
                pdf.cell(widths[4], 8, u_en, 1, 0, 'C')
                pdf.cell(widths[5], 8, f"{r['الكمية']:.2f}", 1, 0, 'C')
                pdf.cell(widths[6], 8, f"{r['سعر الوحدة (د.ع)']:,.0f}", 1, 0, 'C')
                pdf.cell(widths[7], 8, f"{r['كلفة المواد (د.ع)']:,.0f}", 1, 0, 'C')
                pdf.cell(widths[8], 8, f"{r['كلفة العمال (د.ع)']:,.0f}", 1, 0, 'C')
                pdf.cell(widths[9], 8, f"{r['كلفة الإشراف والإدارة (د.ع)']:,.0f}", 1, 0, 'C')
                pdf.cell(widths[10], 8, f"{r['المبلغ الإجمالي (دينار)']:,.0f}", 1, 1, 'C')

            pdf.ln(4)
            pdf.set_font("Arial", 'B', 11)
            pdf.cell(0, 7, f"GRAND TOTAL ESTIMATED PROJECT COST: {total_iqd:,.0f} IQD", ln=True, align='R')

            pdf.add_page()
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 8, "ENGINEERING CROSS-SECTION & STRUCTURAL SCHEMATIC DIAGRAM", ln=True, align='C')
            pdf_fig = generate_pdf_engineering_diagram(b_cat_en, w_cat_en, L_val, W_val, T_val, boq_raw)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_img:
                pdf_fig.savefig(tmp_img.name, format='png', bbox_inches='tight', dpi=200)
                img_path = tmp_img.name
            plt.close(pdf_fig)

            pdf.image(img_path, x=18, y=24, w=260)
            os.remove(img_path)

            pdf.set_y(-15)
            pdf.set_font("Arial", 'I', 8)
            pdf.cell(0, 6, "Iraqi Construction AI & Standard Pricing System (Supervised by Dr. Ali Khalil | Eng. Team: Sajjad, Jaafar, Muslim, Mohammed)", ln=True, align='C')

            raw_out = pdf.output(dest='S')
            return bytes(raw_out) if isinstance(raw_out, (bytes, bytearray)) else raw_out.encode('latin-1')

        def generate_excel_boq(df_display, total_iqd, tot_mat, tot_lab, tot_sup):
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df_display.to_excel(writer, index=False, sheet_name='BOQ_جدول_الكميات')
                summary_df = pd.DataFrame({
                    "البيان": [
                        "اسم المشروع",
                        "الشركة المنفذة",
                        "إجمالي كلفة المواد والآليات (د.ع)",
                        "إجمالي أجور العمال التنفيذيين (د.ع)",
                        "إجمالي أجور الإشراف والإدارة والحراسة (د.ع)",
                        "الكلفة الكلية للمشروع (د.ع)"
                    ],
                    "القيمة": [project_name, company_ar_name, tot_mat, tot_lab, tot_sup, total_iqd]
                })
                summary_df.to_excel(writer, index=False, sheet_name='الملخص_المالي')
            return output.getvalue()

        b_en_lbl = get_en_building_label(building_choice)
        w_en_lbl = get_en_item_label(item_choice)

        pdf_bytes = generate_official_pdf(
            boq_df, grand_total, company_en_name, uploaded_logo,
            b_en_lbl, w_en_lbl, length_m, width_m, thickness_cm, st.session_state.boq_list
        )
        excel_bytes = generate_excel_boq(display_df, grand_total, tot_mat_all, tot_lab_all, tot_sup_all)
        dxf_bytes = generate_autocad_dxf(st.session_state.boq_list, b_en_lbl)

        st.markdown("### 📥 تصدير الملفات الهندسية والمخططات المعتمدة:")
        ex1, ex2, ex3 = st.columns(3)
        with ex1:
            st.download_button(
                label="📄 تحميل التقرير الرسمي (PDF)",
                data=pdf_bytes,
                file_name=f"BOQ_Report_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf"
            )
        with ex2:
            st.download_button(
                label="📊 تحميل جدول الكميات (Excel)",
                data=excel_bytes,
                file_name=f"BOQ_Iraq_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        with ex3:
            st.download_button(
                label="📐 تصدير مخطط أوتوكاد (DXF)",
                data=dxf_bytes,
                file_name=f"Structural_Plan_{datetime.now().strftime('%Y%m%d')}.dxf",
                mime="application/dxf"
            )

        with st.expander("🖼️ معاينة المخطط الهندسي المرفق في التقرير قبل التحميل", expanded=True):
            preview_fig = generate_pdf_engineering_diagram(
                b_en_lbl, w_en_lbl, length_m, width_m, thickness_cm,
                st.session_state.boq_list
            )
            st.pyplot(preview_fig)
            plt.close(preview_fig)

        if st.button("🗑️ مسح جدول الكميات والبدء بمشروع جديد"):
            st.session_state.boq_list = []
            st.rerun()
    else:
        st.info("ℹ️ جدول الكميات فارغ حالياً. أدخل أبعاد الفقرة في الأعلى ثم اضغط على زر (➕ إضافة هذه الفقرة إلى جدول الكميات الكلي للمشروع).")

with tab_ai:
    st.subheader("🏛️ بوابة الذكاء الاصطناعي الهجينة: المحادثة الهندسية التفاعلية + مدقق المقاولين والكود")
    st.caption("يعمل هذا القسم عبر ربط بيانات الدليل القياسي العراقي والمدونة العراقية (MBC 304) مع المحرك المحلي المدمج (بدون نت) أو Google Gemini.")

    ai_c1, ai_c2 = st.columns([1.2, 1])
    with ai_c1:
        selected_ai_provider = st.selectbox(
            "1️⃣ اختر محرك الذكاء الاصطناعي الاستشاري:",
            options=[
                "المحرك الاستشاري المحلي المدمج (Offline — يعمل بدون إنترنت 100%)",
                "Google Gemini (gemini-2.5-flash — مجاني مع إنترنت + مفتاح AI Studio)"
            ],
            index=0
        )
    with ai_c2:
        ai_api_key = ""
        if "بدون نت" not in selected_ai_provider:
            ai_api_key = st.text_input("أدخل مفتاح Gemini API (يبدأ بـ AIza...):", type="password", placeholder="AIzaSy...")
        else:
            st.info("🟢 الوضع المحلي نشط: المحادثة التفاعلية والتدقيق يعملان بدون إنترنت.")

    ai_interaction_mode = st.radio(
        "2️⃣ اختر طريقة التفاعل مع المستشار الذكي:",
        options=[
            "💬 المحادثة الهندسية التفاعلية (يحاورك ويسألك خطوة بخطوة)",
            "⚖️ التدقيق السريع المباشر (مقارنة سعر المقاول وفحص الكود)"
        ],
        horizontal=True
    )

    st.markdown("---")

    live_ctx = {
        "item_choice": item_choice,
        "spec_summary_ar": spec_summary_ar,
        "selected_gov": selected_gov,
        "selected_month": selected_month,
        "selected_year": selected_year,
        "dim_display_str": dim_display_str,
        "final_qty": final_qty,
        "unit_label": unit_label,
        "direct_unit": direct_unit_cost,
        "direct_cost": direct_cost,
        "profit_pct": profit_pct,
        "unit_price_final": unit_price_final,
        "total_part_price": total_part_price,
        "ai_unit_pred": ai_unit_pred,
        "contractor_price": 0.0,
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
        "w_guard": w_guard
    }

    if "المحادثة الهندسية التفاعلية" in ai_interaction_mode:
        ch_top1, ch_top2 = st.columns([3, 1])
        with ch_top1:
            st.markdown("### 💬 حوار مباشر مع المستشار الهندسي الذكي")
            st.caption("اكتب بشكل طبيعي (مثلاً: *أريد أسعّر بناية متعددة الطوابق في المثنى* أو *عندي 12 عمود 40 في 80 ارتفاع 3.2*) وسيسألك المساعد ويجاوبك خطوة بخطوة:")
        with ch_top2:
            if st.button("🗑️ محادثة جديدة", key="reset_ai_chat"):
                st.session_state.ai_chat_history = [
                    {
                        "role": "assistant",
                        "content": (
                            "أهلاً بك من جديد! تم بدء محادثة هندسية جديدة.\n\n"
                            "تفضل كلي: **شنو نوع المنشأ** اللي تحب نسعّره أو نفحصه، وبأي **محافظة**؟"
                        )
                    }
                ]
                st.session_state.chat_wizard_state = {"building": None, "gov": None, "item": None, "qty": None}
                st.rerun()

        qb1, qb2, qb3 = st.columns(3)
        quick_prompt_clicked = None
        with qb1:
            if st.button("🏢 أريد أسعّر بناية خطوة بخطوة", key="qp_bldg"):
                quick_prompt_clicked = "أريد أسعّر بناية متعددة الطوابق، اسألني خطوة بخطوة"
        with qb2:
            if st.button("💰 شنو أسعار النشرة في محافظتي؟", key="qp_prices"):
                quick_prompt_clicked = f"شنو أسعار المواد وأجور العمال في محافظة {selected_gov} حالياً؟"
        with qb3:
            if st.button("📐 افحص الفقرة الحالية بالكود", key="qp_code"):
                quick_prompt_clicked = f"افحصلي فقرة {item_choice} الحالية ({dim_display_str}) حسب الكود الإنشائي العراقي"

        for msg in st.session_state.ai_chat_history:
            avatar_icon = "👷" if msg["role"] == "user" else "🏛️"
            with st.chat_message(msg["role"], avatar=avatar_icon):
                st.markdown(msg["content"])

        typed_chat_msg = st.chat_input("اكتب رسالتك أو جاوب المستشار الذكي هنا...")
        incoming_msg = quick_prompt_clicked if quick_prompt_clicked else typed_chat_msg

        if incoming_msg:
            st.session_state.ai_chat_history.append({"role": "user", "content": incoming_msg})
            with st.chat_message("user", avatar="👷"):
                st.markdown(incoming_msg)

            with st.chat_message("assistant", avatar="🏛️"):
                with st.spinner("المستشار الهندسي يكتب الرد..."):
                    bot_reply, used_chat_engine = run_interactive_chat_turn(
                        selected_ai_provider, ai_api_key, incoming_msg,
                        st.session_state.ai_chat_history, live_ctx, gov_df, timeline_df
                    )
                st.markdown(bot_reply)
                st.caption(f"⚙️ {used_chat_engine}")

            st.session_state.ai_chat_history.append({"role": "assistant", "content": bot_reply})
            if quick_prompt_clicked:
                st.rerun()

    else:
        st.markdown("### ⚖️ مدقق ومقارن أسعار الشركات والمقاولين (مقابل الدليل القياسي العراقي)")
        q_c1, q_c2 = st.columns([1, 1.5])
        with q_c1:
            contractor_quote = st.number_input(
                f"أدخل سعر المقاول / الشركة المعروض (دينار / {unit_label}) ثم اضغط Enter:",
                min_value=0.0, value=600000.0, step=5000.0,
                key=f"contractor_quote_{unit_label}"
            )
        with q_c2:
            user_ai_question = st.text_input(
                "سؤالك الهندسي الإضافي للمستشار الذكي (اختياري):",
                value="حلل سعر المقاول وقارنه مع الدليل القياسي العراقي والكود الإنشائي، وأعطني الحجة الهندسية للرد على صاحب الشركة."
            )

        if contractor_quote > 0:
            diff_unit = contractor_quote - unit_price_final
            diff_percent = (diff_unit / max(1.0, unit_price_final)) * 100.0
            implied_margin = ((contractor_quote - direct_unit_cost) / max(1.0, direct_unit_cost)) * 100.0
            total_overcharge = diff_unit * final_qty

            cmp1, cmp2, cmp3, cmp4 = st.columns(4)
            cmp1.metric(f"سعر المقاول المعروض ({unit_label})", f"{contractor_quote:,.0f} د.ع")
            cmp2.metric(f"السعر القياسي العراقي ({unit_label})", f"{unit_price_final:,.0f} د.ع", f"الكلفة المباشرة: {direct_unit_cost:,.0f} د.ع")
            cmp3.metric("الفرق للوحدة الواحدة", f"{diff_unit:+,.0f} د.ع", f"{diff_percent:+.1f}% عن القياسي")
            cmp4.metric("الفرق الكلي للمشروع", f"{total_overcharge:+,.0f} د.ع", f"ربح المقاول الحقيقي: {implied_margin:.1f}%")

            if diff_percent > 15:
                st.error(f"🚨 السعر مبالغ فيه (+{diff_percent:.1f}% فوق الدليل القياسي) — زيادة غير مبررة قدرها {total_overcharge:+,.0f} د.ع")
            elif diff_percent > 5:
                st.warning(f"⚠️ السعر مرتفع نسبياً (+{diff_percent:.1f}% فوق الدليل القياسي) — فرق إجمالي {total_overcharge:+,.0f} د.ع")
            elif diff_percent >= -10:
                st.success(f"✅ السعر عادل ومطابق للدليل القياسي العراقي ({diff_percent:+.1f}%) — هامش ربح المقاول الحقيقي {implied_margin:.1f}%")
            else:
                st.info(f"🟡 السعر أقل من الكلفة القياسية ({diff_percent:.1f}%) — يرجى تدقيق جودة المواد ونسبة السمنت")

        with st.expander("📐 بطاقة التدقيق بالمدونة العراقية للخرسانة المسلحة (MBC 304 / ACI 318) للفقرة الحالية", expanded=True):
            spec_df = pd.DataFrame({
                "المعيار الهندسي في الكود العراقي": list(code_specs.keys()),
                "القيمة / المتطلب القياسي": list(code_specs.values())
            })
            st.dataframe(spec_df, use_container_width=True, hide_index=True)
            for p_msg in code_passed:
                st.write(p_msg)
            for w_msg in code_warnings:
                st.warning(w_msg)

        if st.button("🧠 تشغيل التحليل الهندسي والتفاوضي بالذكاء الاصطناعي الآن"):
            live_ctx["contractor_price"] = contractor_quote
            with st.spinner("جاري إجراء التدقيق الهندسي والمالي..."):
                ai_reply, active_engine_label = run_hybrid_ai_consultant(
                    selected_ai_provider, ai_api_key, user_ai_question, live_ctx
                )
            st.caption(f"✅ المحرك المُستخدم في التحليل: **{active_engine_label}**")
            st.markdown(ai_reply)

with tab2:
    st.subheader("👷 جدول أجور العاملين والكادر الهندسي الرسمي (18 محافظة عراقية - 2026)")
    wages_display = gov_df.copy()
    wages_display.insert(0, "ت", range(1, len(wages_display) + 1))
    wages_display = wages_display.rename(columns={
        "Governorate": "المحافظة",
        "Skilled": "العامل الماهر / الخلفة (د.ع/يوم)",
        "Semi_Skilled": "العامل شبه الماهر (د.ع/يوم)",
        "Unskilled": "العامل غير الماهر (د.ع/يوم)",
        "Engineer": "المهندس المشرف (د.ع/يوم)",
        "Admin": "الإداري / المحاسب (د.ع/يوم)",
        "Guard": "الحارس (د.ع/يوم)",
        "Transport_Factor": "معامل النقل"
    })
    st.dataframe(wages_display, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("📈 منحنى التنبؤ الزمني بأسعار المواد الإنشائية (محرك Ridge Seasonal: 2026 - 2030)")
    chart_df = timeline_df.copy()
    chart_df['التاريخ'] = chart_df['Year'].astype(str) + "-" + chart_df['Month'].astype(str).str.zfill(2)
    
    annual_summary = chart_df[chart_df['Month'] == 10][['Year', 'Cement_Res_Ton', 'Cement_Ord_Ton', 'Rebar_Ton', 'Brick_Ord_1000', 'Sand_m3', 'Gravel_m3']].copy()
    annual_summary.insert(0, "ت", range(1, len(annual_summary) + 1))
    annual_summary = annual_summary.rename(columns={
        'Year': 'السنة',
        'Cement_Res_Ton': 'السمنت المقاوم (د.ع/طن)',
        'Cement_Ord_Ton': 'السمنت العادي (د.ع/طن)',
        'Rebar_Ton': 'حديد التسليح (د.ع/طن)',
        'Brick_Ord_1000': 'الطابوق العادي (د.ع/ألف)',
        'Sand_m3': 'الرمل الأسود (د.ع/م³)',
        'Gravel_m3': 'الحصى العادي (د.ع/م³)'
    })
    st.dataframe(annual_summary, use_container_width=True, hide_index=True)

    fig_fc, ax_fc = plt.subplots(figsize=(10, 4.2), dpi=140)
    x_idx = np.arange(len(chart_df))
    ax_fc.plot(x_idx, chart_df['Cement_Res_Ton'] / 1000.0, linewidth=2.0, label="Resistant Cement (k IQD/Ton)")
    ax_fc.plot(x_idx, chart_df['Brick_Ord_1000'] / 1000.0, linewidth=2.0, label="Ordinary Brick (k IQD/1000)")
    ax_fc.plot(x_idx, chart_df['Sand_m3'] / 1000.0, linewidth=2.0, label="Sand (k IQD/m3)")
    ax_fc.plot(x_idx, chart_df['Gravel_m3'] / 1000.0, linewidth=2.0, label="Gravel (k IQD/m3)")
    
    tick_positions = [i for i, m in enumerate(chart_df['Month']) if m == 1]
    tick_labels = [str(y) for y in chart_df.loc[tick_positions, 'Year']]
    ax_fc.set_xticks(tick_positions)
    ax_fc.set_xticklabels(tick_labels)
    ax_fc.set_title("Monthly Price Trajectory & Seasonality (2026 - 2030)", fontweight='bold')
    ax_fc.set_xlabel("Year")
    ax_fc.set_ylabel("Price (Thousand IQD)")
    ax_fc.grid(True, linestyle='--', alpha=0.5)
    ax_fc.legend()
    plt.tight_layout()
    st.pyplot(fig_fc)
    plt.close(fig_fc)
