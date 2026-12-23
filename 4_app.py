# -*- coding: utf-8 -*-
"""
4_app.py — النسخة المدمجة النهائية (التصميم الأصلي 4 تبويبات + محرك V5 الدقيق)
النظام الذكي للتسعير الهندسي وإعداد جداول الكميات وفق الدليل القياسي العراقي والمدونة العراقية (MBC 304)
مربوط 100% بملفات V5:
  - 1_generate_data.py   (مصدر موحد للثوابت، المحافظات الـ 18، معادلات التسعير للفقرتين)
  - 2_train_ai.py        (concrete_ai_model.pkl — مقارنة النماذج + 5-Fold CV + اختبار تضخم 2035)
  - 3_forecast_engine.py (المواد الـ 5 الأساسية + سيناريوهات Opt/Base/Pess + الاختبار الرجعي)
"""

import hashlib
import importlib.util
import io
import json
import math
import os
import pickle
import re
import tempfile
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import ezdxf
    HAS_EZDXF = True
except Exception:
    HAS_EZDXF = False

try:
    from fpdf import FPDF
    HAS_FPDF = True
except Exception:
    HAS_FPDF = False

BASE_DIR = Path(__file__).resolve().parent

# تجزئة SHA-256 للرمز الافتراضي "2026" (يمكن تغييره عبر APP_ACTIVATION_KEY في st.secrets أو متغيرات البيئة)
DEFAULT_KEY_SHA256 = "158a323a7ba44870f23d96f1516dd70aa48e9a72db4ebb026b0a89e212a208ab"

# المواد الأساسية الخمسة المطابقة لمحرك 3_forecast_engine.py ونشرات وزارة التخطيط 2026
CORE_MATERIALS_MAP = {
    "Cement_Res_Ton": ("السمنت المقاوم (د.ع/طن)", "Resistant Cement (IQD/Ton)"),
    "Rebar_Ton":      ("حديد التسليح (د.ع/طن)", "Rebar Steel (IQD/Ton)"),
    "Wood_m3":        ("خشب القالب (د.ع/م³)", "Formwork Wood (IQD/m3)"),
    "Sand_m3":        ("الرمل الأسود (د.ع/م³)", "Black Sand (IQD/m3)"),
    "Gravel_m3":      ("الحصى العادي (د.ع/م³)", "Ordinary Gravel (IQD/m3)"),
}

BUILDING_TYPES = [
    "بناية متعددة الطوابق (Multi-Story Building)",
    "بيوت سكنية (Residential Houses)",
    "مدارس ومؤسسات تعليمية (Schools)",
    "مستشفى / مركز صحي (Hospital & Medical)",
    "سياجات وجملونات ومخازن (Warehouses & Fences)",
    "منشآت بنى تحتية ومشاريع أخرى (Infrastructure)",
]

BUILDING_EN_MAP = {
    "بناية متعددة الطوابق": "Multi-Story Building",
    "بيوت سكنية": "Residential Houses",
    "مدارس ومؤسسات تعليمية": "Schools & Educational",
    "مستشفى / مركز صحي": "Hospital & Medical Center",
    "سياجات وجملونات ومخازن": "Warehouses & Fences",
    "منشآت بنى تحتية": "Infrastructure Projects",
}


# ==============================================================================
# 1. تحميل وحدة 1_generate_data.py والملفات والنماذج
# ==============================================================================
def load_generator_module():
    for fname in ("1_generate_data.py", "1_generate_data_v5.py"):
        path = BASE_DIR / fname
        if path.exists():
            spec = importlib.util.spec_from_file_location("gen_mod_v5", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("لم يُعثر على ملف 1_generate_data.py في نفس مجلد 4_app.py.")


@st.cache_resource
def load_assets(expected_version: str):
    gov_path = BASE_DIR / "iraq_governorates_factors.csv"
    fc_path = BASE_DIR / "iraq_forecast_2026_2030.csv"
    bt_path = BASE_DIR / "forecast_backtest_metrics.csv"
    mdl_path = BASE_DIR / "concrete_ai_model.pkl"

    for p, cmd in [
        (gov_path, "python 1_generate_data.py"),
        (mdl_path, "python 2_train_ai.py"),
        (fc_path, "python 3_forecast_engine.py"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"الملف {p.name} غير موجود — شغّل: {cmd}")

    gov_df = pd.read_csv(gov_path)
    fc_df = pd.read_csv(fc_path)
    bt_df = pd.read_csv(bt_path) if bt_path.exists() else pd.DataFrame()
    with open(mdl_path, "rb") as f:
        bundle = pickle.load(f)

    if bundle.get("version") != expected_version:
        raise ValueError(
            f"إصدار النموذج غير متطابق ({bundle.get('version')} != {expected_version}). "
            "أعد تشغيل: python 2_train_ai.py"
        )
    return gov_df, fc_df, bt_df, bundle


# ==============================================================================
# 2. نظام الحماية ومفتاح التفعيل (القفل الافتراضي: 2026)
# ==============================================================================
def verify_activation_key(key_in: str, expected_key: str = None) -> bool:
    clean_in = key_in.strip()
    if expected_key:
        exp_hash = hashlib.sha256(expected_key.strip().encode("utf-8")).hexdigest()
    else:
        exp_hash = DEFAULT_KEY_SHA256
    return hashlib.sha256(clean_in.encode("utf-8")).hexdigest() == exp_hash


def get_expected_activation_key():
    key = None
    try:
        key = st.secrets.get("APP_ACTIVATION_KEY")
    except Exception:
        pass
    return key or os.environ.get("APP_ACTIVATION_KEY")


def render_activation_gate() -> bool:
    if os.environ.get("SKIP_AUTH", "0") == "1":
        return True
    if st.session_state.get("is_activated", False):
        return True

    st.markdown("""
    <div class="team-banner">
        <h4>🔐 نظام الحماية والترخيص التجاري — النسخة الهندسية المدمجة (V5)</h4>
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
            if verify_activation_key(user_key, get_expected_activation_key()):
                st.session_state["is_activated"] = True
                st.success("✅ تم تفعيل النسخة بنجاح! جاري فتح النظام...")
                st.rerun()
            else:
                st.error("❌ مفتاح التفعيل غير صحيح!")
    return False


# ==============================================================================
# 3. الدوال الهندسية والتحليلية (BBS، تدقيق MBC 304، الحساسية، المقاول، التحقق)
# ==============================================================================
def clean_latin(text: str) -> str:
    return "".join(ch if 32 <= ord(ch) < 127 else " " for ch in str(text)).strip()


def get_en_building_label(ar_choice: str) -> str:
    for k, v in BUILDING_EN_MAP.items():
        if k in ar_choice:
            return v
    return "Civil Structure"


def calc_column_bbs(
    gen, col_w_m, col_d_m, col_h_m, count_n,
    n_long, d_main_mm, lap_factor, d_tie_mm, s_tie_cm, cov_cm
):
    """تفريد حديد تسليح الأعمدة المستطيلة (BBS) — يشمل الأتاري المحيطية الخارجية + هدر 5%."""
    cov_m = cov_cm / 100.0
    d_main_m = d_main_mm / 1000.0
    d_tie_m = d_tie_mm / 1000.0
    s_tie_m = max(0.05, s_tie_cm / 100.0)

    lap_len_m = lap_factor * d_main_m
    main_cut_m = col_h_m + lap_len_m
    main_w_kg_m = (d_main_mm ** 2) / 162.0
    main_total_bars = int(count_n) * int(n_long)
    main_net_kg = main_total_bars * main_cut_m * main_w_kg_m

    core_w = max(0.05, col_w_m - 2.0 * cov_m)
    core_d = max(0.05, col_d_m - 2.0 * cov_m)
    hook_m = max(0.075, 6.0 * d_tie_m)
    tie_cut_m = 2.0 * (core_w + core_d) + 2.0 * hook_m
    ties_per_col = math.ceil(col_h_m / s_tie_m) + 1
    tie_total_cnt = int(count_n) * ties_per_col
    tie_w_kg_m = (d_tie_mm ** 2) / 162.0
    tie_net_kg = tie_total_cnt * tie_cut_m * tie_w_kg_m

    net_kg = main_net_kg + tie_net_kg
    gross_kg = net_kg * gen.WASTE_REBAR

    bbs_df = pd.DataFrame([
        {
            "النوع": "حديد طولي (Longitudinal)",
            "القطر (ملم)": int(d_main_mm),
            "العدد الكلي": int(main_total_bars),
            "طول القطعة (م)": round(main_cut_m, 2),
            "الطول الكلي (م)": round(main_total_bars * main_cut_m, 2),
            "وزن المتر (كغم/م)": round(main_w_kg_m, 3),
            "الوزن الصافي (كغم)": round(main_net_kg, 1),
        },
        {
            "النوع": "أتاري محيطية (Outer Ties)",
            "القطر (ملم)": int(d_tie_mm),
            "العدد الكلي": int(tie_total_cnt),
            "طول القطعة (م)": round(tie_cut_m, 2),
            "الطول الكلي (م)": round(tie_total_cnt * tie_cut_m, 2),
            "وزن المتر (كغم/م)": round(tie_w_kg_m, 3),
            "الوزن الصافي (كغم)": round(tie_net_kg, 1),
        },
    ])
    return {
        "net_kg": net_kg,
        "gross_kg": gross_kg,
        "main_net_kg": main_net_kg,
        "tie_net_kg": tie_net_kg,
        "lap_len_m": lap_len_m,
        "bbs_df": bbs_df,
    }


def compute_column_bar_layout(b_cm: float, d_cm: float, n_long: int, d_main_mm: float, d_tie_mm: float, cov_cm: float):
    long_side_cm = max(b_cm, d_cm)
    short_side_cm = min(b_cm, d_cm)
    d_m_cm = d_main_mm / 10.0
    d_t_cm = d_tie_mm / 10.0

    rem = max(0, int(n_long) - 4)
    per_long_mid = rem // 2
    bars_on_long_face = 2 + per_long_mid
    bars_on_short_face = 2 + (1 if rem % 2 == 1 else 0)

    inner_long = max(0.0, long_side_cm - 2.0 * cov_cm - 2.0 * d_t_cm - d_m_cm)
    c2c_long = inner_long / max(1, bars_on_long_face - 1)
    clear_long = max(0.0, c2c_long - d_m_cm)

    inner_short = max(0.0, short_side_cm - 2.0 * cov_cm - 2.0 * d_t_cm - d_m_cm)
    c2c_short = inner_short / max(1, bars_on_short_face - 1)
    clear_short = max(0.0, c2c_short - d_m_cm)

    active_clears = []
    if bars_on_long_face >= 3:
        active_clears.append(clear_long)
    if bars_on_short_face >= 3:
        active_clears.append(clear_short)
    max_inter_clear = max(active_clears) if active_clears else 0.0
    needs_alt_crossties = (bars_on_long_face >= 5) or (bars_on_short_face >= 5) or (max_inter_clear > 15.0)

    return {
        "bars_on_long_face": bars_on_long_face,
        "bars_on_short_face": bars_on_short_face,
        "clear_spacing_long_cm": clear_long,
        "clear_spacing_short_cm": clear_short,
        "max_clear_spacing_cm": max_inter_clear,
        "needs_alt_crossties": needs_alt_crossties,
    }


def audit_mbc304_blinding(t_cm: float, is_sulfate_res: bool = True):
    notes = []
    if t_cm < 10.0:
        notes.append(("err", f"سمك صب النظافة ({t_cm:.0f} سم) أقل من الحد العملي المعتاد (10 سم)."))
    elif t_cm <= 15.0:
        notes.append(("ok", f"سمك صب النظافة ({t_cm:.0f} سم) مطابق للنطاق المعتاد (10–15 سم)."))
    else:
        notes.append(("warn", f"سمك صب النظافة ({t_cm:.0f} سم) أكبر من المعتاد (10–15 سم) — تحقّق من الجدوى الاقتصادية."))
    if is_sulfate_res:
        notes.append(("ok", "التسعير يعتمد السمنت المقاوم للأملاح الملائم للأعمال التحتية والأسس."))

    code_specs = {
        "سمك صب النظافة المدخل": f"{t_cm:.1f} سم",
        "النطاق العملي المعتاد": "10 – 15 سم",
        "نوع السمنت المعتمد": "مقاوم للأملاح (SRC)",
        "نسبة الهدر القياسية (خلط موقعي)": "سمنت 5% | رمل 8% | حصى 8%",
    }
    return notes, code_specs


def audit_mbc304_column(b_cm, d_cm, h_m, n_long, d_main_mm, d_tie_mm, s_tie_cm, cov_cm, include_rebar):
    notes = []
    b_min_cm = min(b_cm, d_cm)
    slenderness_approx = (h_m * 100.0) / b_min_cm
    if slenderness_approx <= 12.0:
        notes.append(("ok", f"تدقيق أولي مبسط للنحافة: H/b_min = {slenderness_approx:.1f} ≤ 12 (عمود قصير مبدئياً؛ التحقيق الكامل يتطلب k·lu/r والعزوم)."))
    else:
        notes.append(("warn", f"تدقيق أولي مبسط للنحافة: H/b_min = {slenderness_approx:.1f} > 12 (عمود نحيف محتمَل — يلزم تدقيق الانبعاج وفق MBC 304 / ACI 318)."))

    rho_str = "غير مضمّن"
    s_max_str = "-"
    clear_str = "-"

    if include_rebar:
        if n_long < 4:
            notes.append(("err", "الحد الأدنى لعدد القضبان الطولية في العمود المستطيل هو 4 قضبان."))

        area_col_mm2 = (b_cm * 10.0) * (d_cm * 10.0)
        area_steel_mm2 = n_long * math.pi * ((d_main_mm / 2.0) ** 2)
        rho = (area_steel_mm2 / area_col_mm2) * 100.0
        rho_str = f"{rho:.2f}%"
        if rho < 1.0:
            notes.append(("err", f"نسبة التسليح الطولي ρ = {rho:.2f}% أقل من الحد الأدنى للكود (1.0%)."))
        elif rho <= 4.0:
            notes.append(("ok", f"نسبة التسليح الطولي ρ = {rho:.2f}% مثالية (ضمن 1.0% – 4.0%)."))
        elif rho <= 8.0:
            notes.append(("warn", f"نسبة التسليح الطولي ρ = {rho:.2f}% مرتفعة (أعلى من 4.0% — تحقّق من تكدس الحديد عند التراكب)."))
        else:
            notes.append(("err", f"نسبة التسليح الطولي ρ = {rho:.2f}% تتجاوز الحد الأقصى للكود (8.0%)."))

        s_max_cm = min(16.0 * (d_main_mm / 10.0), 48.0 * (d_tie_mm / 10.0), b_min_cm)
        s_max_str = f"{s_max_cm:.1f} سم"
        if s_tie_cm <= s_max_cm:
            notes.append(("ok", f"تباعد الأتاري ({s_tie_cm:.0f} سم) ≤ المسموح ({s_max_cm:.1f} سم = min(16db, 48dt, b_min))."))
        else:
            notes.append(("err", f"تباعد الأتاري ({s_tie_cm:.0f} سم) يتجاوز المسموح ({s_max_cm:.1f} سم = min(16db, 48dt, b_min))."))

        lay = compute_column_bar_layout(b_cm, d_cm, n_long, d_main_mm, d_tie_mm, cov_cm)
        clear_str = f"{lay['max_clear_spacing_cm']:.1f} سم" if lay["max_clear_spacing_cm"] > 0 else "4 أركان مسنودة"
        if lay["max_clear_spacing_cm"] > 15.0:
            notes.append(("warn", f"المسافة الصافية بين الأسياخ الوسطية ≈ {lay['max_clear_spacing_cm']:.1f} سم (> 15.0 سم) — يلزم ربط كل سيخ وسطي بـ Cross-tie (غير مضافة تلقائياً في وزن BBS الخارجي)."))
        elif lay["needs_alt_crossties"]:
            notes.append(("ok", f"المسافة الصافية ≈ {lay['max_clear_spacing_cm']:.1f} سم (≤ 15.0 سم)؛ تنبيه تفصيلي: عند وجود ≥ 5 أسياخ بالوجه يُضاف ربط تبادلي (Cross-ties)."))
        elif lay["max_clear_spacing_cm"] > 0.0:
            notes.append(("ok", f"المسافة الصافية بين الأسياخ الوسطية ≈ {lay['max_clear_spacing_cm']:.1f} سم (≤ 15.0 سم)."))
        else:
            notes.append(("ok", "توزيع 4 أسياخ ركنية مسنودة جميعها بزوايا الأتاري المحيطية."))

        if cov_cm >= 4.0:
            notes.append(("ok", f"الغطاء الخرساني ({cov_cm:.1f} سم) مطابق للحد الأدنى القياسي (4.0 سم)."))
        else:
            notes.append(("warn", f"الغطاء الخرساني ({cov_cm:.1f} سم) أقل من المعتاد للأعمدة (4.0 سم)."))

    code_specs = {
        "أبعاد العمود / الارتفاع": f"{b_cm:.0f}×{d_cm:.0f} سم | H = {h_m:.2f} م",
        "مؤشر النحافة المبدئي (H/b_min)": f"{slenderness_approx:.1f} (الحد المبدئي ≤ 12)",
        "نسبة التسليح الطولي (ρ)": f"{rho_str} (المسموح 1% – 8%)",
        "تباعد الأتاري المدخل / المسموح": f"{s_tie_cm:.0f} سم / {s_max_str}",
        "المسافة الصافية القصوى بين الأسياخ": clear_str,
        "الغطاء الخرساني": f"{cov_cm:.1f} سم (الأدنى القياسي 4.0 سم)",
    }
    return notes, code_specs


def compute_sensitivity(gen, item_code: int, base_feats: dict, profit_pct: float, delta_pct: float = 10.0) -> pd.DataFrame:
    base_direct = gen.calculate_direct_unit_rate(item_code, base_feats)["direct_unit"]
    mult_prof = 1.0 + profit_pct / 100.0
    base_final = base_direct * mult_prof

    factors = [
        ("سعر السمنت المقاوم", "Cement_Price_Ton"),
        ("سعر الرمل", "Sand_Price_m3"),
        ("سعر الحصى", "Gravel_Price_m3"),
        ("سعر خشب القالب", "Wood_Price_m3"),
        ("أجر العامل الماهر", "Skilled_Wage"),
        ("أجر نصف الماهر", "Semi_Wage"),
        ("أجر غير الماهر", "Unskilled_Wage"),
        ("كلفة المعدات اليومية", "Equip_Daily_Rate"),
        ("كلفة الإشراف اليومية", "Sup_Daily_Rate"),
        ("مقطوعيات/ضخ/نقل", "Fixed_Per_M3"),
    ]
    if item_code == 2:
        factors.insert(4, ("سعر حديد التسليح", "Rebar_Price_Ton"))

    rows = []
    for label, col in factors:
        if float(base_feats.get(col, 0.0)) == 0.0:
            continue
        f_hi = dict(base_feats)
        f_lo = dict(base_feats)
        f_hi[col] = float(base_feats[col]) * (1.0 + delta_pct / 100.0)
        f_lo[col] = float(base_feats[col]) * (1.0 - delta_pct / 100.0)
        val_hi = gen.calculate_direct_unit_rate(item_code, f_hi)["direct_unit"] * mult_prof
        val_lo = gen.calculate_direct_unit_rate(item_code, f_lo)["direct_unit"] * mult_prof
        swing = val_hi - val_lo
        if abs(swing) < 1.0:
            continue
        rows.append({
            "المتغير": label,
            "منخفض (-10%)": round(val_lo - base_final, 0),
            "مرتفع (+10%)": round(val_hi - base_final, 0),
            "التغير الكلي (د.ع/م³)": round(swing, 0),
            "الأهمية (%)": round((swing / 2.0) / base_final * 100.0, 2) if base_final > 0 else 0.0,
        })

    df_sens = pd.DataFrame(rows)
    if not df_sens.empty:
        df_sens = df_sens.sort_values("التغير الكلي (د.ع/م³)", ascending=True).reset_index(drop=True)
    return df_sens


def render_tornado_chart(df_sens: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=135)
    if df_sens.empty:
        ax.text(0.5, 0.5, "No active variable sensitivity", ha="center", va="center")
    else:
        en_map = {
            "سعر السمنت المقاوم": "Cement Price",
            "سعر الرمل": "Sand Price",
            "سعر الحصى": "Gravel Price",
            "سعر خشب القالب": "Wood Price",
            "سعر حديد التسليح": "Rebar Price",
            "أجر العامل الماهر": "Skilled Wage",
            "أجر نصف الماهر": "Semi-Skilled Wage",
            "أجر غير الماهر": "Unskilled Wage",
            "كلفة المعدات اليومية": "Equipment Rate",
            "كلفة الإشراف اليومية": "Supervision Rate",
            "مقطوعيات/ضخ/نقل": "Pump/Fixed Fee",
        }
        labels = [en_map.get(x, x) for x in df_sens["المتغير"].tolist()]
        y = np.arange(len(labels))
        ax.barh(y, df_sens["منخفض (-10%)"], color="#2563EB", label="-10% Input")
        ax.barh(y, df_sens["مرتفع (+10%)"], color="#DC2626", label="+10% Input")
        ax.axvline(0, color="#0F172A", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Impact on Final Unit Price (IQD / m3)", fontsize=9)
        ax.set_title("Sensitivity Analysis — Tornado Chart (+/-10%)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def analyze_contractor_quote(contractor_price: float, direct_cost: float, overhead_deductions_pct: float = 0.0) -> dict:
    if direct_cost <= 0:
        return {"implied_markup_pct": 0.0, "implied_net_pct": 0.0, "diff_iqd": 0.0}
    diff_iqd = float(contractor_price) - float(direct_cost)
    implied_markup_pct = (diff_iqd / float(direct_cost)) * 100.0
    implied_net_pct = implied_markup_pct - float(overhead_deductions_pct)
    return {
        "diff_iqd": diff_iqd,
        "implied_markup_pct": implied_markup_pct,
        "implied_net_pct": implied_net_pct,
    }


def compute_field_validation_metrics(df_val: pd.DataFrame) -> dict:
    df_c = df_val.copy()
    for col in ("Market_Quote_IQD", "System_Price_IQD"):
        if col in df_c.columns:
            df_c[col] = pd.to_numeric(df_c[col], errors="coerce")
        else:
            df_c[col] = np.nan
    valid = df_c.dropna(subset=["Market_Quote_IQD", "System_Price_IQD"]).copy()
    valid = valid[(valid["Market_Quote_IQD"] > 0) & (valid["System_Price_IQD"] > 0)]
    if valid.empty:
        return {"count": 0, "mae": 0.0, "mape": 0.0, "bias_pct": 0.0, "table": valid}
    errs = valid["System_Price_IQD"] - valid["Market_Quote_IQD"]
    pct_errs = errs / valid["Market_Quote_IQD"] * 100.0
    valid["Diff_IQD"] = errs.round(0)
    valid["Error_Pct"] = pct_errs.round(2)
    return {
        "count": int(len(valid)),
        "mae": float(np.mean(np.abs(errs))),
        "mape": float(np.mean(np.abs(pct_errs))),
        "bias_pct": float(np.mean(pct_errs)),
        "table": valid,
    }


# ==============================================================================
# 4. المخططات الهندسية + التصدير (PDF / Excel / AutoCAD DXF)
# ==============================================================================
def render_engineering_diagram(item_code: int, params: dict) -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=145)
    if item_code == 1:
        L, W, T = params["len_m"], params["wid_m"], params["h_m"] * 100.0
        rect = patches.Rectangle((0, 0), L, W, linewidth=2, edgecolor="#1E3A8A", facecolor="#DBEAFE", hatch="..")
        ax.add_patch(rect)
        ax.set_xlim(-0.35 * L, 1.35 * L)
        ax.set_ylim(-0.35 * W, 1.35 * W)
        ax.text(L / 2, -0.14 * W, f"L = {L:.2f} m", ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(-0.14 * L, W / 2, f"W = {W:.2f} m", ha="right", va="center", rotation=90, fontsize=10, fontweight="bold")
        ax.text(
            L / 2, W / 2,
            f"Blinding Concrete (1-1)\nT = {T:.0f} cm\nQty: {params['count_n']} pcs",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E3A8A",
        )
        ax.set_title("Blinding Concrete Plan View (Scale: Meters)", fontsize=11, fontweight="bold")
    else:
        b, d = params["len_m"], params["wid_m"]
        cov = params.get("cov_cm", 4.0) / 100.0
        rect = patches.Rectangle((0, 0), b, d, linewidth=2, edgecolor="#0F172A", facecolor="#E2E8F0")
        ax.add_patch(rect)
        if params.get("include_rebar", False):
            tie = patches.Rectangle(
                (cov, cov), max(0.04, b - 2 * cov), max(0.04, d - 2 * cov),
                linewidth=2, edgecolor="#B91C1C", facecolor="none",
            )
            ax.add_patch(tie)
            n_long = int(params.get("n_long", 4))
            r_bar = max(0.009, (params.get("d_main_mm", 20) / 1000.0) * 0.65)
            pts = [
                (cov + r_bar, cov + r_bar),
                (b - cov - r_bar, cov + r_bar),
                (b - cov - r_bar, d - cov - r_bar),
                (cov + r_bar, d - cov - r_bar),
            ]
            rem = max(0, n_long - 4)
            per_side = rem // 2
            if d >= b:
                for k in range(1, per_side + 1):
                    yp = cov + r_bar + k * ((d - 2 * cov - 2 * r_bar) / (per_side + 1))
                    pts.append((cov + r_bar, yp))
                    pts.append((b - cov - r_bar, yp))
                if rem % 2 == 1:
                    pts.append((b / 2, cov + r_bar))
            else:
                for k in range(1, per_side + 1):
                    xp = cov + r_bar + k * ((b - 2 * cov - 2 * r_bar) / (per_side + 1))
                    pts.append((xp, cov + r_bar))
                    pts.append((xp, d - cov - r_bar))
                if rem % 2 == 1:
                    pts.append((cov + r_bar, d / 2))
            for px, py in pts:
                ax.add_patch(patches.Circle((px, py), r_bar, color="#DC2626", zorder=5))
        mx = max(b, d)
        ax.set_xlim(-0.30 * mx, b + 0.30 * mx)
        ax.set_ylim(-0.30 * mx, d + 0.30 * mx)
        ax.text(b / 2, -0.10 * mx, f"b = {b * 100:.0f} cm", ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(-0.10 * mx, d / 2, f"d = {d * 100:.0f} cm", ha="right", va="center", rotation=90, fontsize=10, fontweight="bold")
        ax.set_title(f"RC Column Section ({params['count_n']}x, H={params['h_m']:.2f}m)", fontsize=11, fontweight="bold")

    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle="--", alpha=0.35)
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def generate_autocad_dxf(boq_list: list, b_cat_en: str) -> bytes:
    """تصدير AutoCAD DXF بأبعاد رقمية حقيقية بالمتر (ezdxf عند توفره أو مولّد R12 ASCII مدمج)."""
    if HAS_EZDXF:
        doc = ezdxf.new("R2010")
        msp = doc.modelspace()
        doc.layers.add(name="CONCRETE_PLAN", color=3)
        doc.layers.add(name="DIMENSIONS_TEXT", color=1)
        doc.layers.add(name="CALLOUTS", color=5)

        y_offset = 0.0
        for item in boq_list:
            m = item["_meta"]
            L, W, H, cnt = float(m["len_m"]), float(m["wid_m"]), float(m["h_m"]), int(m["count_n"])
            draw_cnt = min(cnt, 20)
            gap = max(L, W, 0.5) * 1.6
            txt_h = max(0.08, min(0.32, max(L, W) * 0.14))
            call_txt = clean_latin(
                f"Part-{item['ت']} ({item['نوع الفقرة_EN']}) - {b_cat_en} | {cnt}x: {L:.2f}x{W:.2f}x{H:.2f}m | Qty={item['الكمية']:.2f} m3"
            )
            msp.add_text(call_txt, dxfattribs={"layer": "CALLOUTS", "height": txt_h}).set_placement(
                (0.0, y_offset + W + txt_h * 1.5)
            )
            for j in range(draw_cnt):
                x0, y0 = j * gap, y_offset
                pts = [(x0, y0), (x0 + L, y0), (x0 + L, y0 + W), (x0, y0 + W), (x0, y0)]
                msp.add_lwpolyline(pts, dxfattribs={"layer": "CONCRETE_PLAN"})
                msp.add_text(f"#{j + 1}", dxfattribs={"layer": "DIMENSIONS_TEXT", "height": txt_h * 0.75}).set_placement(
                    (x0, y0 - txt_h * 1.2)
                )
            y_offset -= max(W, 1.0) + txt_h * 8.0 + 1.5

        out_stream = io.StringIO()
        doc.write(out_stream)
        return out_stream.getvalue().encode("utf-8")

    # مولّد R12 ASCII مدمج يعمل بدون مكتبة ezdxf
    lines = [
        "0", "SECTION", "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "0", "ENDSEC",
        "0", "SECTION", "2", "TABLES",
        "0", "TABLE", "2", "LAYER", "70", "2",
        "0", "LAYER", "2", "CONCRETE", "70", "0", "62", "3", "6", "CONTINUOUS",
        "0", "LAYER", "2", "TEXT", "70", "0", "62", "7", "6", "CONTINUOUS",
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    y_offset = 0.0
    for item in boq_list:
        m = item["_meta"]
        L, W, H, cnt = float(m["len_m"]), float(m["wid_m"]), float(m["h_m"]), int(m["count_n"])
        draw_cnt = min(cnt, 20)
        gap = max(L, W, 0.5) * 1.6
        txt_h = max(0.08, min(0.32, max(L, W) * 0.14))
        lbl = clean_latin(f"{item['ت']}. {item['نوع الفقرة_EN']} ({cnt}x: {L:.2f}m x {W:.2f}m x H={H:.2f}m)")
        lines += [
            "0", "TEXT", "8", "TEXT", "10", "0.0",
            "20", f"{y_offset + W + txt_h * 1.4:.3f}", "30", "0.0",
            "40", f"{txt_h:.3f}", "1", lbl,
        ]
        for j in range(draw_cnt):
            x0, y0 = j * gap, y_offset
            x1, y1 = x0 + L, y0 + W
            for xa, ya, xb, yb in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
                lines += [
                    "0", "LINE", "8", "CONCRETE",
                    "10", f"{xa:.4f}", "20", f"{ya:.4f}", "30", "0.0",
                    "11", f"{xb:.4f}", "21", f"{yb:.4f}", "31", "0.0",
                ]
            lines += [
                "0", "TEXT", "8", "TEXT", "10", f"{x0:.3f}",
                "20", f"{y0 - txt_h * 1.2:.3f}", "30", "0.0",
                "40", f"{txt_h * 0.75:.3f}", "1", f"#{j + 1}",
            ]
        y_offset -= max(W, 1.0) + txt_h * 8.0 + 1.5
    lines += ["0", "ENDSEC", "0", "EOF"]
    return ("\n".join(lines) + "\n").encode("ascii", "replace")


def generate_official_pdf(
    boq_list: list, total_iqd: float, comp_en: str, logo_file,
    b_cat_en: str, gov_en_note: str, diagram_png: bytes = None
) -> bytes:
    """تقرير PDF رسمي أفقي (Landscape A4) متوافق مع كل من fpdf 1.7.2 و fpdf2."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.add_page()

    if logo_file is not None:
        ext = os.path.splitext(logo_file.name)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            ext = ".png"
        tmp_logo = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(logo_file.getvalue())
                tmp_logo = tmp.name
            pdf.image(tmp_logo, x=15, y=10, w=24)
        finally:
            if tmp_logo and os.path.exists(tmp_logo):
                os.unlink(tmp_logo)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 8, clean_latin(comp_en or "AL-MUTHANNA ENGINEERING CO.").upper(), ln=True, align="C")
    pdf.set_font("Arial", "B", 11.5)
    pdf.cell(0, 7, clean_latin(f"BILL OF QUANTITIES (BOQ) & V5 STANDARD ANALYSIS ({b_cat_en.upper()})"), ln=True, align="C")
    pdf.set_font("Arial", "", 8.5)
    pdf.cell(
        0, 6,
        clean_latin(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')} | {gov_en_note} | Iraqi Ministry of Planning 2026 Guide"),
        ln=True, align="C",
    )
    pdf.ln(5)

    headers = ["No.", "Work Item & Mix", "Cnt", "Dimensions", "Unit", "Qty", "Unit Price", "Mat+Equip", "Labor", "Supervision", "Total (IQD)"]
    widths = [9, 62, 10, 32, 11, 16, 24, 27, 23, 24, 34]
    pdf.set_font("Arial", "B", 7.3)
    for h, w in zip(headers, widths):
        pdf.cell(w, 8.5, h, 1, 0, "C")
    pdf.ln()

    pdf.set_font("Arial", "", 7.3)
    for r in boq_list:
        dim_clean = clean_latin(r["الأبعاد"])
        item_en_clean = clean_latin(r["نوع الفقرة_EN"])
        pdf.cell(widths[0], 7.5, str(r["ت"]), 1, 0, "C")
        pdf.cell(widths[1], 7.5, item_en_clean[:38], 1, 0, "L")
        pdf.cell(widths[2], 7.5, str(r["العدد"]), 1, 0, "C")
        pdf.cell(widths[3], 7.5, dim_clean[:20], 1, 0, "C")
        pdf.cell(widths[4], 7.5, "m3", 1, 0, "C")
        pdf.cell(widths[5], 7.5, f"{r['الكمية']:.2f}", 1, 0, "C")
        pdf.cell(widths[6], 7.5, f"{r['سعر الوحدة (د.ع)']:,.0f}", 1, 0, "C")
        pdf.cell(widths[7], 7.5, f"{r['كلفة المواد والمعدات (د.ع)']:,.0f}", 1, 0, "C")
        pdf.cell(widths[8], 7.5, f"{r['كلفة العمال (د.ع)']:,.0f}", 1, 0, "C")
        pdf.cell(widths[9], 7.5, f"{r['كلفة الإشراف والإدارة (د.ع)']:,.0f}", 1, 0, "C")
        pdf.cell(widths[10], 7.5, f"{r['المبلغ الإجمالي (دينار)']:,.0f}", 1, 1, "C")

    pdf.ln(4)
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 7, f"GRAND TOTAL ESTIMATED PROJECT COST: {total_iqd:,.0f} IQD", ln=True, align="R")
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 5, "Note: Full Arabic BOQ details, BBS schedules, sensitivity analysis & 2026-2030 forecast are in the Excel workbook.", ln=True, align="L")

    if diagram_png:
        pdf.add_page()
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "ENGINEERING CROSS-SECTION & PLAN SCHEMATIC DIAGRAM", ln=True, align="C")
        tmp_img = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tf:
                tf.write(diagram_png)
                tmp_img = tf.name
            pdf.image(tmp_img, x=38, y=24, w=220)
        finally:
            if tmp_img and os.path.exists(tmp_img):
                os.unlink(tmp_img)

    pdf.set_y(-15)
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 6, "Iraqi Construction AI & Standard Pricing System V5 (Supervisor: Dr. Ali Khalil | Team: Sajjad, Jaafar, Muslim, Mohammed)", ln=True, align="C")

    raw_out = pdf.output(dest="S")
    if isinstance(raw_out, str):
        return raw_out.encode("latin-1", "replace")
    return bytes(raw_out)


def build_excel_bytes(
    display_df: pd.DataFrame, project_name: str, company_ar_name: str,
    tot_mat_eq: float, tot_lab: float, tot_sup: float, tot_profit: float, total_iqd: float,
    bbs_all_df: pd.DataFrame = None, sens_df: pd.DataFrame = None,
    bt_df: pd.DataFrame = None, fc_df: pd.DataFrame = None
) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        display_df.to_excel(writer, index=False, sheet_name="BOQ_جدول_الكميات")
        summary_df = pd.DataFrame({
            "البيان": [
                "اسم المشروع",
                "الشركة / الدائرة",
                "إجمالي كلفة المواد والمعدات والضخ المباشرة (د.ع)",
                "إجمالي أجور العمال التنفيذيين المباشرة (د.ع)",
                "إجمالي أجور الإشراف والإدارة والحراسة المباشرة (د.ع)",
                "الأرباح والمصاريف الإدارية الإجمالية (د.ع)",
                "الكلفة الكلية النهائية للمشروع (د.ع)",
            ],
            "القيمة": [project_name, company_ar_name, round(tot_mat_eq, 0), round(tot_lab, 0), round(tot_sup, 0), round(tot_profit, 0), round(total_iqd, 0)],
        })
        summary_df.to_excel(writer, index=False, sheet_name="الملخص_المالي")
        if bbs_all_df is not None and not bbs_all_df.empty:
            bbs_all_df.to_excel(writer, index=False, sheet_name="تفريد_الحديد_BBS")
        if sens_df is not None and not sens_df.empty:
            sens_df.to_excel(writer, index=False, sheet_name="تحليل_الحساسية")
        if bt_df is not None and not bt_df.empty:
            bt_df.to_excel(writer, index=False, sheet_name="اختبار_التنبؤ_الرجعي")
        if fc_df is not None and not fc_df.empty:
            fc_df.to_excel(writer, index=False, sheet_name="اسعار_2026_2030")

        hdr_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        hdr_font = Font(color="FFFFFF", bold=True, size=10)
        for ws in writer.book.worksheets:
            ws.views.sheetView[0].rightToLeft = True
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(13, max_len + 4), 44)
    return buf.getvalue()


# ==============================================================================
# 5. المستشار الذكي الهجين (Gemini 2.5 Flash + المحرك المحلي المدمج V5)
# ==============================================================================
def _call_gemini_smart_endpoint(api_key: str, payload_dict: dict) -> str:
    clean_key = api_key.strip().strip('"').strip("'")
    if clean_key.startswith("AQ."):
        urls = [
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent?key={clean_key}",
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.0-flash:generateContent?key={clean_key}",
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={clean_key}",
        ]
    else:
        urls = [
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={clean_key}",
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={clean_key}",
        ]

    last_err = None
    body = json.dumps(payload_dict).encode("utf-8")
    for url in urls:
        try:
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"}, method="POST"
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


def parse_quick_offline_query(text: str, gov_list: list) -> dict:
    """محلل لا يخلط نسب الخلط (1:3:6) أو الرتب (C25) أو رموز التسليح (12Φ20) بالأبعاد."""
    ar_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    norm_txt = text.translate(ar_digits)
    cleaned = re.sub(r"\b\d+\s*:\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\b", " ", norm_txt)
    cleaned = re.sub(r"\b[Cc]\s*\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"\b\d+\s*[Φφ#]\s*\d+\b", " ", cleaned)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cleaned)]

    found_gov = None
    for g in gov_list:
        if g in norm_txt or (g == "القادسية" and "الديوانية" in norm_txt):
            found_gov = g
            break

    if any(k in norm_txt for k in ("نظاف", "تعمي", "blinding")):
        ic = 1
    elif any(k in norm_txt for k in ("عمود", "اعمد", "أعمد", "column")):
        ic = 2
    else:
        ic = None
    return {"item_code": ic, "gov": found_gov, "nums": nums, "text": norm_txt}


def run_hybrid_ai_consultant(provider: str, api_key: str, user_question: str, c: dict):
    offline_report = f"""### 📋 التقرير الهندسي والتدقيق المالي (المحرك القياسي V5 والكود العراقي)

**1. خلاصة الفقرة والكميات المحسوبة بدقة من `1_generate_data.py`:**
* **الفقرة:** {c['item_name']} ({c['spec_summary_ar']}) في محافظة **{c['selected_gov']}** ({c['selected_month']:02d}/{c['selected_year']} — {c['scen_lbl']}).
* **الأبعاد والكمية:** `{c['dim_display_str']}` | الكمية الصافية = **{c['final_qty']:,.3f} م³**.
* **الكلفة المباشرة الحقيقية (مواد + معدات + عمال + إشراف {c['sup_load_pct']}%):** **{c['direct_unit']:,.0f} د.ع/م³** (بدون إشراف: **{c['direct_no_sup']:,.0f} د.ع/م³**).
* **السعر القياسي العادل (مع ربح {c['profit_pct']}%):** **{c['unit_price_final']:,.0f} د.ع/م³** (توقع نموذج `{c['ai_model_name']}`: **{c['ai_unit_pred']:,.0f} د.ع/م³**).
"""
    if c["contractor_price"] > 0:
        diff_u = c["contractor_price"] - c["unit_price_final"]
        diff_pct = (diff_u / max(1.0, c["unit_price_final"])) * 100.0
        implied_markup_pct = ((c["contractor_price"] - c["direct_unit"]) / max(1.0, c["direct_unit"])) * 100.0
        implied_net_pct = implied_markup_pct - c["ovh_pct"]
        total_diff = diff_u * c["final_qty"]

        if diff_pct > 15:
            verdict = f"🚨 **مبالغ فيه بشكل كبير (+{diff_pct:.1f}% فوق السعر القياسي العراقي)**"
        elif diff_pct > 5:
            verdict = f"⚠️ **مرتفع نسبياً (+{diff_pct:.1f}% فوق السعر القياسي)**"
        elif diff_pct >= -10:
            verdict = f"✅ **سعر عادل ومطابق للسوق والدليل القياسي ({diff_pct:+.1f}%)**"
        else:
            verdict = f"🟡 **منخفض عن الكلفة القياسية ({diff_pct:.1f}%) — يجب تدقيق جودة المواد ونسبة السمنت والتسليح**"

        offline_report += f"""
**2. تدقيق عرض المقاول / الشركة ({c['contractor_price']:,.0f} د.ع/م³):**
* **التقييم الهندسي:** {verdict}
* **الفرق للمتر المكعب:** **{diff_u:+,.0f} د.ع/م³** | **الأثر المالي الكلي:** **{total_diff:+,.0f} د.ع**
* **الهامش الإجمالي فوق الكلفة المباشرة:** **{implied_markup_pct:+.1f}%** (صافي الربح بعد استقطاعات {c['ovh_pct']:.0f}% ≈ **{implied_net_pct:+.1f}%**).
* **النطاق الإرشادي لقالب ({c['tpl_name']}):** **{c['m_low']:.0f}% – {c['m_hi']:.0f}%**.
"""

    if c["code_warnings"]:
        offline_report += "\n**3. ملاحظات التدقيق بالكود الإنشائي العراقي (MBC 304):**\n" + "\n".join(f"* {w}" for w in c["code_warnings"])
    else:
        offline_report += "\n**3. حالة المطابقة مع الكود الإنشائي العراقي (MBC 304):**\n* ✅ جميع الأبعاد والمعايير المفحوصة أولياً مطابقة للمدونة العراقية."

    if "بدون إنترنت" in provider or not api_key.strip():
        return offline_report, "المحرك الاستشاري المحلي المدمج V5 (Offline — بدون إنترنت)"

    system_prompt = (
        "أنت مهندس مدني استشاري خبير بالمدونة العراقية للخرسانة المسلحة (MBC 304) "
        "والدليل القياسي العراقي لتحليل الأسعار. التزم حصراً بالأرقام المحسوبة في البيانات المرفقة أدناه ولا تغيّر أي رقم، "
        "وقدّم إجابة هندسية واضحة ومقنعة باللغة العربية."
    )
    user_payload = f"""
بيانات الحساب القياسي المؤكدة (V5):
- الفقرة الإنشائية: {c['item_name']} ({c['spec_summary_ar']})
- المحافظة والتاريخ والسيناريو: {c['selected_gov']} ({c['selected_month']:02d}/{c['selected_year']} — {c['scen_lbl']})
- الأبعاد: {c['dim_display_str']} | الكمية: {c['final_qty']:,.3f} م³
- الكلفة المباشرة للوحدة: {c['direct_unit']:,.0f} د.ع/م³ (بدون إشراف: {c['direct_no_sup']:,.0f} د.ع/م³)
- السعر القياسي العادل (مع ربح {c['profit_pct']}%): {c['unit_price_final']:,.0f} د.ع/م³
- توقع نموذج {c['ai_model_name']}: {c['ai_unit_pred']:,.0f} د.ع/م³
- عرض سعر المقاول: {c['contractor_price']:,.0f} د.ع/م³ (قالب المقارنة: {c['tpl_name']})
- ملاحظات الكود الإنشائي: {c['code_warnings'] if c['code_warnings'] else 'لا توجد مخالفات مبدئية'}
- مواصفات الكود: {c['code_specs']}

طلب المهندس:
{user_question.strip() if user_question.strip() else 'حلّل السعر وقارن عرض المقاول بالدليل القياسي العراقي وقدّم توصية تفاوضية.'}
"""
    try:
        if "Gemini" in provider:
            ans = _call_gemini_smart_endpoint(
                api_key,
                {"contents": [{"parts": [{"text": system_prompt + "\n\n" + user_payload}]}]},
            )
            return ans, "Google Gemini 2.5 Flash (مربوط بمحرك V5)"
    except Exception as e:
        fallback_note = (
            f"> ⚠️ **تنبيه الاتصال:** تعذر الاتصال بخادم Gemini (`{e}`)، "
            "تم التبديل تلقائياً إلى **المحرك المحلي المدمج بدون إنترنت**:\n\n"
        )
        return fallback_note + offline_report, "الاحتياطي المحلي المدمج (Offline)"

    return offline_report, "المحرك الاستشاري المحلي المدمج V5 (Offline)"


def _offline_guided_chat_step(gen, user_msg: str, c: dict, gov_df_ref: pd.DataFrame, fc_row_ref: pd.Series):
    wiz = st.session_state["chat_wizard_state"]
    parsed = parse_quick_offline_query(user_msg, gov_df_ref["Governorate"].tolist())
    txt = parsed["text"]

    if any(w in txt for w in ("اسعار", "أسعار", "نشرة", "اجور", "أجور")):
        return (
            f"📊 **أسعار المواد الخمسة الأساسية المعتمدة لمحافظة ({c['selected_gov']}) — ({c['selected_month']:02d}/{c['selected_year']} | {c['scen_lbl']}):**\n"
            f"* **السمنت المقاوم:** {c['p_cement_res']:,.0f} د.ع/طن | **حديد التسليح:** {c['p_rebar']:,.0f} د.ع/طن\n"
            f"* **خشب القالب:** {c['p_wood']:,.0f} د.ع/م³ | **الرمل الأسود:** {c['p_sand']:,.0f} د.ع/م³ | **الحصى العادي:** {c['p_gravel']:,.0f} د.ع/م³\n"
            f"* **أجور الكادر:** ماهر **{c['w_skilled']:,.0f}** | نصف ماهر **{c['w_semi']:,.0f}** | غير ماهر **{c['w_unskilled']:,.0f}** | مهندس **{c['w_engineer']:,.0f}** د.ع/يوم.\n\n"
            f"💬 تفضل اكتب مثلاً: `8 أعمدة 40 في 80 ارتفاع 3.2 بغداد C25` أو `12 صب نظافة 1.7 في 1.7 سمك 0.15 البصرة 1:3:6`."
        )

    if any(w in txt for w in ("كود", "مدون", "فحص", "افحص", "mbc")):
        warns = "\n".join(f"* {w}" for w in c["code_warnings"]) if c["code_warnings"] else "* ✅ الأبعاد الحالية مطابقة أولياً لمتطلبات المدونة العراقية MBC 304."
        return (
            f"📐 **نتيجة فحص الفقرة الحالية ({c['item_name']} — `{c['dim_display_str']}`):**\n\n"
            f"{warns}\n\n"
            "💬 إذا تحب نسعّر فقرة جديدة (صب نظافة أو أعمدة)، اكتب نوع الفقرة والأبعاد والمحافظة."
        )

    if parsed["gov"]:
        wiz["gov"] = parsed["gov"]
    if parsed["item_code"] in (1, 2):
        wiz["item_code"] = parsed["item_code"]
    nums = parsed["nums"]
    if len(nums) >= 4:
        wiz["dims"] = (int(max(1, nums[0])), float(nums[1]), float(nums[2]), float(nums[3]))
        wiz["qty_override"] = None
    elif len(nums) == 3:
        wiz["dims"] = (1, float(nums[0]), float(nums[1]), float(nums[2]))
        wiz["qty_override"] = None
    elif len(nums) == 1 and nums[0] > 0:
        wiz["qty_override"] = float(nums[0])
        wiz["dims"] = None

    if wiz["item_code"] is None:
        return (
            "أهلاً بك مهندسنا! حالياً المحرك يدعم التسعير القياسي الدقيق لفقرتين:\n"
            "1️⃣ **صب خرسانة النظافة تحت الأسس (1-1)**\n"
            "2️⃣ **الأعمدة الخرسانية المسلحة**\n\n"
            "كلي: **يا فقرة** تريد نسعّرها، وبأي **محافظة**؟"
        )

    if not wiz["gov"]:
        wiz["gov"] = c["selected_gov"]

    if wiz["dims"] is None and wiz["qty_override"] is None:
        ex = "12 صب نظافة 1.7 في 1.7 سمك 0.15" if wiz["item_code"] == 1 else "8 أعمدة 0.40 في 0.80 ارتفاع 3.2"
        return (
            f"تمام! ثبتنا **{gen.ITEM_SPECS[wiz['item_code']]['name_ar']}** في محافظة **{wiz['gov']}**.\n\n"
            f"هسه اكتبلي **العدد والأبعاد** (مثلاً: `{ex}`) أو **الكمية بالمتر المكعب** (مثلاً: `15 م3`)."
        )

    q_ic = wiz["item_code"]
    q_gov = wiz["gov"]
    q_sp = gen.ITEM_SPECS[q_ic]
    g_row = gov_df_ref[gov_df_ref["Governorate"] == q_gov].iloc[0]
    q_tf = float(g_row["Transport_Factor"])

    if wiz["dims"] is not None:
        cnt, d1, d2, d3 = wiz["dims"]
        if d1 > 5.0:
            d1 /= 100.0
        if d2 > 5.0:
            d2 /= 100.0
        if q_ic == 1 and d3 > 2.0:
            d3 /= 100.0
        elif q_ic == 2 and d3 > 15.0:
            d3 /= 100.0
        q_vol = cnt * d1 * d2 * d3
        q_fw = (2.0 * (d1 + d2)) / max(0.01, d1 * d2)
        dim_lbl = f"{cnt} × ({d1:.2f} × {d2:.2f} × {d3:.2f} م)"
    else:
        q_vol = wiz["qty_override"]
        q_fw = float(q_sp["default_fw_ratio"])
        dim_lbl = f"كمية مباشرة = {q_vol:.2f} م³ (نسبة قالب قياسية {q_fw:.2f} م²/م³)"

    q_c, q_s, q_g = gen.CONCRETE_GRADES[q_sp["default_grade"]]
    scen_sfx = c["scen_sfx"]
    qf, _ = gen.build_feature_dict(
        q_ic,
        cement_kg_net=q_c, sand_m3_net=q_s, gravel_m3_net=q_g,
        cement_price_ton=float(fc_row_ref[f"Cement_Res_Ton{scen_sfx}"]) * q_tf,
        sand_price_m3=float(fc_row_ref[f"Sand_m3{scen_sfx}"]) * q_tf,
        gravel_price_m3=float(fc_row_ref[f"Gravel_m3{scen_sfx}"]) * q_tf,
        wood_price_m3=float(fc_row_ref[f"Wood_m3{scen_sfx}"]) * q_tf,
        rebar_price_ton=float(fc_row_ref[f"Rebar_Ton{scen_sfx}"]) * q_tf,
        rebar_gross_kg_m3=0.0,
        fw_ratio=q_fw,
        is_ready_mix=0,
        w_skilled=float(g_row["Skilled"]),
        w_semi=float(g_row["Semi_Skilled"]),
        w_unskilled=float(g_row["Unskilled"]),
        sup_daily_full=float(g_row["Engineer"] + g_row["Admin"] + g_row["Guard"]),
        sup_load_ratio=c["sup_load_pct"] / 100.0,
    )
    q_res = gen.calculate_direct_unit_rate(q_ic, qf)
    q_unit = q_res["direct_unit"] * (1.0 + c["profit_pct"] / 100.0)
    q_tot = q_unit * q_vol

    wiz["item_code"] = None
    wiz["dims"] = None
    wiz["qty_override"] = None

    note_rebar = " (خرسانة وقالب فقط بدون حديد — لإدخال BBS استخدم القسم العلوي)" if q_ic == 2 else ""
    return (
        f"✅ **نتيجة التسعير القياسي (محرك V5 — {q_gov} | {c['selected_month']:02d}/{c['selected_year']}):**\n\n"
        f"* **الفقرة:** {q_sp['name_ar']}{note_rebar}\n"
        f"* **الأبعاد/الكمية:** `{dim_lbl}` | الحجم = **{q_vol:,.3f} م³**\n"
        f"* **الكلفة المباشرة:** **{q_res['direct_unit']:,.0f} د.ع/م³** (بدون إشراف: {q_res['direct_no_sup']:,.0f} د.ع/م³)\n"
        f"* **سعر الوحدة القياسي (خلط موقعي، ربح {c['profit_pct']}%، إشراف {c['sup_load_pct']}%):** **{q_unit:,.0f} د.ع/م³**\n"
        f"* **الكلفة الإجمالية للفقرة:** **{q_tot:,.0f} د.ع**\n\n"
        "💬 تحب نحسب **فقرة ثانية**، لو تسأل عن الأسعار وفحص الكود؟"
    )


def run_interactive_chat_turn(gen, provider: str, api_key: str, user_msg: str, chat_history: list, c: dict, gov_df_ref: pd.DataFrame, fc_row_ref: pd.Series):
    if "Gemini" in provider and api_key.strip():
        sys_instruction = (
            "أنت مهندس مدني استشاري عراقي ذكي داخل نظام التسعير الهندسي V5. "
            "تحدث بلهجة عربية/عراقية هندسية مهذبة وواضحة. يدعم النظام حالياً فقرتين فقط: "
            "صب خرسانة النظافة تحت الأسس (1-1) والأعمدة الخرسانية المسلحة، والمواد الأساسية الخمسة فقط "
            "(السمنت المقاوم، الرمل، الحصى، خشب القالب، حديد التسليح). "
            "التزم حصراً بالبيانات الحية المرفقة أدناه ولا تغير أي رقم:\n"
            f"- المحافظة: {c['selected_gov']} | التاريخ: {c['selected_month']:02d}/{c['selected_year']} | السيناريو: {c['scen_lbl']} | الربح: {c['profit_pct']}%\n"
            f"- المواد الخمسة الحية: سمنت مقاوم={c['p_cement_res']:,.0f} د/طن، حديد تسليح={c['p_rebar']:,.0f} د/طن، "
            f"خشب قالب={c['p_wood']:,.0f} د/م³، رمل={c['p_sand']:,.0f} د/م³، حصى={c['p_gravel']:,.0f} د/م³\n"
            f"- أجور الكادر في {c['selected_gov']}: ماهر={c['w_skilled']:,.0f}، نصف ماهر={c['w_semi']:,.0f}، "
            f"غير ماهر={c['w_unskilled']:,.0f}، مهندس={c['w_engineer']:,.0f}، إداري={c['w_admin']:,.0f}، حارس={c['w_guard']:,.0f} د/يوم\n"
            f"- الفقرة المعروضة حالياً: {c['item_name']} ({c['spec_summary_ar']}) | {c['dim_display_str']} | "
            f"الكمية={c['final_qty']:,.3f} م³ | مباشر={c['direct_unit']:,.0f} د/م³ | سعر الوحدة={c['unit_price_final']:,.0f} د/م³ | "
            f"الإجمالي={c['total_part_price']:,.0f} د.ع\n"
            f"- فحص الكود MBC 304: {c['code_warnings'] if c['code_warnings'] else 'مطابق أولياً للكود العراقي MBC 304'}"
        )
        contents_payload = [
            {"role": "user" if t["role"] == "user" else "model", "parts": [{"text": t["content"]}]}
            for t in chat_history[-10:]
        ]
        try:
            ans = _call_gemini_smart_endpoint(
                api_key,
                {"systemInstruction": {"parts": [{"text": sys_instruction}]}, "contents": contents_payload},
            )
            return ans, "Google Gemini 2.5 Flash (محادثة تفاعلية حية)"
        except Exception as e:
            prefix = f"> ⚠️ **ملاحظة:** تعذر الاتصال بخادم Gemini (`{e}`)، تم الرد عبر **المساعد المحلي المدمج بدون إنترنت**:\n\n"
            return prefix + _offline_guided_chat_step(gen, user_msg, c, gov_df_ref, fc_row_ref), "المساعد المحلي المدمج (Offline)"

    return _offline_guided_chat_step(gen, user_msg, c, gov_df_ref, fc_row_ref), "المساعد التفاعلي المحلي المدمج V5 (Offline)"


# ==============================================================================
# 6. التطبيق الرئيسي (واجهة Streamlit)
# ==============================================================================
def main():
    st.set_page_config(
        page_title="نظام الذكاء الاصطناعي للتسعير الهندسي - العراق (V5)",
        page_icon="🏗️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown("""
    <style>
        .main, .stApp { direction: rtl; text-align: right; }
        section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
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
        .ok-box { background:#ecfdf5; border-right:4px solid #10b981; padding:9px 13px; border-radius:6px; margin:5px 0; color:#065f46; }
        .warn-box { background:#fffbeb; border-right:4px solid #f59e0b; padding:9px 13px; border-radius:6px; margin:5px 0; color:#92400e; }
        .err-box { background:#fef2f2; border-right:4px solid #ef4444; padding:9px 13px; border-radius:6px; margin:5px 0; color:#991b1b; }
        [data-testid="stMetric"] {
            background-color: #F8FAFC; border: 1px solid #E2E8F0;
            border-radius: 8px; padding: 10px 12px; direction: rtl; margin-bottom: 6px;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] > div {
            font-size: 0.85rem !important; white-space: normal !important;
            overflow: visible !important; text-overflow: clip !important; line-height: 1.3 !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {
            font-size: 1.15rem !important; font-weight: 700 !important;
            white-space: normal !important; overflow: visible !important;
            text-overflow: clip !important; word-break: keep-all !important;
            line-height: 1.35 !important; direction: rtl !important;
        }
        [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div {
            font-size: 0.80rem !important; white-space: normal !important;
        }
        @media (max-width: 900px) {
            .block-container { padding: 1.1rem 0.8rem !important; }
            [data-testid="stHorizontalBlock"] { flex-direction: column !important; }
            [data-testid="column"] { width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important; }
            [data-testid="stMetricValue"] { font-size: 1.08rem !important; }
            h1 { font-size: 1.35rem !important; }
            h2 { font-size: 1.15rem !important; }
            h3 { font-size: 1.05rem !important; }
        }
    </style>
    """, unsafe_allow_html=True)

    # تهيئة حالة الجلسة
    st.session_state.setdefault("is_activated", False)
    st.session_state.setdefault("boq_list", [])
    st.session_state.setdefault("ai_chat_history", [
        {
            "role": "assistant",
            "content": (
                "أهلاً بك مهندسنا! أنا المستشار الذكي لنظام التسعير الهندسي V5.\n\n"
                "تفضل اكتب مثلاً: **12 صب نظافة 1.7 في 1.7 سمك 0.15 البصرة** أو **8 أعمدة 40 في 80 ارتفاع 3.2 بغداد**، "
                "أو اسألني عن **أسعار النشرة** أو **فحص الكود الإنشائي**."
            ),
        }
    ])
    st.session_state.setdefault("chat_wizard_state", {"gov": None, "item_code": None, "dims": None, "qty_override": None})
    st.session_state.setdefault("field_val_df", pd.DataFrame([
        {"Project_Ref": "مثال (بدّله بعرض حقيقي)", "Governorate": "البصرة", "Item": "صب النظافة", "System_Price_IQD": 168069.0, "Market_Quote_IQD": np.nan, "Notes": "أدخل عرض المقاول الفعلي"},
        {"Project_Ref": "مثال (بدّله بعرض حقيقي)", "Governorate": "بغداد", "Item": "الأعمدة المسلحة", "System_Price_IQD": 628627.0, "Market_Quote_IQD": np.nan, "Notes": "أدخل عرض المقاول الفعلي"},
    ]))

    # 1) بوابة التفعيل (مفتاح: 2026)
    if not render_activation_gate():
        return

    # 2) تحميل وحدة V5 والبيانات والنماذج
    try:
        gen = load_generator_module()
        gov_df, fc_df, bt_df, bundle = load_assets(gen.MODEL_VERSION)
    except Exception as e:
        st.error(f"❌ خطأ في تحميل ملفات النظام: {e}")
        return

    # 3) القائمة الجانبية لتخصيص هوية الشركة (White-Label)
    with st.sidebar:
        st.header("🏢 إعدادات هوية الشركة / الدائرة")
        st.caption("ارفع شعار شركتك ليظهر في الواجهة وتقرير الـ PDF الرسمي:")
        uploaded_logo = st.file_uploader("رفع شعار الشركة (PNG / JPG)", type=["png", "jpg", "jpeg"])
        company_en_name = st.text_input("اسم الشركة بالإنجليزية (للتقرير PDF)", value="AL-MUTHANNA ENGINEERING & CONTRACTING CO.")
        company_ar_name = st.text_input("اسم الشركة / الدائرة بالعربية", value="شركة المثنى للمقاولات والاستشارات الهندسية")
        st.divider()
        st.markdown("### 🎓 حقوق التطوير والإشراف")
        st.info("**إشراف:** د. علي خليل\n\n**إعداد:** م. سجاد علي، جعفر صادق، مسلم سعد، محمد أحمد")
        st.caption(f"الإصدار: `{gen.MODEL_VERSION}` | `ezdxf`: {'متوفر' if HAS_EZDXF else 'بديل R12 مدمج'} | `FPDF`: {'متوفر' if HAS_FPDF else 'غير مثبت'}")
        if st.button("🔒 قفل البرنامج"):
            st.session_state["is_activated"] = False
            st.rerun()

    # 4) الترويسة الرئيسية
    head_col1, head_col2 = st.columns([4, 1])
    with head_col1:
        st.title(f"🏗️ {company_ar_name}")
        st.subheader("النظام الذكي للتسعير الهندسي (V5) — صب النظافة تحت الأسس (1-1) والأعمدة الخرسانية المسلحة (2026–2030)")
    with head_col2:
        if uploaded_logo is not None:
            st.image(uploaded_logo, width=130)

    # 5) مساحة الإدخال والتسعير القياسي (بنفس توزيع التصميم الأصلي col1 + col2)
    col1, col2 = st.columns([1.05, 1.32])

    with col1:
        st.header("1️⃣ نوع المنشأ والموقع والأسعار")
        project_name = st.text_input("اسم المشروع", value="مشروع إنشاء مجمع إداري وسكني متكامل")

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            building_choice = st.selectbox("نوع المنشأ الهندسي", options=BUILDING_TYPES, index=0)
        with b_col2:
            ic = st.selectbox(
                "الفقرة الإنشائية (مدعومة في V5)",
                options=[1, 2],
                format_func=lambda k: gen.ITEM_SPECS[k]["name_ar"],
                index=0,
            )
        sp = gen.ITEM_SPECS[ic]

        gov_list = gov_df["Governorate"].tolist()
        g_col1, g_col2, g_col3, g_col4 = st.columns([1.25, 0.85, 0.75, 1.15])
        with g_col1:
            selected_gov = st.selectbox("المحافظة", options=gov_list, index=gov_list.index("بغداد"))
        with g_col2:
            selected_year = int(st.selectbox("السنة", options=[2026, 2027, 2028, 2029, 2030], index=0))
        with g_col3:
            selected_month = int(st.selectbox("الشهر", options=list(range(1, 13)), index=9))
        with g_col4:
            scen_lbl = st.selectbox("السيناريو", options=["أساسي (Base)", "متفائل (Opt)", "متشائم (Pess)"], index=0)

        scen_sfx = "_Base" if "أساسي" in scen_lbl else ("_Opt" if "متفائل" in scen_lbl else "_Pess")
        gov_row = gov_df[gov_df["Governorate"] == selected_gov].iloc[0]
        tf_val = float(gov_row["Transport_Factor"])
        fc_row = fc_df[(fc_df["Year"] == selected_year) & (fc_df["Month"] == selected_month)].iloc[0]

        if "تقديري" in str(gov_row["Data_Source"]):
            st.warning(f"⚠️ أجور {selected_gov}: {gov_row['Data_Source']} | معامل النقل: {tf_val:.2f}")
        else:
            st.info(f"✅ أجور {selected_gov}: {gov_row['Data_Source']} | معامل النقل: {tf_val:.2f}")

        if selected_year == 2026 and selected_month <= 10:
            st.caption(f"🟢 مصدر أسعار {selected_year}/{selected_month:02d}: **{fc_row['Data_Status']}**")
        elif selected_year == 2026:
            st.caption(f"🟡 مصدر أسعار {selected_year}/{selected_month:02d}: **تقديري (استكمال 2026 — خارج النشرات العشر)**")
        else:
            st.caption(f"🔵 مصدر أسعار {selected_year}/{selected_month:02d}: **{fc_row['Data_Status']}**")

        with st.expander("🌍 منشأ المواد الخمسة الأساسية (معاملات نشرة تشرين الأول 2026)", expanded=False):
            o1, o2 = st.columns(2)
            cem_org = o1.selectbox("السمنت المقاوم", list(gen.ORIGIN_MULTIPLIERS["Cement_Res"].keys()))
            m_cem = o2.slider("ضبط معامل السمنت", 1.00, 1.25, float(gen.ORIGIN_MULTIPLIERS["Cement_Res"][cem_org]), 0.005)
            r1o, r2o = st.columns(2)
            reb_org = r1o.selectbox("حديد التسليح", list(gen.ORIGIN_MULTIPLIERS["Rebar"].keys()))
            m_reb = r2o.slider("ضبط معامل الحديد", 1.00, 1.15, float(gen.ORIGIN_MULTIPLIERS["Rebar"][reb_org]), 0.005)
            w1o, w2o = st.columns(2)
            wood_org = w1o.selectbox("خشب القالب", list(gen.ORIGIN_MULTIPLIERS["Wood"].keys()))
            m_wood = w2o.slider("ضبط معامل الخشب", 1.00, 1.20, float(gen.ORIGIN_MULTIPLIERS["Wood"][wood_org]), 0.005)
            ag1, ag2 = st.columns(2)
            sand_type = ag1.selectbox("نوع الرمل", list(gen.AGG_ALTERNATIVES["Sand"].keys()))
            gravel_type = ag2.selectbox("نوع الحصى", list(gen.AGG_ALTERNATIVES["Gravel"].keys()))

        base_cem = float(fc_row[f"Cement_Res_Ton{scen_sfx}"]) * tf_val * m_cem
        base_sand = float(fc_row[f"Sand_m3{scen_sfx}"]) * tf_val * float(gen.AGG_ALTERNATIVES["Sand"][sand_type])
        base_gravel = float(fc_row[f"Gravel_m3{scen_sfx}"]) * tf_val * float(gen.AGG_ALTERNATIVES["Gravel"][gravel_type])
        base_wood = float(fc_row[f"Wood_m3{scen_sfx}"]) * tf_val * m_wood
        base_rebar = float(fc_row[f"Rebar_Ton{scen_sfx}"]) * tf_val * m_reb

        override_prices = st.checkbox("تفعيل التعديل اليدوي لأسعار المواد (د.ع)", value=False)
        if override_prices:
            pm1, pm2, pm3 = st.columns(3)
            p_cement_res = float(pm1.number_input("سمنت مقاوم (طن)", min_value=0.0, value=float(round(base_cem, -2)), step=1000.0))
            p_sand = float(pm2.number_input("رمل (م³)", min_value=0.0, value=float(round(base_sand, -2)), step=500.0))
            p_gravel = float(pm3.number_input("حصى (م³)", min_value=0.0, value=float(round(base_gravel, -2)), step=500.0))
            pm4, pm5 = st.columns(2)
            p_wood = float(pm4.number_input("خشب قالب (م³)", min_value=0.0, value=float(round(base_wood, -2)), step=5000.0))
            p_rebar = float(pm5.number_input("حديد تسليح (طن)", min_value=0.0, value=float(round(base_rebar, -2)), step=5000.0))
        else:
            p_cement_res, p_sand, p_gravel, p_wood, p_rebar = base_cem, base_sand, base_gravel, base_wood, base_rebar
            st.caption(
                f"الأسعار الحية: سمنت **{p_cement_res:,.0f}** | رمل **{p_sand:,.0f}** | "
                f"حصى **{p_gravel:,.0f}** | خشب **{p_wood:,.0f}** | حديد **{p_rebar:,.0f}** د.ع"
            )

        with st.expander("👷 أجور الكادر، الفرق، وتحميل الإشراف", expanded=False):
            override_wages = st.checkbox("تعديل الأجور يدوياً عن جدول المحافظة", value=False)
            if override_wages:
                wg1, wg2, wg3 = st.columns(3)
                w_skilled = float(wg1.number_input("ماهر (د/يوم)", min_value=0.0, value=float(gov_row["Skilled"]), step=5000.0))
                w_semi = float(wg2.number_input("نصف ماهر (د/يوم)", min_value=0.0, value=float(gov_row["Semi_Skilled"]), step=5000.0))
                w_unskilled = float(wg3.number_input("غير ماهر (د/يوم)", min_value=0.0, value=float(gov_row["Unskilled"]), step=5000.0))
                wg4, wg5, wg6 = st.columns(3)
                w_engineer = float(wg4.number_input("مهندس (د/يوم)", min_value=0.0, value=float(gov_row["Engineer"]), step=5000.0))
                w_admin = float(wg5.number_input("إداري (د/يوم)", min_value=0.0, value=float(gov_row["Admin"]), step=5000.0))
                w_guard = float(wg6.number_input("حارس (د/يوم)", min_value=0.0, value=float(gov_row["Guard"]), step=5000.0))
            else:
                w_skilled = float(gov_row["Skilled"])
                w_semi = float(gov_row["Semi_Skilled"])
                w_unskilled = float(gov_row["Unskilled"])
                w_engineer = float(gov_row["Engineer"])
                w_admin = float(gov_row["Admin"])
                w_guard = float(gov_row["Guard"])
            sc1, sc2, sc3 = st.columns(3)
            guard_cnt = int(sc1.number_input("عدد الحراس", min_value=0, max_value=10, value=1, step=1))
            num_crews = int(sc2.number_input("فرق متوازية", min_value=1, max_value=10, value=1, step=1))
            custom_sup_days = float(sc3.number_input("أيام إشراف مخصصة (0=تلقائي)", min_value=0.0, value=0.0, step=0.5))

        sl1, sl2 = st.columns(2)
        sup_load_pct = int(sl1.slider("نسبة تحميل الإشراف (%)", 0, 100, 100, 5, help="0% للمقارنة مع مقاول بدون إشراف"))
        profit_pct = int(sl2.slider("الربح والمصاريف الإدارية (%)", 0, 40, 15, 1))

    with col2:
        st.header("2️⃣ أبعاد ومواصفات الفقرة")
        mix_mode = st.radio(
            "طريقة التجهيز:",
            ["خلط موقعي (مع الهدر القياسي 5%/8%/8%)", "خرسانة جاهزة (بدون هدر موقعي للمواد)"],
            horizontal=True,
        )
        is_rm = 1 if "جاهزة" in mix_mode else 0

        default_pour = float(sp["pour_prod_rm_m3_day"] if is_rm else sp["pour_prod_site_m3_day"])
        pc1, pc2, pc3 = st.columns(3)
        pour_prod_in = float(pc1.number_input(
            "إنتاجية الصب (م³/يوم)", min_value=5.0, value=default_pour, step=2.0,
            key=f"pour_p_{ic}_{is_rm}",
        ))
        fw_prod_in = float(pc2.number_input(
            "إنتاجية القالب (م²/يوم)", min_value=2.0, value=float(sp["fw_prod_m2_day"]), step=1.0,
            key=f"fw_p_{ic}",
        ))
        fw_reuse_in = float(pc3.number_input(
            "مرات استخدام الخشب", min_value=2.0, value=float(sp["fw_reuse"]), step=1.0,
            key=f"fw_r_{ic}",
        ))

        if is_rm:
            rm1, rm2 = st.columns(2)
            rm_fee = float(rm1.number_input("كلفة الخبط والنقل والضخ (د.ع/م³)", min_value=0.0, value=float(sp["default_rm_fee"]), step=2500.0))
            mob_fee_total = float(rm2.number_input("أجر استدعاء مضخة ثابت (د.ع)", min_value=0.0, value=0.0, step=25000.0))
            equip_rate_in = 0.0
        else:
            rm_fee = 0.0
            eq1, eq2 = st.columns(2)
            equip_rate_in = float(eq1.number_input("إيجار الخباطة والهزاز (د.ع/يوم صب فقط)", min_value=0.0, value=float(sp["equip_daily_site"]), step=5000.0))
            mob_fee_total = float(eq2.number_input("نقل ومقطوعيات موقعية ثابتة (د.ع)", min_value=0.0, value=0.0, step=10000.0))

        grade_opts = list(gen.CONCRETE_GRADES.keys()) + ["تخصيص يدوي"]
        sel_grade = st.selectbox("رتبة الخرسانة / نسبة الخلط:", grade_opts, index=grade_opts.index(sp["default_grade"]))
        if sel_grade == "تخصيص يدوي":
            g1, g2, g3 = st.columns(3)
            c_net = float(g1.number_input("سمنت صافي (كغم/م³)", min_value=50.0, value=400.0 if ic == 2 else 222.0, step=5.0))
            s_net = float(g2.number_input("رمل صافي (م³/م³)", min_value=0.1, value=0.41 if ic == 2 else 0.46, step=0.01))
            g_net = float(g3.number_input("حصى صافي (م³/م³)", min_value=0.2, value=0.82 if ic == 2 else 0.92, step=0.01))
        else:
            c_net, s_net, g_net = gen.CONCRETE_GRADES[sel_grade]
            st.caption(f"المكونات الصافية/م³: سمنت `{c_net:.0f} كغم` | رمل `{s_net:.2f} م³` | حصى `{g_net:.2f} م³`")

        include_rebar = False
        include_rebar_in_sup = False
        bbs_res = None
        rb_gross_kg_m3 = 0.0
        n_long, d_main_mm, d_tie_mm, s_tie_cm, cov_cm = 12, 20.0, 10.0, 15.0, 4.0

        if ic == 1:
            d1c, d2c, d3c, d4c = st.columns(4)
            count_n = int(d1c.number_input("عدد الأسس", min_value=1, value=12, step=1))
            len_m = float(d2c.number_input("الطول (م)", min_value=0.3, value=1.70, step=0.1))
            wid_m = float(d3c.number_input("العرض (م)", min_value=0.3, value=1.70, step=0.1))
            t_cm = float(d4c.number_input("السمك (سم)", min_value=5.0, value=15.0, step=1.0))
            h_m = t_cm / 100.0
            vol_m3 = count_n * len_m * wid_m * h_m
            fw_mode = st.radio("نسبة القالب الخشبي:", ["حساب فعلي من محيط الأسس", "معادلة الدليل القياسي (2.75 م²/م³)"], horizontal=True)
            fw_ratio = (2.0 * (len_m + wid_m) / (len_m * wid_m)) if "فعلي" in fw_mode else 2.75
            audit_notes, code_specs = audit_mbc304_blinding(t_cm, True)
            dim_display_str = f"{count_n} x ({len_m:.2f}x{wid_m:.2f}x{h_m:.2f} m)"
            spec_summary_ar = f"{sel_grade} | {'خرسانة جاهزة' if is_rm else 'خلط موقعي'}"
            diag_params = {"len_m": len_m, "wid_m": wid_m, "h_m": h_m, "count_n": count_n}
        else:
            d1c, d2c, d3c, d4c = st.columns(4)
            count_n = int(d1c.number_input("عدد الأعمدة", min_value=1, value=8, step=1))
            b_cm = float(d2c.number_input("العرض b (سم)", min_value=15.0, value=40.0, step=5.0))
            d_cm = float(d3c.number_input("العمق d (سم)", min_value=15.0, value=80.0, step=5.0))
            h_m = float(d4c.number_input("الارتفاع H (م)", min_value=1.0, value=3.20, step=0.1))
            len_m, wid_m = b_cm / 100.0, d_cm / 100.0
            vol_m3 = count_n * len_m * wid_m * h_m
            fw_ratio = (2.0 * (len_m + wid_m)) / (len_m * wid_m)

            rc1, rc2 = st.columns(2)
            include_rebar = rc1.checkbox("تضمين حديد التسليح وتفريده (BBS)", value=True)
            if include_rebar:
                rb_seq = rc2.radio("تسلسل الحدادة مع القالب:", ["متتابعة (تُضاف للإشراف)", "متوازية (لا تُضاف للإشراف)"], horizontal=True)
                include_rebar_in_sup = "متتابعة" in rb_seq
                r1, r2, r3, r4, r5 = st.columns(5)
                n_long = int(r1.number_input("عدد الطولية", min_value=4, value=12, step=1))
                d_main_mm = float(r2.selectbox("قطر الطولي (ملم)", [12, 14, 16, 18, 20, 22, 25], index=4))
                lap_factor = float(r3.number_input("معامل التراكب (×d)", min_value=30.0, value=45.0, step=5.0))
                d_tie_mm = float(r4.selectbox("قطر الأتاري (ملم)", [8, 10, 12], index=1))
                s_tie_cm = float(r5.number_input("تباعد الأتاري (سم)", min_value=5.0, value=15.0, step=1.0))
                cov_cm = float(st.number_input("الغطاء الخرساني (سم)", min_value=2.0, value=4.0, step=0.5))
                bbs_res = calc_column_bbs(gen, len_m, wid_m, h_m, count_n, n_long, d_main_mm, lap_factor, d_tie_mm, s_tie_cm, cov_cm)
                rb_gross_kg_m3 = bbs_res["gross_kg"] / vol_m3

            audit_notes, code_specs = audit_mbc304_column(b_cm, d_cm, h_m, n_long, d_main_mm, d_tie_mm, s_tie_cm, cov_cm, include_rebar)
            dim_display_str = f"{count_n} x ({b_cm:.0f}x{d_cm:.0f}cm, H={h_m:.2f}m)"
            rebar_txt = f"تسليح {n_long}Φ{int(d_main_mm)} + Φ{int(d_tie_mm)}@{int(s_tie_cm)}" if include_rebar else "بدون حديد"
            spec_summary_ar = f"{sel_grade} | {'جاهزة' if is_rm else 'موقعي'} | {rebar_txt}"
            diag_params = {
                "len_m": len_m, "wid_m": wid_m, "h_m": h_m, "count_n": count_n,
                "include_rebar": include_rebar, "n_long": n_long, "d_main_mm": d_main_mm, "cov_cm": cov_cm,
            }

        dg_col, au_col = st.columns([1.05, 1.0])
        diagram_png = render_engineering_diagram(ic, diag_params)
        with dg_col:
            st.image(diagram_png, use_container_width=True, caption="المخطط الهندسي التوضيحي (بالمتر)")
        with au_col:
            st.markdown("#### 🔍 تدقيق أولي بالمدونة العراقية (MBC 304)")
            for lvl, msg in audit_notes:
                css = "ok-box" if lvl == "ok" else ("warn-box" if lvl == "warn" else "err-box")
                st.markdown(f'<div class="{css}">{msg}</div>', unsafe_allow_html=True)

    # 6) الحساب القياسي + توقع نموذج الذكاء الاصطناعي من V5
    sup_daily_full = w_engineer + w_admin + guard_cnt * w_guard
    custom_sup_per_m3 = (custom_sup_days / vol_m3) if (custom_sup_days > 0 and vol_m3 > 0) else 0.0
    mob_per_m3 = (mob_fee_total / vol_m3) if vol_m3 > 0 else 0.0

    feats, meta = gen.build_feature_dict(
        ic,
        cement_kg_net=c_net, sand_m3_net=s_net, gravel_m3_net=g_net,
        cement_price_ton=p_cement_res, sand_price_m3=p_sand, gravel_price_m3=p_gravel,
        wood_price_m3=p_wood, rebar_price_ton=p_rebar, rebar_gross_kg_m3=rb_gross_kg_m3,
        fw_ratio=fw_ratio, is_ready_mix=is_rm, rm_fee_per_m3=rm_fee, mob_fee_per_m3=mob_per_m3,
        w_skilled=w_skilled, w_semi=w_semi, w_unskilled=w_unskilled, sup_daily_full=sup_daily_full,
        num_crews=num_crews, include_rebar_in_sup=include_rebar_in_sup,
        sup_load_ratio=sup_load_pct / 100.0, custom_sup_days_per_m3=custom_sup_per_m3,
        fw_reuse=fw_reuse_in, fw_prod_m2_day=fw_prod_in,
        pour_prod_m3_day=pour_prod_in, equip_daily_rate=equip_rate_in,
    )

    exact_res = gen.calculate_direct_unit_rate(ic, feats)
    direct_unit = float(exact_res["direct_unit"])
    unit_price_final = direct_unit * (1.0 + profit_pct / 100.0)
    total_part_price = unit_price_final * vol_m3

    ai_model_name = bundle["model_names"][ic]
    ai_feats = bundle["features"][ic]
    ai_direct = float(bundle["models"][ic].predict(pd.DataFrame([feats])[ai_feats])[0])
    ai_unit_pred = ai_direct * (1.0 + profit_pct / 100.0)
    ai_r2_score = float(bundle["metrics"][ic]["best"]["r2"])

    st.info(
        f"🤖 محرك الذكاء الاصطناعي النشط للفقرة: **{ai_model_name}** "
        f"(Hold-out R²: **{ai_r2_score:.4f}%**) | "
        f"التنبؤ الزمني: **Scaled Ridge (2026–2030)** | "
        f"المستشار: **المحلي المدمج + Google Gemini 2.5 Flash** | المرجع: **نشرة وزارة التخطيط ت1 2026 و MBC 304**"
    )

    st.header("3️⃣ التسعير القياسي وتحليل المواد والكادر")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("الكمية الكلية", f"{vol_m3:,.3f} م³")
    m2.metric("نسبة القالب", f"{fw_ratio:.2f} م²/م³")
    m3.metric("السعر النهائي (قياسي)", f"{unit_price_final:,.0f} د.ع/م³")
    m4.metric(f"توقع AI ({ai_model_name})", f"{ai_unit_pred:,.0f} د.ع/م³", delta=f"{ai_unit_pred - unit_price_final:+,.0f} د.ع")
    m5.metric("الإجمالي للفقرة", f"{total_part_price:,.0f} د.ع")

    est_days_total = meta["raw_site_days_per_m3"] * vol_m3 / num_crews
    st.caption(
        f"تفصيل الكلفة المباشرة/م³: مواد خرسانة **{exact_res['conc_mat']:,.0f}** + خشب **{exact_res['wood_mat']:,.0f}** + "
        f"حديد وسيم **{exact_res['rb_mat']:,.0f}** + نجارة **{meta['fw_labor']:,.0f}** + صب **{meta['pour_labor']:,.0f}** + "
        f"حدادة **{meta['rb_labor']:,.0f}** + معدات صب **{exact_res['equip_cost']:,.0f}** + "
        f"ضخ/مقطوعية **{exact_res['fixed_cost']:,.0f}** + إشراف ({sup_load_pct}%) **{exact_res['sup_cost']:,.0f}** = "
        f"**{direct_unit:,.0f} د.ع/م³** | بدون إشراف: **{exact_res['direct_no_sup']:,.0f} د.ع/م³** | "
        f"المدة التقديرية ({num_crews} فرق): **{max(1, math.ceil(est_days_total))} يوم** "
        f"(أيام الصب الفعلية: {meta['pour_days'] * vol_m3:.2f} يوم)"
    )

    if bbs_res is not None:
        with st.expander(f"🔩 جدول تفريد حديد التسليح (BBS) — الإجمالي مع الهدر 5%: {bbs_res['gross_kg']:,.1f} كغم ({rb_gross_kg_m3:.1f} كغم/م³)", expanded=True):
            st.dataframe(bbs_res["bbs_df"], use_container_width=True, hide_index=True)

    sens_df_now = compute_sensitivity(gen, ic, feats, profit_pct)
    if not sens_df_now.empty:
        with st.expander("📊 تحليل الحساسية السريع (Tornado Chart — أثر ±10% على سعر المتر المكعب)", expanded=False):
            sc_a, sc_b = st.columns([1.25, 1.0])
            sc_a.image(render_tornado_chart(sens_df_now), use_container_width=True)
            sc_b.dataframe(sens_df_now.sort_values("التغير الكلي (د.ع/م³)", ascending=False), use_container_width=True, hide_index=True)

    if st.button("➕ إضافة هذه الفقرة إلى جدول الكميات الكلي للمشروع (BOQ)"):
        mat_eq_unit = (
            exact_res["conc_mat"] + exact_res["wood_mat"] + exact_res["rb_mat"]
            + exact_res["equip_cost"] + exact_res["fixed_cost"]
        )
        idx_next = len(st.session_state["boq_list"]) + 1
        st.session_state["boq_list"].append({
            "ت": idx_next,
            "الفقرة": sp["name_ar"],
            "نوع الفقرة_EN": f"{sp['name_en']} ({'RM' if is_rm else 'Site'})",
            "الرتبة": sel_grade,
            "الخلط": "جاهزة" if is_rm else "موقعي",
            "العدد": count_n,
            "الأبعاد": dim_display_str,
            "الوحدة": sp["unit_ar"],
            "الكمية": round(vol_m3, 3),
            "الحديد مع الهدر (كغم)": round(bbs_res["gross_kg"], 1) if bbs_res else 0.0,
            "مباشر بدون إشراف": round(exact_res["direct_no_sup"], 0),
            "سعر الوحدة (د.ع)": round(unit_price_final, 0),
            "توقع AI (د.ع)": round(ai_unit_pred, 0),
            "كلفة المواد والمعدات (د.ع)": round(mat_eq_unit * vol_m3, 0),
            "كلفة العمال (د.ع)": round(exact_res["labor_total"] * vol_m3, 0),
            "كلفة الإشراف والإدارة (د.ع)": round(exact_res["sup_cost"] * vol_m3, 0),
            "المبلغ الإجمالي (دينار)": round(total_part_price, 0),
            "_meta": {
                "item_code": ic,
                "len_m": float(len_m),
                "wid_m": float(wid_m),
                "h_m": float(h_m),
                "count_n": int(count_n),
                "bbs_records": bbs_res["bbs_df"].to_dict("records") if bbs_res else [],
                "diagram_png": diagram_png,
            },
        })
        st.success(f"✅ تمت إضافة الفقرة رقم ({idx_next}) إلى جدول الكميات بنجاح.")

    st.divider()

    # ==========================================================================
    # 7. التبويبات الـ 4 المتكاملة (بنفس ترتيب التصميم الأصلي)
    # ==========================================================================
    tab1, tab_ai, tab2, tab3 = st.tabs([
        "📋 جدول الكميات (BOQ) والتصدير (PDF + Excel + AutoCAD)",
        "🏛️ المستشار الذكي (المحادثة التفاعلية + مدقق المقاولين والكود)",
        "👷 جدول أجور العاملين الرسمي (18 محافظة)",
        "📈 التنبؤ بالأسعار (2026–2030) وأداء نماذج AI",
    ])

    # ----------------------- تبويب 1: BOQ والتصدير -----------------------
    with tab1:
        boq_list = st.session_state["boq_list"]
        if not boq_list:
            st.info("ℹ️ جدول الكميات فارغ حالياً. اضبط أبعاد الفقرة في الأعلى ثم اضغط على زر (➕ إضافة هذه الفقرة إلى جدول الكميات الكلي للمشروع).")
        else:
            raw_df = pd.DataFrame(boq_list)
            display_df = raw_df.drop(columns=["نوع الفقرة_EN", "_meta"], errors="ignore").copy()
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            grand_total = float(raw_df["المبلغ الإجمالي (دينار)"].sum())
            tot_mat_eq = float(raw_df["كلفة المواد والمعدات (د.ع)"].sum())
            tot_lab_all = float(raw_df["كلفة العمال (د.ع)"].sum())
            tot_sup_all = float(raw_df["كلفة الإشراف والإدارة (د.ع)"].sum())
            tot_profit = grand_total - (tot_mat_eq + tot_lab_all + tot_sup_all)

            st.markdown("### 📊 الملخص المالي الكلي للمشروع:")
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("الكلفة الإجمالية", f"{grand_total:,.0f} د.ع")
            s2.metric("مواد ومعدات (مباشر)", f"{tot_mat_eq:,.0f} د.ع")
            s3.metric("أجور عمال (مباشر)", f"{tot_lab_all:,.0f} د.ع")
            s4.metric("إشراف وإدارة (مباشر)", f"{tot_sup_all:,.0f} د.ع")
            s5.metric("أرباح ومصاريف إدارية", f"{tot_profit:,.0f} د.ع")

            bbs_rows = []
            for it in boq_list:
                for r in it["_meta"].get("bbs_records", []):
                    rc = {"رقم الفقرة": it["ت"], "الفقرة": it["الفقرة"]}
                    rc.update(r)
                    bbs_rows.append(rc)
            bbs_all_df = pd.DataFrame(bbs_rows) if bbs_rows else None

            b_en_lbl = get_en_building_label(building_choice)
            gov_en_note = f"GovFactor={tf_val:.2f} | {selected_year}-{selected_month:02d} ({scen_sfx.strip('_')})"
            last_diag_png = boq_list[-1]["_meta"].get("diagram_png", diagram_png)

            st.markdown("### 📥 تصدير الملفات الهندسية المعتمدة:")
            ex1, ex2, ex3, ex4 = st.columns(4)
            excel_bytes = build_excel_bytes(
                display_df, project_name, company_ar_name,
                tot_mat_eq, tot_lab_all, tot_sup_all, tot_profit, grand_total,
                bbs_all_df=bbs_all_df, sens_df=sens_df_now, bt_df=bt_df, fc_df=fc_df,
            )
            ex1.download_button(
                "📊 تحميل Excel شامل ومنسق",
                data=excel_bytes,
                file_name=f"BOQ_Iraq_V5_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

            dxf_bytes = generate_autocad_dxf(boq_list, b_en_lbl)
            ex2.download_button(
                "📐 مخطط أوتوكاد (DXF بالمتر)",
                data=dxf_bytes,
                file_name=f"Structural_Plan_V5_{datetime.now().strftime('%Y%m%d')}.dxf",
                mime="application/dxf",
            )

            if HAS_FPDF:
                pdf_bytes = generate_official_pdf(
                    boq_list, grand_total, company_en_name, uploaded_logo,
                    b_en_lbl, gov_en_note, last_diag_png,
                )
                ex3.download_button(
                    "📄 التقرير الرسمي (PDF)",
                    data=pdf_bytes,
                    file_name=f"BOQ_Report_V5_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                )
            else:
                ex3.caption("ثبّت fpdf2 لتفعيل PDF.")

            if ex4.button("🗑️ مسح جدول الكميات"):
                st.session_state["boq_list"] = []
                st.rerun()

            with st.expander("🖼️ معاينة المخطط الهندسي المرفق في تقرير PDF (آخر فقرة مضافة)", expanded=True):
                st.image(last_diag_png, use_container_width=True)

    # ----------------------- تبويب 2: المستشار الذكي الهجين -----------------------
    with tab_ai:
        st.subheader("🏛️ بوابة الذكاء الاصطناعي الهجينة: المحادثة التفاعلية + مدقق المقاولين + التحقق الميداني")
        st.caption("مربوطة مباشرةً بمحرك V5 والمدونة العراقية (MBC 304) مع المحرك المحلي المدمج (بدون إنترنت) أو Google Gemini.")

        ai_c1, ai_c2 = st.columns([1.2, 1.0])
        with ai_c1:
            selected_ai_provider = st.selectbox(
                "1️⃣ اختر محرك الذكاء الاصطناعي الاستشاري:",
                options=[
                    "المحرك الاستشاري المحلي المدمج (Offline — يعمل بدون إنترنت 100%)",
                    "Google Gemini (gemini-2.5-flash — مجاني مع إنترنت + مفتاح AI Studio)",
                ],
                index=0,
            )
        with ai_c2:
            ai_api_key = ""
            if "بدون إنترنت" not in selected_ai_provider:
                ai_api_key = st.text_input("أدخل مفتاح Gemini API (يبدأ بـ AIza...):", type="password", placeholder="AIzaSy...")
            else:
                st.info("🟢 الوضع المحلي نشط: المحادثة التفاعلية والتدقيق يعملان بدون إنترنت.")

        ai_interaction_mode = st.radio(
            "2️⃣ اختر طريقة التفاعل:",
            options=[
                "💬 المحادثة الهندسية التفاعلية (يحاورك خطوة بخطوة)",
                "⚖️ التدقيق السريع (مقارنة عرض المقاول + الكود + التحقق الميداني)",
            ],
            horizontal=True,
        )

        code_warnings = [m for lvl, m in audit_notes if lvl in ("err", "warn")]
        live_ctx = {
            "item_name": sp["name_ar"],
            "spec_summary_ar": spec_summary_ar,
            "selected_gov": selected_gov,
            "selected_month": selected_month,
            "selected_year": selected_year,
            "scen_lbl": scen_lbl,
            "scen_sfx": scen_sfx,
            "dim_display_str": dim_display_str,
            "final_qty": vol_m3,
            "direct_unit": direct_unit,
            "direct_no_sup": exact_res["direct_no_sup"],
            "profit_pct": profit_pct,
            "sup_load_pct": sup_load_pct,
            "unit_price_final": unit_price_final,
            "total_part_price": total_part_price,
            "ai_model_name": ai_model_name,
            "ai_unit_pred": ai_unit_pred,
            "contractor_price": 0.0,
            "ovh_pct": 0.0,
            "tpl_name": "",
            "m_low": 0.0,
            "m_hi": 0.0,
            "code_warnings": code_warnings,
            "code_specs": code_specs,
            "p_cement_res": p_cement_res,
            "p_sand": p_sand,
            "p_gravel": p_gravel,
            "p_wood": p_wood,
            "p_rebar": p_rebar,
            "w_skilled": w_skilled,
            "w_semi": w_semi,
            "w_unskilled": w_unskilled,
            "w_engineer": w_engineer,
            "w_admin": w_admin,
            "w_guard": w_guard,
        }

        if "المحادثة الهندسية التفاعلية" in ai_interaction_mode:
            ct1, ct2 = st.columns([3, 1])
            with ct1:
                st.markdown("### 💬 حوار مباشر مع المستشار الهندسي الذكي")
                st.caption("مثال: `8 أعمدة 0.40 في 0.80 ارتفاع 3.2 بغداد C25` أو `12 صب نظافة 1.7 في 1.7 سمك 0.15 البصرة 1:3:6`")
            with ct2:
                if st.button("🗑️ محادثة جديدة", key="reset_ai_chat"):
                    st.session_state["ai_chat_history"] = [
                        {
                            "role": "assistant",
                            "content": "أهلاً بك من جديد! تم بدء محادثة جديدة. كلي: **يا فقرة** (صب نظافة أو أعمدة) وبأي **محافظة**؟",
                        }
                    ]
                    st.session_state["chat_wizard_state"] = {"gov": None, "item_code": None, "dims": None, "qty_override": None}
                    st.rerun()

            qb1, qb2, qb3 = st.columns(3)
            quick_prompt = None
            if qb1.button("🧱 احسبلي صب نظافة كمثال", key="qp_bl"):
                quick_prompt = "12 صب نظافة 1.7 في 1.7 سمك 0.15 البصرة 1:3:6"
            if qb2.button("💰 شنو أسعار النشرة في محافظتي؟", key="qp_pr"):
                quick_prompt = f"شنو أسعار المواد وأجور العمال في محافظة {selected_gov} حالياً؟"
            if qb3.button("📐 افحص الفقرة الحالية بالكود", key="qp_cd"):
                quick_prompt = f"افحصلي فقرة {sp['name_ar']} الحالية بالكود الإنشائي"

            for msg in st.session_state["ai_chat_history"]:
                with st.chat_message(msg["role"], avatar="👷" if msg["role"] == "user" else "🏛️"):
                    st.markdown(msg["content"])

            typed_msg = st.chat_input("اكتب رسالتك أو الأبعاد للمستشار الذكي هنا...")
            incoming_msg = quick_prompt if quick_prompt else typed_msg

            if incoming_msg:
                st.session_state["ai_chat_history"].append({"role": "user", "content": incoming_msg})
                with st.chat_message("user", avatar="👷"):
                    st.markdown(incoming_msg)

                with st.chat_message("assistant", avatar="🏛️"):
                    with st.spinner("المستشار الهندسي يكتب الرد..."):
                        reply, used_eng = run_interactive_chat_turn(
                            gen, selected_ai_provider, ai_api_key, incoming_msg,
                            st.session_state["ai_chat_history"], live_ctx, gov_df, fc_row,
                        )
                    st.markdown(reply)
                    st.caption(f"⚙️ {used_eng}")

                st.session_state["ai_chat_history"].append({"role": "assistant", "content": reply})
                if quick_prompt:
                    st.rerun()

        else:
            st.markdown("### ⚖️ حاسبة تحليل عرض المقاول ونسبة الربح الضمنية (سوق العراق)")
            tpl_name = st.selectbox("قالب مقارنة السوق الإرشادي (غير ملزم قانونياً):", list(gen.MARKET_MARKUP_TEMPLATES.keys()))
            m_low, m_hi, def_ovh = gen.MARKET_MARKUP_TEMPLATES[tpl_name]

            qc1, qc2, qc3 = st.columns([1.15, 0.95, 1.5])
            contractor_quote = float(qc1.number_input(
                "عرض سعر المقاول (د.ع/م³):", min_value=0.0,
                value=float(round(direct_unit * (1.0 + (m_low + m_hi) / 200.0), -3)),
                step=5000.0,
                key=f"c_quote_{ic}_{is_rm}_{int(include_rebar)}_{selected_gov}_{sup_load_pct}",
            ))
            ovh_pct = float(qc2.number_input("استقطاعات/إدارية/كفالات (%):", min_value=0.0, max_value=30.0, value=float(def_ovh), step=1.0))
            user_ai_question = qc3.text_input(
                "سؤال إضافي للمستشار (اختياري):",
                value="حلل سعر المقاول وقارنه مع الدليل القياسي العراقي والكود الإنشائي وقدّم حجة تفاوضية.",
            )

            if contractor_quote > 0:
                q_res = analyze_contractor_quote(contractor_quote, direct_unit, ovh_pct)
                diff_vs_std = contractor_quote - unit_price_final
                diff_vs_std_pct = (diff_vs_std / max(1.0, unit_price_final)) * 100.0
                total_overcharge = diff_vs_std * vol_m3

                c1m, c2m, c3m, c4m = st.columns(4)
                c1m.metric("عرض المقاول (د.ع/م³)", f"{contractor_quote:,.0f} د.ع")
                c2m.metric("السعر القياسي العادل", f"{unit_price_final:,.0f} د.ع", f"مباشر: {direct_unit:,.0f}")
                c3m.metric("هامش المقاول الإجمالي", f"{q_res['implied_markup_pct']:+.1f}%", f"صافي بعد خصم {ovh_pct:.0f}%: {q_res['implied_net_pct']:+.1f}%")
                c4m.metric("الأثر الكلي على الكمية", f"{total_overcharge:+,.0f} د.ع", f"{diff_vs_std_pct:+.1f}% عن القياسي")

                if diff_vs_std_pct > 15:
                    st.error(f"🚨 السعر مبالغ فيه (+{diff_vs_std_pct:.1f}% فوق القياسي) | النطاق الإرشادي للقالب: {m_low:.0f}%–{m_hi:.0f}%")
                elif diff_vs_std_pct > 5:
                    st.warning(f"⚠️ السعر مرتفع نسبياً (+{diff_vs_std_pct:.1f}% فوق القياسي) | النطاق الإرشادي للقالب: {m_low:.0f}%–{m_hi:.0f}%")
                elif diff_vs_std_pct >= -10:
                    st.success(f"✅ السعر عادل ومطابق للدليل القياسي ({diff_vs_std_pct:+.1f}%) | النطاق الإرشادي للقالب: {m_low:.0f}%–{m_hi:.0f}%")
                else:
                    st.info(f"🟡 السعر أقل من الكلفة القياسية ({diff_vs_std_pct:.1f}%) — يرجى تدقيق جودة المواد ونسبة السمنت والتسليح")

            with st.expander("📐 بطاقة التدقيق بالمدونة العراقية للخرسانة المسلحة (MBC 304)", expanded=True):
                spec_df = pd.DataFrame({
                    "المعيار الهندسي": list(code_specs.keys()),
                    "القيمة / المتطلب": list(code_specs.values()),
                })
                st.dataframe(spec_df, use_container_width=True, hide_index=True)

            if st.button("🧠 تشغيل التحليل الهندسي والتفاوضي بالذكاء الاصطناعي"):
                live_ctx.update({
                    "contractor_price": contractor_quote,
                    "ovh_pct": ovh_pct,
                    "tpl_name": tpl_name,
                    "m_low": m_low,
                    "m_hi": m_hi,
                })
                with st.spinner("جاري إجراء التدقيق الهندسي والمالي..."):
                    ai_reply, active_eng = run_hybrid_ai_consultant(selected_ai_provider, ai_api_key, user_ai_question, live_ctx)
                st.caption(f"✅ المحرك المُستخدم: **{active_eng}**")
                st.markdown(ai_reply)

            with st.expander("🧾 التحقق الميداني مقابل عروض أسعار السوق الحقيقية (MAE / MAPE / Bias)", expanded=False):
                st.caption("أدخل 5–15 عرض سعر حقيقي (بغداد أو البصرة) لاستخراج مقاييس الخطأ الميداني لفصل النتائج والمناقشة.")
                up_csv = st.file_uploader("رفع ملف CSV (اختياري)", type=["csv"], key="field_csv_up")
                if up_csv is not None:
                    st.session_state["field_val_df"] = pd.read_csv(up_csv)
                edited_val = st.data_editor(st.session_state["field_val_df"], num_rows="dynamic", use_container_width=True, key="field_editor")
                st.session_state["field_val_df"] = edited_val
                v_stats = compute_field_validation_metrics(edited_val)
                if v_stats["count"] == 0:
                    st.info("أدخل قيمة واحدة على الأقل في عمود `Market_Quote_IQD` لحساب الخطأ الميداني.")
                else:
                    vv1, vv2, vv3, vv4 = st.columns(4)
                    vv1.metric("عدد العينات", v_stats["count"])
                    vv2.metric("MAE الميداني", f"{v_stats['mae']:,.0f} د.ع/م³")
                    vv3.metric("MAPE الميداني", f"{v_stats['mape']:.2f}%")
                    vv4.metric("الانحياز (Bias)", f"{v_stats['bias_pct']:+.2f}%")
                    st.dataframe(v_stats["table"], use_container_width=True, hide_index=True)

    # ----------------------- تبويب 3: أجور 18 محافظة -----------------------
    with tab2:
        st.subheader("👷 جدول أجور العاملين والكادر الهندسي (15 محافظة رسمية ت1 2026 + 3 إقليم كردستان تقديرية)")
        wages_display = gov_df.copy()
        wages_display.insert(0, "ت", range(1, len(wages_display) + 1))
        wages_display = wages_display.rename(columns={
            "Governorate": "المحافظة",
            "Region": "المنطقة",
            "Transport_Factor": "معامل النقل",
            "Skilled": "العامل الماهر (د.ع/يوم)",
            "Semi_Skilled": "نصف الماهر (د.ع/يوم)",
            "Unskilled": "غير الماهر (د.ع/يوم)",
            "Engineer": "المهندس (د.ع/يوم)",
            "Admin": "الإداري (د.ع/يوم)",
            "Guard": "الحارس (د.ع/يوم)",
            "Data_Source": "مصدر البيانات",
        })
        st.dataframe(wages_display, use_container_width=True, hide_index=True)

    # ----------------------- تبويب 4: التنبؤ (5 مواد + 3 سيناريوهات) وأداء AI -----------------------
    with tab3:
        st.subheader("📈 التنبؤ بأسعار المواد الخمسة الأساسية (Scaled Ridge: 2026–2030)")
        oct_df = fc_df[fc_df["Month"] == 10].copy()
        cols_keep = ["Year"] + [f"{m}{scen_sfx}" for m in CORE_MATERIALS_MAP.keys() if f"{m}{scen_sfx}" in oct_df.columns]
        annual_summary = oct_df[cols_keep].copy()
        annual_summary.insert(0, "ت", range(1, len(annual_summary) + 1))
        ren_map = {"Year": f"السنة ({scen_lbl})"}
        for m, (ar_lbl, _) in CORE_MATERIALS_MAP.items():
            ren_map[f"{m}{scen_sfx}"] = ar_lbl
        st.dataframe(annual_summary.rename(columns=ren_map), use_container_width=True, hide_index=True)

        mat_pick = st.selectbox(
            "اختر المادة لعرض منحنى السيناريوهات الثلاثة (متفائل / أساسي / متشائم):",
            options=list(CORE_MATERIALS_MAP.keys()),
            format_func=lambda k: CORE_MATERIALS_MAP[k][0],
        )
        en_lbl = CORE_MATERIALS_MAP[mat_pick][1]

        fig_fc, ax_fc = plt.subplots(figsize=(10, 4.3), dpi=140)
        x_idx = np.arange(len(fc_df))
        y_opt = fc_df[f"{mat_pick}_Opt"].values / 1000.0
        y_base = fc_df[f"{mat_pick}_Base"].values / 1000.0
        y_pess = fc_df[f"{mat_pick}_Pess"].values / 1000.0

        ax_fc.fill_between(x_idx, y_opt, y_pess, color="#3B82F6", alpha=0.14, label="Uncertainty Band (Opt - Pess)")
        ax_fc.plot(x_idx, y_opt, "--", color="#10B981", linewidth=1.6, label="Optimistic (Opt)")
        ax_fc.plot(x_idx, y_base, "-", color="#1E3A8A", linewidth=2.4, label="Base Forecast")
        ax_fc.plot(x_idx, y_pess, "--", color="#DC2626", linewidth=1.6, label="Pessimistic (Pess)")
        ax_fc.axvline(9, color="#64748B", linestyle=":", linewidth=1.5, label="End of Official Oct 2026")

        tick_pos = [i for i, m in enumerate(fc_df["Month"]) if m == 1]
        tick_lbl = [str(y) for y in fc_df.loc[tick_pos, "Year"]]
        ax_fc.set_xticks(tick_pos)
        ax_fc.set_xticklabels(tick_lbl)
        ax_fc.set_title(f"{en_lbl} — Monthly Scenarios (2026 - 2030)", fontweight="bold")
        ax_fc.set_xlabel("Year")
        ax_fc.set_ylabel("Price (Thousand IQD)")
        ax_fc.grid(True, linestyle="--", alpha=0.45)
        ax_fc.legend()
        plt.tight_layout()
        st.pyplot(fig_fc)
        plt.close(fig_fc)

        if not bt_df.empty:
            st.markdown("#### 🧪 الاختبار الرجعي لمحرك التنبؤ (التدريب ك1–آب 2026 ← الاختبار أيلول–ت1 2026)")
            st.dataframe(bt_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 🤖 مقارنة أداء نماذج الذكاء الاصطناعي البديلة (Hold-out 20% + 5-Fold CV + اختبار تضخم 2035)")
        if bundle.get("note_ar"):
            st.info(bundle["note_ar"])
        rows_m = []
        for k_ic in (1, 2):
            for mdl_name, stats in bundle["metrics"][k_ic]["all"].items():
                rows_m.append({
                    "الفقرة": gen.ITEM_SPECS[k_ic]["name_ar"],
                    "النموذج": mdl_name,
                    "مختار؟": "✅" if mdl_name == bundle["model_names"][k_ic] else "",
                    "R² (%)": round(stats["r2"], 4),
                    "MAE (د.ع/م³)": round(stats["mae"], 2),
                    "RMSE (د.ع/م³)": round(stats["rmse"], 2),
                    "MAPE (%)": round(stats["mape"], 4),
                    "CV5 R² (%)": f"{stats['cv_r2_mean']:.3f} ± {stats['cv_r2_std']:.3f}",
                    "CV5 MAE": f"{stats['cv_mae_mean']:,.1f} ± {stats['cv_mae_std']:,.1f}",
                    "خطأ تضخم 2035 (%)": round(stats["stress_err_pct"], 2),
                })
        st.dataframe(pd.DataFrame(rows_m), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
