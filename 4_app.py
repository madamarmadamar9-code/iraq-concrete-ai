# -*- coding: utf-8 -*-
"""
4_app.py — النسخة V5 (v5_grad_project_exact)
المقدّر الهندسي الذكي — العراق (مشروع التخرج: صب النظافة 1-1 + الأعمدة المسلحة)

المزايا الرئيسية الموثّقة في V5:
  1) فصل إنتاجية الصب الموقعي عن الخرسانة الجاهزة + حصر كلفة الخباطة بأيام الصب فقط.
  2) خيارات الخلطة الاسمية مقابل الحجم الجاف الحقيقي (1.54) + معاملات منشأ مطابقة لنشرة تشرين الأول 2026.
  3) القيمة الافتراضية للأعمدة (12Φ20 + Φ10@15، ρ=1.18%) مع تدقيق تباعد الأتاري والمسافة الصافية (Cross-ties).
  4) تحكم كامل في توازي/تتابع الحدادة مع القالب + منزلق نسبة تحميل الإشراف (0%–100%).
  5) حاسبة تحليل عرض المقاول ونسبة الربح الضمنية (3 قوالب سوق عراقية إرشادية).
  6) تحليل الحساسية (Tornado Chart ±10%) + جدول التحقق الميداني (MAE / MAPE / Bias) لمقارنة السوق الحقيقي.
  7) تصدير Excel متعدد الأوراق + AutoCAD DXF R12 بأبعاد رقمية بالمتر + تقرير PDF متوافق مع fpdf و fpdf2.
  8) تجزئة SHA-256 مصحّحة لقفل التفعيل (مع SKIP_AUTH=1 افتراضياً للتجربة المحلية).
"""

import hashlib
import importlib.util
import io
import math
import os
import pickle
import re
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from fpdf import FPDF
    HAS_FPDF = True
except Exception:
    HAS_FPDF = False

BASE_DIR = Path(__file__).resolve().parent


def load_generator_module():
    for fname in ("1_generate_data.py", "1_generate_data_v5.py"):
        path = BASE_DIR / fname
        if path.exists():
            spec = importlib.util.spec_from_file_location("gen_mod_v5", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("لم يُعثر على ملف 1_generate_data.py أو 1_generate_data_v5.py.")


gen = load_generator_module()

# تجزئة SHA-256 الصحيحة للرمز الافتراضي المحلي "2026" (تم التحقق برمجياً)
DEFAULT_KEY_SHA256 = "158a323a7ba44870f23d96f1516dd70aa48e9a72db4ebb026b0a89e212a208ab"


# ==============================================================================
# 1. التحقق الأمني (مُعطّل محلياً عبر SKIP_AUTH=1)
# ==============================================================================
def verify_activation_key(key_in: str, expected_key: str = None) -> bool:
    exp_hash = (
        hashlib.sha256(expected_key.encode("utf-8")).hexdigest()
        if expected_key
        else DEFAULT_KEY_SHA256
    )
    return hashlib.sha256(key_in.encode("utf-8")).hexdigest() == exp_hash


def check_activation() -> bool:
    if os.environ.get("SKIP_AUTH", "1") == "1":
        return True
    if st.session_state.get("is_activated", False):
        return True

    expected_key = None
    try:
        expected_key = st.secrets.get("APP_ACTIVATION_KEY")
    except Exception:
        pass
    expected_key = expected_key or os.environ.get("APP_ACTIVATION_KEY")

    st.title("🔐 تفعيل النظام الهندسي (V5)")
    key_in = st.text_input(
        "أدخل مفتاح التفعيل (للتشغيل المحلي: اضبط SKIP_AUTH=1 أو APP_ACTIVATION_KEY في st.secrets):",
        type="password",
    )
    if st.button("دخول"):
        if verify_activation_key(key_in, expected_key):
            st.session_state["is_activated"] = True
            st.rerun()
        else:
            st.error("مفتاح التفعيل غير صحيح.")
    return False


# ==============================================================================
# 2. تحميل البيانات والنماذج (مع التحقق الصارم من رقم الإصدار)
# ==============================================================================
@st.cache_resource
def load_assets():
    gov_path = BASE_DIR / "iraq_governorates_factors.csv"
    fc_path = BASE_DIR / "iraq_forecast_2026_2030.csv"
    bt_path = BASE_DIR / "forecast_backtest_metrics.csv"
    mdl_path = BASE_DIR / "concrete_ai_model.pkl"

    for p, cmd in [
        (gov_path, "1_generate_data.py"),
        (mdl_path, "2_train_ai.py"),
        (fc_path, "3_forecast_engine.py"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"الملف {p.name} غير موجود — شغّل {cmd} أولاً.")

    gov_df = pd.read_csv(gov_path)
    fc_df = pd.read_csv(fc_path)
    bt_df = pd.read_csv(bt_path) if bt_path.exists() else pd.DataFrame()
    with open(mdl_path, "rb") as f:
        bundle = pickle.load(f)

    if bundle.get("version") != gen.MODEL_VERSION:
        raise ValueError(
            f"إصدار النموذج غير متطابق ({bundle.get('version')} != {gen.MODEL_VERSION}). أعد تشغيل 2_train_ai.py."
        )
    return gov_df, fc_df, bt_df, bundle


# ==============================================================================
# 3. الدوال الهندسية والتحليلية (قابلة للاختبار بمعزل عن Streamlit)
# ==============================================================================
def calc_column_bbs(col_w_m, col_d_m, col_h_m, count_n, n_long, d_main_mm, lap_factor, d_tie_mm, s_tie_cm, cov_cm):
    """تفريد حديد تسليح الأعمدة المستطيلة (BBS) — يشمل الأتاري المحيطية الخارجية."""
    cov_m = cov_cm / 100.0
    d_main_m = d_main_mm / 1000.0
    d_tie_m = d_tie_mm / 1000.0
    s_tie_m = max(0.05, s_tie_cm / 100.0)

    # الحديد الطولي
    lap_len_m = lap_factor * d_main_m
    main_cut_m = col_h_m + lap_len_m
    main_w_kg_m = (d_main_mm ** 2) / 162.0
    main_total_bars = int(count_n) * int(n_long)
    main_net_kg = main_total_bars * main_cut_m * main_w_kg_m

    # الأتاري الخارجية (بخطاف زلزالي قياسي 135°)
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
    """توزيع الأسياخ الطولية على الوجه الأطول للعمود وحساب أقصى مسافة صافية."""
    long_side_cm = max(b_cm, d_cm)
    short_side_cm = min(b_cm, d_cm)
    d_m_cm = d_main_mm / 10.0
    d_t_cm = d_tie_mm / 10.0

    # توزيع متماثل: 4 أركان + المتبقي على الوجهين الطويلين قدر الإمكان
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

    # قاعدة ACI 318 / MBC 304: القضبان الركنية مسنودة أصلاً بالأتاري الخارجية؛
    # التباعد الصافي يُفحص على الأوجه التي تحتوي قضباناً وسطية (3 قضبان فأكثر).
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


def audit_mbc304_blinding(t_cm: float, is_sulfate_res: bool = True) -> list:
    notes = []
    if t_cm < 10.0:
        notes.append(("err", f"سمك صب النظافة ({t_cm:.0f} سم) أقل من الحد العملي المعتاد (10 سم)."))
    elif t_cm <= 15.0:
        notes.append(("ok", f"سمك صب النظافة ({t_cm:.0f} سم) مطابق للنطاق المعتاد (10–15 سم)."))
    else:
        notes.append(("warn", f"سمك صب النظافة ({t_cm:.0f} سم) أكبر من المعتاد (10–15 سم) — تحقّق من الجدوى الاقتصادية."))
    if is_sulfate_res:
        notes.append(("ok", "التسعير يعتمد السمنت المقاوم للأملاح الملائم للأعمال التحتية والأسس."))
    return notes


def audit_mbc304_column(b_cm, d_cm, h_m, n_long, d_main_mm, d_tie_mm, s_tie_cm, cov_cm, include_rebar) -> list:
    notes = []
    b_min_cm = min(b_cm, d_cm)
    slenderness_approx = (h_m * 100.0) / b_min_cm
    if slenderness_approx <= 12.0:
        notes.append(("ok", f"تدقيق أولي مبسط للنحافة: H/b_min = {slenderness_approx:.1f} ≤ 12 (عمود قصير مبدئياً؛ التحقيق التفصيلي يتطلب k·lu/r والعزوم)."))
    else:
        notes.append(("warn", f"تدقيق أولي مبسط للنحافة: H/b_min = {slenderness_approx:.1f} > 12 (عمود نحيف محتمَل — يلزم تدقيق الانبعاج وفق MBC 304 / ACI 318)."))

    if include_rebar:
        if n_long < 4:
            notes.append(("err", "الحد الأدنى لعدد القضبان الطولية في العمود المستطيل هو 4 قضبان."))

        area_col_mm2 = (b_cm * 10.0) * (d_cm * 10.0)
        area_steel_mm2 = n_long * math.pi * ((d_main_mm / 2.0) ** 2)
        rho = (area_steel_mm2 / area_col_mm2) * 100.0
        if rho < 1.0:
            notes.append(("err", f"نسبة التسليح الطولي ρ = {rho:.2f}% أقل من الحد الأدنى للكود (1.0%)."))
        elif rho <= 4.0:
            notes.append(("ok", f"نسبة التسليح الطولي ρ = {rho:.2f}% مثالية (ضمن 1.0% – 4.0%)."))
        elif rho <= 8.0:
            notes.append(("warn", f"نسبة التسليح الطولي ρ = {rho:.2f}% مرتفعة (أعلى من 4.0% — تحقّق من تكدس الحديد عند التراكب)."))
        else:
            notes.append(("err", f"نسبة التسليح الطولي ρ = {rho:.2f}% تتجاوز الحد الأقصى المطلق للكود (8.0%)."))

        s_max_cm = min(16.0 * (d_main_mm / 10.0), 48.0 * (d_tie_mm / 10.0), b_min_cm)
        if s_tie_cm <= s_max_cm:
            notes.append(("ok", f"تباعد الأتاري ({s_tie_cm:.0f} سم) ≤ المسموح ({s_max_cm:.1f} سم = min(16db, 48dt, b_min))."))
        else:
            notes.append(("err", f"تباعد الأتاري ({s_tie_cm:.0f} سم) يتجاوز المسموح ({s_max_cm:.1f} سم = min(16db, 48dt, b_min))."))

        lay = compute_column_bar_layout(b_cm, d_cm, n_long, d_main_mm, d_tie_mm, cov_cm)
        if lay["max_clear_spacing_cm"] > 15.0:
            notes.append(("warn", f"المسافة الصافية بين الأسياخ الوسطية ≈ {lay['max_clear_spacing_cm']:.1f} سم (> 15.0 سم) — يلزم ربط كل سيخ وسطي بـ Cross-tie (غير مضافة تلقائياً في وزن BBS الخارجي)."))
        elif lay["needs_alt_crossties"]:
            notes.append(("ok", f"المسافة الصافية بين الأسياخ المتجاورة ≈ {lay['max_clear_spacing_cm']:.1f} سم (≤ 15.0 سم)؛ تنبيه تفصيلي: عند وجود ≥ 5 أسياخ بالوجه يُضاف ربط تبادلي (Cross-ties) لضمان إسناد كل سيخ ≤ 15 سم."))
        elif lay["max_clear_spacing_cm"] > 0.0:
            notes.append(("ok", f"المسافة الصافية بين الأسياخ الوسطية ≈ {lay['max_clear_spacing_cm']:.1f} سم (≤ 15.0 سم)."))
        else:
            notes.append(("ok", "توزيع 4 أسياخ ركنية مسنودة جميعها بزوايا الأتاري المحيطية."))

        if cov_cm >= 4.0:
            notes.append(("ok", f"الغطاء الخرساني ({cov_cm:.1f} سم) مطابق للحد الأدنى القياسي (4.0 سم)."))
        else:
            notes.append(("warn", f"الغطاء الخرساني ({cov_cm:.1f} سم) أقل من المعتاد للأعمدة (4.0 سم)."))
    return notes


def compute_sensitivity(item_code: int, base_feats: dict, profit_pct: float, delta_pct: float = 10.0) -> pd.DataFrame:
    """تحليل الحساسية (Tornado ±delta_pct%) لمعرفة أكثر مدخل تأثيرًا على سعر المتر المكعب."""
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
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=130)
    if df_sens.empty:
        ax.text(0.5, 0.5, "No active variable sensitivity", ha="center", va="center")
    else:
        # نعرض الأسماء الإنجليزية أو المختصرة الواضحة لتفادي تقطع الحروف العربية بدون reshaper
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
        ax.barh(y, df_sens["منخفض (-10%)"], color="#2563eb", label="-10% Input")
        ax.barh(y, df_sens["مرتفع (+10%)"], color="#dc2626", label="+10% Input")
        ax.axvline(0, color="#111827", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Impact on Final Unit Price (IQD / m3)", fontsize=9)
        ax.set_title("Sensitivity Analysis — Tornado Chart (±10%)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def analyze_contractor_quote(contractor_price: float, direct_cost: float, overhead_deductions_pct: float = 0.0) -> dict:
    """حساب نسبة الربح والتحميلات الضمنية من عرض سعر مقاول حقيقي."""
    if direct_cost <= 0:
        return {"implied_markup_pct": 0.0, "implied_profit_only_pct": 0.0, "diff_iqd": 0.0}
    diff_iqd = float(contractor_price) - float(direct_cost)
    implied_markup_pct = (diff_iqd / float(direct_cost)) * 100.0
    implied_net_pct = implied_markup_pct - float(overhead_deductions_pct)
    return {
        "diff_iqd": diff_iqd,
        "implied_markup_pct": implied_markup_pct,
        "implied_net_pct": implied_net_pct,
    }


def compute_field_validation_metrics(df_val: pd.DataFrame) -> dict:
    """يحسب MAE, MAPE, Bias لعروض أسعار السوق الحقيقية مقابل تقدير البرنامج."""
    valid = df_val.dropna(subset=["Market_Quote_IQD", "System_Price_IQD"]).copy()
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


def render_engineering_diagram(item_code: int, params: dict) -> bytes:
    """توليد مخطط هندسي واضح مرة واحدة فقط للمعاينة والـ PDF."""
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=140)
    if item_code == 1:
        L, W, T = params["len_m"], params["wid_m"], params["h_m"] * 100.0
        rect = patches.Rectangle((0, 0), L, W, linewidth=2, edgecolor="#1e3a8a", facecolor="#dbeafe", hatch="..")
        ax.add_patch(rect)
        ax.set_xlim(-0.35 * L, 1.35 * L)
        ax.set_ylim(-0.35 * W, 1.35 * W)
        ax.text(L / 2, -0.14 * W, f"L = {L:.2f} m", ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(-0.14 * L, W / 2, f"W = {W:.2f} m", ha="right", va="center", rotation=90, fontsize=10, fontweight="bold")
        ax.text(
            L / 2, W / 2,
            f"Blinding Concrete\nT = {T:.0f} cm\nQty: {params['count_n']} pcs",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#1e3a8a",
        )
        ax.set_title("Blinding Concrete Plan View (Scale: Meters)", fontsize=11, fontweight="bold")
    else:
        b, d = params["len_m"], params["wid_m"]
        cov = params.get("cov_cm", 4.0) / 100.0
        rect = patches.Rectangle((0, 0), b, d, linewidth=2, edgecolor="#111827", facecolor="#e5e7eb")
        ax.add_patch(rect)
        if params.get("include_rebar", False):
            tie = patches.Rectangle(
                (cov, cov), max(0.04, b - 2 * cov), max(0.04, d - 2 * cov),
                linewidth=2, edgecolor="#b91c1c", facecolor="none",
            )
            ax.add_patch(tie)
            n_long = int(params.get("n_long", 4))
            r_bar = max(0.009, (params.get("d_main_mm", 20) / 1000.0) * 0.65)
            # توزيع متوازن على الوجه الطويل (العمودي إن d>=b، أو الأفقي إن b>d)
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
                ax.add_patch(patches.Circle((px, py), r_bar, color="#dc2626", zorder=5))
        mx = max(b, d)
        ax.set_xlim(-0.30 * mx, b + 0.30 * mx)
        ax.set_ylim(-0.30 * mx, d + 0.30 * mx)
        ax.text(b / 2, -0.10 * mx, f"b = {b*100:.0f} cm", ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(-0.10 * mx, d / 2, f"d = {d*100:.0f} cm", ha="right", va="center", rotation=90, fontsize=10, fontweight="bold")
        ax.set_title(f"RC Column Section ({params['count_n']}x, H={params['h_m']:.2f}m)", fontsize=11, fontweight="bold")

    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle="--", alpha=0.35)
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def generate_autocad_dxf(boq_list: list) -> bytes:
    """تصدير AutoCAD R12 DXF بأبعاد رقمية حقيقية بالمتر (بدون regex)."""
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
    for idx, item in enumerate(boq_list, start=1):
        L = float(item["len_m"])
        W = float(item["wid_m"])
        cnt = int(item["count_n"])
        draw_cnt = min(cnt, 20)
        gap = max(L, W, 0.5) * 1.6
        txt_h = max(0.08, min(0.30, max(L, W) * 0.14))
        lbl = f"{idx}. {item['item_name_en']} ({cnt}x: {L:.2f}m x {W:.2f}m x H={item['h_m']:.2f}m)"
        lines += ["0", "TEXT", "8", "TEXT", "10", "0.0", "20", f"{y_offset + W + txt_h * 1.4:.3f}", "30", "0.0", "40", f"{txt_h:.3f}", "1", lbl]

        for j in range(draw_cnt):
            x0, y0 = j * gap, y_offset
            x1, y1 = x0 + L, y0 + W
            for xa, ya, xb, yb in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
                lines += [
                    "0", "LINE", "8", "CONCRETE",
                    "10", f"{xa:.4f}", "20", f"{ya:.4f}", "30", "0.0",
                    "11", f"{xb:.4f}", "21", f"{yb:.4f}", "31", "0.0",
                ]
            lines += ["0", "TEXT", "8", "TEXT", "10", f"{x0:.3f}", "20", f"{y0 - txt_h * 1.2:.3f}", "30", "0.0", "40", f"{txt_h*0.75:.3f}", "1", f"#{j+1}"]
        y_offset -= max(W, 1.0) + txt_h * 8.0 + 1.5

    lines += ["0", "ENDSEC", "0", "EOF"]
    return ("\n".join(lines) + "\n").encode("ascii", "replace")


def clean_latin(text: str) -> str:
    return "".join(ch if ord(ch) < 256 else " " for ch in str(text)).strip()


def generate_pdf_report(company_en: str, year_m: str, boq_list: list, diagram_png: bytes = None) -> bytes:
    """متوافق مع كل من fpdf 1.7.2 و fpdf2."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, clean_latin(company_en or "Iraq Smart Engineering Estimator V5"), ln=True, align="C")
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 7, clean_latin(f"BOQ Summary (V5 Exact) | Date: {year_m} | IQD (Full Arabic details in Excel)"), ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "B", 8.5)
    col_w = [10, 72, 14, 20, 35, 39]
    headers = ["#", "Item Description", "Unit", "Qty (m3)", "Unit Rate (IQD)", "Total (IQD)"]
    for w, h in zip(col_w, headers):
        pdf.cell(w, 8, h, border=1, align="C")
    pdf.ln()

    pdf.set_font("Arial", "", 8.5)
    grand = 0.0
    for i, it in enumerate(boq_list, 1):
        grand += float(it["total_exact"])
        row = [
            str(i), clean_latin(it["item_name_en"])[:38], "m3",
            f"{it['qty']:.3f}", f"{it['unit_price_exact']:,.0f}", f"{it['total_exact']:,.0f}",
        ]
        for w, v in zip(col_w, row):
            pdf.cell(w, 7, v, border=1, align="C")
        pdf.ln()

    pdf.set_font("Arial", "B", 10)
    pdf.cell(sum(col_w[:5]), 8, "Grand Total (IQD)", border=1, align="R")
    pdf.cell(col_w[5], 8, f"{grand:,.0f}", border=1, align="C")
    pdf.ln(8)

    if diagram_png:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tf.write(diagram_png)
                tmp_path = tf.name
            pdf.image(tmp_path, x=30, w=148)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    raw_out = pdf.output(dest="S")
    if isinstance(raw_out, str):
        return raw_out.encode("latin-1", "replace")
    return bytes(raw_out)


def build_excel_bytes(boq_df: pd.DataFrame, sens_df: pd.DataFrame, bt_df: pd.DataFrame, fc_df: pd.DataFrame, bbs_all_df: pd.DataFrame = None) -> bytes:
    """بناء مصنف Excel منسق بألوان هادئة واحترافية (openpyxl)."""
    from openpyxl.styles import Alignment, Font, PatternFill
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        boq_df.to_excel(writer, index=False, sheet_name="BOQ_Arabic")
        if bbs_all_df is not None and not bbs_all_df.empty:
            bbs_all_df.to_excel(writer, index=False, sheet_name="BBS_Details")
        if sens_df is not None and not sens_df.empty:
            sens_df.to_excel(writer, index=False, sheet_name="Sensitivity_Analysis")
        if bt_df is not None and not bt_df.empty:
            bt_df.to_excel(writer, index=False, sheet_name="Forecast_Backtest")
        fc_df.to_excel(writer, index=False, sheet_name="Prices_2026_2030")

        hdr_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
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
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(12, max_len + 4), 42)
    return buf.getvalue()


def parse_quick_offline_query(text: str, gov_list: list) -> dict:
    """محلل محلي لا يخلط نسب الخلط (1:3:6) أو الرتب (C25) أو رموز التسليح (12Φ20) مع الأبعاد."""
    cleaned = re.sub(r"\b\d+\s*:\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\b", " ", text)
    cleaned = re.sub(r"\b[Cc]\s*\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"\b\d+\s*[Φφ#]\s*\d+\b", " ", cleaned)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cleaned)]

    found_gov = next((g for g in gov_list if g in text), None)
    if any(k in text for k in ["نظاف", "تعمي", "blinding"]):
        ic = 1
    elif any(k in text for k in ["عمود", "اعمد", "أعمد", "column"]):
        ic = 2
    else:
        ic = None
    return {"item_code": ic, "gov": found_gov, "nums": nums}


# ==============================================================================
# 4. واجهة Streamlit
# ==============================================================================
def main():
    st.set_page_config(
        page_title="المقدّر الهندسي الذكي V5 — العراق",
        page_icon="🏗️",
        layout="wide",
    )
    st.markdown("""
    <style>
        .main, .stApp { direction: rtl; text-align: right; }
        section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
        div[data-testid="stMetric"] {
            background: #f8fafc; border: 1px solid #e2e8f0;
            border-radius: 10px; padding: 10px 14px; text-align: right;
        }
        .ok-box { background:#ecfdf5; border-right:4px solid #10b981; padding:10px 14px; border-radius:6px; margin:6px 0; }
        .warn-box { background:#fffbeb; border-right:4px solid #f59e0b; padding:10px 14px; border-radius:6px; margin:6px 0; }
        .err-box { background:#fef2f2; border-right:4px solid #ef4444; padding:10px 14px; border-radius:6px; margin:6px 0; }
    </style>
    """, unsafe_allow_html=True)

    if not check_activation():
        return

    try:
        gov_df, fc_df, bt_df, bundle = load_assets()
    except Exception as e:
        st.error(f"❌ خطأ في تحميل ملفات النظام: {e}")
        return

    if "boq_list" not in st.session_state:
        st.session_state["boq_list"] = []
    if "field_val_df" not in st.session_state:
        st.session_state["field_val_df"] = pd.DataFrame([
            {"Project_Ref": "مثال (بدّله بعرض حقيقي)", "Governorate": "البصرة", "Item": "صب النظافة", "System_Price_IQD": 168069.0, "Market_Quote_IQD": np.nan, "Notes": "أدخل عرض المقاول الفعلي هنا"},
            {"Project_Ref": "مثال (بدّله بعرض حقيقي)", "Governorate": "بغداد", "Item": "الأعمدة المسلحة", "System_Price_IQD": 628627.0, "Market_Quote_IQD": np.nan, "Notes": "أدخل عرض المقاول الفعلي هنا"},
        ])

    st.title("🏗️ المقدّر الهندسي الذكي — العراق (الإصدار V5 لمشروع التخرج)")
    st.caption("صب النظافة تحت الأسس (1-1) + الأعمدة الخرسانية المسلحة | مطابق لنشرات وزارة التخطيط (ك1–ت1 2026) وتدقيق MBC 304")

    # ---------------- الشريط الجانبي ----------------
    with st.sidebar:
        st.header("⚙️ الإعدادات العامة والسوقية")
        company_en = st.text_input("اسم الشركة / الفريق (PDF)", value="Iraq Smart Estimator V5 - Grad Project")
        gov_names = gov_df["Governorate"].tolist()
        sel_gov = st.selectbox("المحافظة", gov_names, index=gov_names.index("بغداد"))
        gov_row = gov_df[gov_df["Governorate"] == sel_gov].iloc[0]
        tf_val = float(gov_row["Transport_Factor"])
        if "تقديري" in str(gov_row["Data_Source"]):
            st.warning(f"⚠️ بيانات {sel_gov}: {gov_row['Data_Source']}")
        else:
            st.info(f"✅ بيانات {sel_gov}: {gov_row['Data_Source']}")

        cy, cm, cs = st.columns([1, 1, 1.3])
        sel_year = cy.selectbox("السنة", [2026, 2027, 2028, 2029, 2030], index=0)
        sel_month = cm.selectbox("الشهر", list(range(1, 13)), index=9)
        scen_lbl = cs.selectbox("السيناريو", ["أساسي (Base)", "متفائل (Opt)", "متشائم (Pess)"], index=0)
        scen_sfx = "_Base" if "أساسي" in scen_lbl else ("_Opt" if "متفائل" in scen_lbl else "_Pess")

        fc_row = fc_df[(fc_df["Year"] == sel_year) & (fc_df["Month"] == sel_month)].iloc[0]
        st.caption(f"مصدر أسعار {sel_year}/{sel_month:02d}: **{fc_row['Data_Status']}**")

        st.subheader("منشأ المواد (مطابق لنشرة ت1 2026)")
        cem_org = st.selectbox("السمنت المقاوم", list(gen.ORIGIN_MULTIPLIERS["Cement_Res"].keys()))
        m_cem = st.slider("ضبط دقيق لمعامل السمنت", 1.00, 1.25, float(gen.ORIGIN_MULTIPLIERS["Cement_Res"][cem_org]), 0.005)
        reb_org = st.selectbox("حديد التسليح", list(gen.ORIGIN_MULTIPLIERS["Rebar"].keys()))
        m_reb = st.slider("ضبط دقيق لمعامل الحديد", 1.00, 1.15, float(gen.ORIGIN_MULTIPLIERS["Rebar"][reb_org]), 0.005)
        wood_org = st.selectbox("خشب القالب", list(gen.ORIGIN_MULTIPLIERS["Wood"].keys()))
        m_wood = st.slider("ضبط دقيق لمعامل الخشب", 1.00, 1.20, float(gen.ORIGIN_MULTIPLIERS["Wood"][wood_org]), 0.005)
        sand_type = st.selectbox("نوع الرمل", list(gen.AGG_ALTERNATIVES["Sand"].keys()))
        gravel_type = st.selectbox("نوع الحصى", list(gen.AGG_ALTERNATIVES["Gravel"].keys()))

        base_cem = float(fc_row[f"Cement_Res_Ton{scen_sfx}"]) * tf_val * m_cem
        base_sand = float(fc_row[f"Sand_m3{scen_sfx}"]) * tf_val * float(gen.AGG_ALTERNATIVES["Sand"][sand_type])
        base_gravel = float(fc_row[f"Gravel_m3{scen_sfx}"]) * tf_val * float(gen.AGG_ALTERNATIVES["Gravel"][gravel_type])
        base_wood = float(fc_row[f"Wood_m3{scen_sfx}"]) * tf_val * m_wood
        base_rebar = float(fc_row[f"Rebar_Ton{scen_sfx}"]) * tf_val * m_reb

        with st.expander("تعديل الأسعار يدوياً (د.ع)"):
            p_cem = st.number_input("السمنت المقاوم (طن)", value=float(round(base_cem, -2)), step=1000.0)
            p_sand = st.number_input("الرمل (م³)", value=float(round(base_sand, -2)), step=500.0)
            p_gravel = st.number_input("الحصى (م³)", value=float(round(base_gravel, -2)), step=500.0)
            p_wood = st.number_input("الخشب (م³)", value=float(round(base_wood, -2)), step=5000.0)
            p_rebar = st.number_input("حديد التسليح (طن)", value=float(round(base_rebar, -2)), step=5000.0)

        st.subheader("الأجور، الفرق، ونسبة تحميل الإشراف")
        w_sk = st.number_input("العامل الماهر (د.ع/يوم)", value=float(gov_row["Skilled"]), step=5000.0)
        w_se = st.number_input("نصف الماهر (د.ع/يوم)", value=float(gov_row["Semi_Skilled"]), step=5000.0)
        w_un = st.number_input("غير الماهر (د.ع/يوم)", value=float(gov_row["Unskilled"]), step=5000.0)
        w_eng = st.number_input("المهندس المقيم (د.ع/يوم)", value=float(gov_row["Engineer"]), step=5000.0)
        w_adm = st.number_input("الإداري (د.ع/يوم)", value=float(gov_row["Admin"]), step=5000.0)
        w_grd = st.number_input("الحارس (د.ع/يوم)", value=float(gov_row["Guard"]), step=5000.0)
        guard_cnt = st.number_input("عدد الحراس", min_value=0, max_value=10, value=1)
        num_crews = st.number_input("عدد فرق العمل المتوازية", min_value=1, max_value=10, value=1)
        sup_load_pct = st.slider("نسبة تحميل الإشراف على الفقرة (%)", 0, 100, 100, 5,
                                 help="100% = إشراف مخصص للفقرة بالكامل | 0% = مقارنة بسعر المقاول بدون إشراف")
        custom_sup_days = st.number_input("تخصيص أيام الإشراف الكلية للفقرة (0 = تلقائي)", min_value=0.0, value=0.0, step=0.5)
        profit_pct = st.slider("نسبة الربح والمصاريف الإدارية (%)", 0, 40, 15)

    # ---------------- التبويبات ----------------
    tab_calc, tab_boq, tab_sens, tab_field, tab_chat, tab_ai = st.tabs([
        "📐 التسعير والتدقيق",
        "📋 جدول الكميات والتصدير",
        "📊 تحليل الحساسية",
        "🧾 التحقق الميداني",
        "💬 تقدير سريع محلي",
        "🤖 أداء النماذج والتنبؤ",
    ])

    # ===== تبويب 1: التسعير التفصيلي =====
    with tab_calc:
        ic = st.radio(
            "اختر الفقرة الإنشائية:",
            options=[1, 2],
            format_func=lambda k: gen.ITEM_SPECS[k]["name_ar"],
            horizontal=True,
        )
        sp = gen.ITEM_SPECS[ic]

        c_left, c_right = st.columns([1.28, 1.0])
        with c_left:
            mix_mode = st.radio(
                "طريقة التجهيز:",
                ["خلط موقعي (مع الهدر القياسي 5%/8%/8%)", "خرسانة جاهزة (بدون هدر موقعي)"],
                horizontal=True,
            )
            is_rm = 1 if "جاهزة" in mix_mode else 0

            default_pour = float(sp["pour_prod_rm_m3_day"] if is_rm else sp["pour_prod_site_m3_day"])
            p_cfg1, p_cfg2, p_cfg3 = st.columns(3)
            pour_prod_in = p_cfg1.number_input(
                "إنتاجية الصب (م³/يوم)", min_value=5.0, value=default_pour, step=2.0,
                key=f"pour_p_{ic}_{is_rm}",
            )
            fw_prod_in = p_cfg2.number_input(
                "إنتاجية القالب (م²/يوم)", min_value=2.0, value=float(sp["fw_prod_m2_day"]), step=1.0,
                key=f"fw_p_{ic}",
            )
            fw_reuse_in = p_cfg3.number_input(
                "مرات استخدام الخشب", min_value=2.0, value=float(sp["fw_reuse"]), step=1.0,
                key=f"fw_r_{ic}",
            )

            if is_rm:
                rm_c1, rm_c2 = st.columns(2)
                rm_fee = rm_c1.number_input("كلفة الخبط والنقل والضخ (د.ع/م³)", min_value=0.0, value=float(sp["default_rm_fee"]), step=2500.0)
                mob_fee_total = rm_c2.number_input("أجر استدعاء مضخة ثابت للعملية (د.ع)", min_value=0.0, value=0.0, step=25000.0)
                equip_rate_in = 0.0
            else:
                rm_fee = 0.0
                eq_c1, eq_c2 = st.columns(2)
                equip_rate_in = eq_c1.number_input("إيجار الخباطة والهزاز (د.ع/يوم صب)", min_value=0.0, value=float(sp["equip_daily_site"]), step=5000.0)
                mob_fee_total = eq_c2.number_input("نقل ومقطوعيات موقعية ثابتة (د.ع)", min_value=0.0, value=0.0, step=10000.0)

            grade_opts = list(gen.CONCRETE_GRADES.keys()) + ["تخصيص يدوي"]
            sel_grade = st.selectbox("رتبة الخرسانة / نسبة الخلط:", grade_opts, index=grade_opts.index(sp["default_grade"]))
            if sel_grade == "تخصيص يدوي":
                g1, g2, g3 = st.columns(3)
                c_net = g1.number_input("سمنت صافي (كغم/م³)", value=400.0 if ic == 2 else 222.0, step=5.0)
                s_net = g2.number_input("رمل صافي (م³/م³)", value=0.41 if ic == 2 else 0.46, step=0.01)
                g_net = g3.number_input("حصى صافي (م³/م³)", value=0.82 if ic == 2 else 0.92, step=0.01)
            else:
                c_net, s_net, g_net = gen.CONCRETE_GRADES[sel_grade]
                st.caption(f"المكونات الصافية للمتر المكعب: سمنت `{c_net:.0f} كغم` | رمل `{s_net:.2f} م³` | حصى `{g_net:.2f} م³`")

            include_rebar = False
            include_rebar_in_sup = False
            bbs_res = None
            rb_gross_kg_m3 = 0.0
            d_main_mm, d_tie_mm, s_tie_cm, cov_cm, n_long = 20.0, 10.0, 15.0, 4.0, 12

            if ic == 1:
                d1, d2, d3, d4 = st.columns(4)
                count_n = int(d1.number_input("عدد الأسس", min_value=1, value=12))
                len_m = d2.number_input("طول الصب (م)", min_value=0.3, value=1.70, step=0.1)
                wid_m = d3.number_input("عرض الصب (م)", min_value=0.3, value=1.70, step=0.1)
                t_cm = d4.number_input("السمك (سم)", min_value=5.0, value=15.0, step=1.0)
                h_m = t_cm / 100.0
                vol_m3 = count_n * len_m * wid_m * h_m
                fw_mode = st.radio("نسبة القالب الخشبي:", ["حساب فعلي من محيط الأسس", "معادلة الدليل القياسي (2.75 م²/م³)"], horizontal=True)
                fw_ratio = (2.0 * (len_m + wid_m) / (len_m * wid_m)) if "فعلي" in fw_mode else 2.75
                audit_notes = audit_mbc304_blinding(t_cm)
                diag_params = {"len_m": len_m, "wid_m": wid_m, "h_m": h_m, "count_n": count_n}
            else:
                d1, d2, d3, d4 = st.columns(4)
                count_n = int(d1.number_input("عدد الأعمدة", min_value=1, value=8))
                b_cm = d2.number_input("عرض العمود b (سم)", min_value=15.0, value=40.0, step=5.0)
                d_cm = d3.number_input("عمق العمود d (سم)", min_value=15.0, value=80.0, step=5.0)
                h_m = d4.number_input("الارتفاع H (م)", min_value=1.0, value=3.20, step=0.1)
                len_m, wid_m = b_cm / 100.0, d_cm / 100.0
                vol_m3 = count_n * len_m * wid_m * h_m
                fw_ratio = (2.0 * (len_m + wid_m)) / (len_m * wid_m)

                rc_opt1, rc_opt2 = st.columns(2)
                include_rebar = rc_opt1.checkbox("تضمين حديد التسليح وتفريده (BBS)", value=True)
                if include_rebar:
                    rb_seq = rc_opt2.radio("تسلسل الحدادة مع القالب:", ["متتابعة (تُضاف للإشراف)", "متوازية (لا تُضاف للإشراف)"], horizontal=True)
                    include_rebar_in_sup = "متتابعة" in rb_seq
                    r1, r2, r3, r4, r5 = st.columns(5)
                    n_long = int(r1.number_input("عدد الطولية", min_value=4, value=12))
                    d_main_mm = float(r2.selectbox("قطر الطولي (ملم)", [12, 14, 16, 18, 20, 22, 25], index=4))
                    lap_factor = float(r3.number_input("معامل التراكب (×d)", min_value=30.0, value=45.0, step=5.0))
                    d_tie_mm = float(r4.selectbox("قطر الأتاري (ملم)", [8, 10, 12], index=1))
                    s_tie_cm = float(r5.number_input("تباعد الأتاري (سم)", min_value=5.0, value=15.0, step=1.0))
                    cov_cm = st.number_input("الغطاء الخرساني (سم)", min_value=2.0, value=4.0, step=0.5)
                    bbs_res = calc_column_bbs(len_m, wid_m, h_m, count_n, n_long, d_main_mm, lap_factor, d_tie_mm, s_tie_cm, cov_cm)
                    rb_gross_kg_m3 = bbs_res["gross_kg"] / vol_m3

                audit_notes = audit_mbc304_column(b_cm, d_cm, h_m, n_long, d_main_mm, d_tie_mm, s_tie_cm, cov_cm, include_rebar)
                diag_params = {
                    "len_m": len_m, "wid_m": wid_m, "h_m": h_m, "count_n": count_n,
                    "include_rebar": include_rebar, "n_long": n_long, "d_main_mm": d_main_mm, "cov_cm": cov_cm,
                }

        sup_daily_full = w_eng + w_adm + guard_cnt * w_grd
        custom_sup_per_m3 = (custom_sup_days / vol_m3) if (custom_sup_days > 0 and vol_m3 > 0) else 0.0
        mob_per_m3 = (mob_fee_total / vol_m3) if vol_m3 > 0 else 0.0

        feats, meta = gen.build_feature_dict(
            ic,
            cement_kg_net=c_net, sand_m3_net=s_net, gravel_m3_net=g_net,
            cement_price_ton=p_cem, sand_price_m3=p_sand, gravel_price_m3=p_gravel,
            wood_price_m3=p_wood, rebar_price_ton=p_rebar, rebar_gross_kg_m3=rb_gross_kg_m3,
            fw_ratio=fw_ratio, is_ready_mix=is_rm, rm_fee_per_m3=rm_fee, mob_fee_per_m3=mob_per_m3,
            w_skilled=w_sk, w_semi=w_se, w_unskilled=w_un, sup_daily_full=sup_daily_full,
            num_crews=num_crews, include_rebar_in_sup=include_rebar_in_sup,
            sup_load_ratio=sup_load_pct / 100.0, custom_sup_days_per_m3=custom_sup_per_m3,
            fw_reuse=fw_reuse_in, fw_prod_m2_day=fw_prod_in,
            pour_prod_m3_day=pour_prod_in, equip_daily_rate=equip_rate_in,
        )

        exact_res = gen.calculate_direct_unit_rate(ic, feats)
        direct_unit = exact_res["direct_unit"]
        final_unit = direct_unit * (1.0 + profit_pct / 100.0)
        total_final = final_unit * vol_m3

        ai_feats = bundle["features"][ic]
        ai_direct = float(bundle["models"][ic].predict(pd.DataFrame([feats])[ai_feats])[0])
        ai_final = ai_direct * (1.0 + profit_pct / 100.0)

        # حفظ القيم الحالية لتبويب تحليل الحساسية
        st.session_state["last_ic"] = ic
        st.session_state["last_feats"] = feats
        st.session_state["last_profit_pct"] = profit_pct

        diagram_png = render_engineering_diagram(ic, diag_params)
        st.session_state["last_diagram_png"] = diagram_png

        with c_right:
            st.image(diagram_png, use_container_width=True, caption="المخطط الهندسي التوضيحي (بالمتر)")
            st.markdown("#### 🔍 تدقيق أولي بالمدونة العراقية (MBC 304)")
            for lvl, msg in audit_notes:
                css = "ok-box" if lvl == "ok" else ("warn-box" if lvl == "warn" else "err-box")
                st.markdown(f'<div class="{css}">{msg}</div>', unsafe_allow_html=True)

        st.divider()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("الكمية الكلية", f"{vol_m3:,.3f} م³")
        m2.metric("نسبة القالب", f"{fw_ratio:.2f} م²/م³")
        m3.metric("السعر النهائي (قياسي)", f"{final_unit:,.0f} د.ع/م³")
        m4.metric(f"توقع AI ({bundle['model_names'][ic]})", f"{ai_final:,.0f} د.ع/م³", delta=f"{ai_final - final_unit:+,.0f} د.ع")
        m5.metric("الإجمالي للفقرة", f"{total_final:,.0f} د.ع")

        est_days_total = meta["raw_site_days_per_m3"] * vol_m3 / num_crews
        st.caption(
            f"تفصيل الكلفة المباشرة/م³: مواد خرسانة **{exact_res['conc_mat']:,.0f}** + خشب **{exact_res['wood_mat']:,.0f}** + "
            f"حديد وسيم **{exact_res['rb_mat']:,.0f}** + نجارة **{meta['fw_labor']:,.0f}** + صب **{meta['pour_labor']:,.0f}** + "
            f"حدادة **{meta['rb_labor']:,.0f}** + معدات صب **{exact_res['equip_cost']:,.0f}** + "
            f"ضخ/مقطوعية **{exact_res['fixed_cost']:,.0f}** + إشراف ({sup_load_pct}%) **{exact_res['sup_cost']:,.0f}** = "
            f"**{direct_unit:,.0f} د.ع/م³** | بدون إشراف: **{exact_res['direct_no_sup']:,.0f} د.ع/م³** | "
            f"المدة التقديرية ({num_crews} فرق): **{max(1, math.ceil(est_days_total))} يوم** (أيام الصب الفعلية: {meta['pour_days']*vol_m3:.2f} يوم)"
        )

        # ---- حاسبة تحليل عرض المقاول ونسبة الربح الضمنية ----
        with st.expander("💰 حاسبة تحليل عرض المقاول ونسبة الربح الضمنية (سوق العراق)", expanded=True):
            tpl_name = st.selectbox("قالب مقارنة السوق الإرشادي:", list(gen.MARKET_MARKUP_TEMPLATES.keys()))
            m_low, m_hi, def_ovh = gen.MARKET_MARKUP_TEMPLATES[tpl_name]
            q1, q2, q3 = st.columns([1.2, 1.0, 1.8])
            c_quote = q1.number_input(
                "عرض سعر المقاول (د.ع/م³):", min_value=0.0,
                value=float(round(direct_unit * (1.0 + (m_low + m_hi) / 200.0), -3)), step=5000.0,
                key=f"c_quote_{ic}_{is_rm}_{int(include_rebar)}_{sel_gov}_{sup_load_pct}",
            )
            ovh_pct = q2.number_input("استقطاعات/إدارية/كفالات (%):", min_value=0.0, max_value=30.0, value=float(def_ovh), step=1.0)
            q_res = analyze_contractor_quote(c_quote, direct_unit, ovh_pct)
            q3.info(
                f"هامش المقاول الإجمالي فوق الكلفة المباشرة: **{q_res['implied_markup_pct']:+.1f}%** ({q_res['diff_iqd']:+,.0f} د.ع/م³) | "
                f"صافي الربح التقديري بعد خصم ({ovh_pct:.0f}%): **{q_res['implied_net_pct']:+.1f}%** | "
                f"النطاق الإرشادي للقالب: **{m_low:.0f}% – {m_hi:.0f}%**"
            )

        if bbs_res is not None:
            st.markdown(f"#### 🔩 جدول تفريد حديد التسليح (BBS) — الإجمالي مع الهدر 5%: **{bbs_res['gross_kg']:,.1f} كغم** ({rb_gross_kg_m3:.1f} كغم/م³)")
            st.dataframe(bbs_res["bbs_df"], use_container_width=True, hide_index=True)

        if st.button("➕ إضافة الفقرة إلى جدول الكميات (BOQ)", type="primary"):
            st.session_state["boq_list"].append({
                "item_code": ic,
                "item_name_ar": sp["name_ar"],
                "item_name_en": sp["name_en"],
                "unit": sp["unit_ar"],
                "qty": round(vol_m3, 3),
                "unit_price_exact": round(final_unit, 0),
                "unit_price_ai": round(ai_final, 0),
                "direct_no_sup": round(exact_res["direct_no_sup"], 0),
                "total_exact": round(total_final, 0),
                "len_m": float(len_m),
                "wid_m": float(wid_m),
                "h_m": float(h_m),
                "count_n": int(count_n),
                "concrete_grade": sel_grade,
                "mix_mode": "جاهزة" if is_rm else "موقعي",
                "rebar_gross_kg": round(bbs_res["gross_kg"], 1) if bbs_res else 0.0,
                "bbs_records": bbs_res["bbs_df"].to_dict("records") if bbs_res else [],
            })
            st.success("تمت إضافة الفقرة إلى جدول الكميات بنجاح.")

    # ===== تبويب 2: جدول الكميات والتصدير =====
    with tab_boq:
        boq_list = st.session_state["boq_list"]
        if not boq_list:
            st.info("جدول الكميات فارغ حالياً. أضف فقرة من التبويب الأول.")
        else:
            boq_df = pd.DataFrame(boq_list)[[
                "item_name_ar", "concrete_grade", "mix_mode", "count_n",
                "qty", "rebar_gross_kg", "direct_no_sup", "unit_price_exact", "unit_price_ai", "total_exact"
            ]]
            boq_df.columns = [
                "الفقرة", "الرتبة", "الخلط", "العدد", "الكمية (م³)",
                "الحديد مع الهدر (كغم)", "مباشر بدون إشراف", "سعر الوحدة (د.ع)", "توقع AI (د.ع)", "الإجمالي (د.ع)"
            ]
            st.dataframe(boq_df, use_container_width=True, hide_index=True)
            st.metric("المجموع الكلي لجدول الكميات", f"{sum(x['total_exact'] for x in boq_list):,.0f} د.ع")

            bbs_rows = []
            for idx, it in enumerate(boq_list, 1):
                for r in it.get("bbs_records", []):
                    row_c = {"رقم الفقرة": idx, "الفقرة": it["item_name_ar"]}
                    row_c.update(r)
                    bbs_rows.append(row_c)
            bbs_all_df = pd.DataFrame(bbs_rows) if bbs_rows else None

            sens_now = compute_sensitivity(
                st.session_state.get("last_ic", 1),
                st.session_state.get("last_feats", {}),
                st.session_state.get("last_profit_pct", 15),
            ) if st.session_state.get("last_feats") else pd.DataFrame()

            ex1, ex2, ex3, ex4 = st.columns(4)
            excel_bytes = build_excel_bytes(boq_df, sens_now, bt_df, fc_df, bbs_all_df)
            ex1.download_button("📥 Excel شامل ومنسق", excel_bytes, "Iraq_BOQ_V5.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            dxf_bytes = generate_autocad_dxf(boq_list)
            ex2.download_button("📐 AutoCAD DXF (بالمتر)", dxf_bytes, "Iraq_Structural_V5.dxf", mime="application/dxf")

            if HAS_FPDF:
                pdf_bytes = generate_pdf_report(company_en, f"{sel_year}-{sel_month:02d}", boq_list, st.session_state.get("last_diagram_png"))
                ex3.download_button("📄 PDF (إنجليزي + مخطط)", pdf_bytes, "Iraq_BOQ_V5.pdf", mime="application/pdf")
            else:
                ex3.caption("ثبّت fpdf2 لتفعيل PDF.")

            if ex4.button("🗑️ تفريغ الجدول"):
                st.session_state["boq_list"] = []
                st.rerun()

    # ===== تبويب 3: تحليل الحساسية =====
    with tab_sens:
        st.subheader("تحليل الحساسية (Tornado Chart — أثر تغيّر ±10% في كل مدخل على سعر م³)")
        if st.session_state.get("last_feats"):
            sens_df = compute_sensitivity(st.session_state["last_ic"], st.session_state["last_feats"], st.session_state["last_profit_pct"])
            if not sens_df.empty:
                st.image(render_tornado_chart(sens_df), use_container_width=True)
                st.dataframe(sens_df.sort_values("التغير الكلي (د.ع/م³)", ascending=False), use_container_width=True, hide_index=True)

    # ===== تبويب 4: التحقق الميداني =====
    with tab_field:
        st.subheader("جدول التحقق الميداني مقابل عروض أسعار المقاولين الحقيقية")
        st.caption("أدخل 5 إلى 15 عرض سعر حقيقي (بغداد أو البصرة) لحساب MAE وMAPE والانحياز (Bias) لفصل النتائج والمناقشة.")
        up = st.file_uploader("أو ارفع ملف CSV بأعمدة: Project_Ref, Governorate, Item, System_Price_IQD, Market_Quote_IQD", type=["csv"])
        if up is not None:
            st.session_state["field_val_df"] = pd.read_csv(up)

        edited = st.data_editor(st.session_state["field_val_df"], num_rows="dynamic", use_container_width=True)
        st.session_state["field_val_df"] = edited
        val_stats = compute_field_validation_metrics(edited)
        if val_stats["count"] == 0:
            st.info("أدخل قيمة واحدة على الأقل في عمود `Market_Quote_IQD` لتظهر إحصاءات الخطأ الميداني الحقيقي.")
        else:
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("عدد العينات", val_stats["count"])
            v2.metric("MAE الميداني", f"{val_stats['mae']:,.0f} د.ع/م³")
            v3.metric("MAPE الميداني", f"{val_stats['mape']:.2f}%")
            v4.metric("الانحياز (Bias)", f"{val_stats['bias_pct']:+.2f}%")
            st.dataframe(val_stats["table"], use_container_width=True, hide_index=True)

    # ===== تبويب 5: التقدير السريع المحلي =====
    with tab_chat:
        st.markdown("مثال: `8 اعمدة 0.40x0.80 ارتفاع 3.2 بغداد C25` أو `12 صب نظافة 1.7x1.7 سمك 0.15 البصرة 1:3:6`")
        q_txt = st.text_input("الوصف السريع:")
        if st.button("احسب محلياً") and q_txt.strip():
            parsed = parse_quick_offline_query(q_txt, gov_df["Governorate"].tolist())
            missing = []
            if parsed["item_code"] is None:
                missing.append("نوع الفقرة (صب نظافة أو أعمدة)")
            if parsed["gov"] is None:
                missing.append("اسم المحافظة")
            if len(parsed["nums"]) < 3:
                missing.append("الأبعاد (العدد/الطول/العرض/الارتفاع أو السمك)")
            if missing:
                st.warning("يرجى توضيح العناصر الناقصة: " + "، ".join(missing))
            else:
                q_ic = parsed["item_code"]
                q_gov_row = gov_df[gov_df["Governorate"] == parsed["gov"]].iloc[0]
                qn = parsed["nums"]
                q_cnt, q_l, q_w, q_h = (int(qn[0]), qn[1], qn[2], qn[3]) if len(qn) >= 4 else (1, qn[0], qn[1], qn[2])
                q_vol = q_cnt * q_l * q_w * q_h
                q_sp = gen.ITEM_SPECS[q_ic]
                q_c, q_s, q_g = gen.CONCRETE_GRADES[q_sp["default_grade"]]
                q_fw = (2.0 * (q_l + q_w) / (q_l * q_w))
                q_tf = float(q_gov_row["Transport_Factor"])
                qf, _ = gen.build_feature_dict(
                    q_ic,
                    cement_kg_net=q_c, sand_m3_net=q_s, gravel_m3_net=q_g,
                    cement_price_ton=float(fc_row[f"Cement_Res_Ton{scen_sfx}"]) * q_tf,
                    sand_price_m3=float(fc_row[f"Sand_m3{scen_sfx}"]) * q_tf,
                    gravel_price_m3=float(fc_row[f"Gravel_m3{scen_sfx}"]) * q_tf,
                    wood_price_m3=float(fc_row[f"Wood_m3{scen_sfx}"]) * q_tf,
                    rebar_price_ton=float(fc_row[f"Rebar_Ton{scen_sfx}"]) * q_tf,
                    rebar_gross_kg_m3=0.0, fw_ratio=q_fw, is_ready_mix=0,
                    w_skilled=float(q_gov_row["Skilled"]), w_semi=float(q_gov_row["Semi_Skilled"]),
                    w_unskilled=float(q_gov_row["Unskilled"]),
                    sup_daily_full=float(q_gov_row["Engineer"] + q_gov_row["Admin"] + q_gov_row["Guard"]),
                    sup_load_ratio=sup_load_pct / 100.0,
                )
                q_unit = gen.calculate_direct_unit_rate(q_ic, qf)["direct_unit"] * (1.0 + profit_pct / 100.0)
                st.success(
                    f"**{q_sp['name_ar']}** — محافظة **{parsed['gov']}** | "
                    f"الحجم: **{q_vol:.3f} م³** | السعر (خلط موقعي بدون حديد للأعمدة، ربح {profit_pct}%، إشراف {sup_load_pct}%): "
                    f"**{q_unit:,.0f} د.ع/م³** | الإجمالي: **{q_unit * q_vol:,.0f} د.ع**"
                )

    # ===== تبويب 6: أداء النماذج والتنبؤ =====
    with tab_ai:
        st.info(bundle.get("note_ar", ""))
        st.subheader("مقارنة أداء النماذج (Hold-out 20% + 5-Fold CV + اختبار تضخم 2035)")
        rows_m = []
        for k_ic in (1, 2):
            for mdl_name, stats in bundle["metrics"][k_ic]["all"].items():
                rows_m.append({
                    "الفقرة": gen.ITEM_SPECS[k_ic]["name_ar"],
                    "النموذج": mdl_name,
                    "مختار؟": "✅" if mdl_name == bundle["model_names"][k_ic] else "",
                    "R² (%)": round(stats["r2"], 4),
                    "MAE (د.ع/م³)": round(stats["mae"], 2),
                    "MAPE (%)": round(stats["mape"], 4),
                    "CV5 R² (%)": f"{stats['cv_r2_mean']:.3f} ± {stats['cv_r2_std']:.3f}",
                    "CV5 MAE": f"{stats['cv_mae_mean']:,.1f} ± {stats['cv_mae_std']:,.1f}",
                    "خطأ تضخم 2035 (%)": round(stats["stress_err_pct"], 2),
                })
        st.dataframe(pd.DataFrame(rows_m), use_container_width=True, hide_index=True)

        if not bt_df.empty:
            st.subheader("الاختبار الرجعي لمحرك التنبؤ (التدريب ك1–آب 2026 ← الاختبار أيلول–ت1 2026)")
            st.dataframe(bt_df, use_container_width=True, hide_index=True)

        st.subheader("سيناريوهات التنبؤ (2026 – 2030)")
        mat_pick = st.selectbox("اختر المادة لعرض سيناريوهاتها:", ["Cement_Res_Ton", "Rebar_Ton", "Wood_m3", "Sand_m3", "Gravel_m3"])
        chart_df = fc_df.set_index("Month_Index")[[f"{mat_pick}_Opt", f"{mat_pick}_Base", f"{mat_pick}_Pess"]]
        chart_df.columns = ["متفائل (Opt)", "أساسي (Base)", "متشائم (Pess)"]
        st.line_chart(chart_df)


if __name__ == "__main__":
    main()
