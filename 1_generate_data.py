# -*- coding: utf-8 -*-
"""
1_generate_data.py — النسخة V5 (v5_grad_project_exact)
المصدر الموحد للثوابت الهندسية، جداول المحافظات الـ 18، معادلات التسعير القياسي،
وتوليد البيانات التدريبية لفقرتي:
  (1) صب خرسانة النظافة تحت الأسس (1-1)
  (2) الأعمدة الخرسانية المسلحة (مع دعم تفريد حديد التسليح BBS)
"""

from pathlib import Path
import numpy as np
import pandas as pd

MODEL_VERSION = "v5_grad_project_exact"
BASE_DIR = Path(__file__).resolve().parent

# ==============================================================================
# الثوابت الهندسية القياسية (مصدر واحد للحقيقة لجميع الملفات)
# ==============================================================================
WOOD_THICKNESS_M = 0.025            # سمك خشب القالب القياسي (م)
BINDING_WIRE_KG_PER_TON = 11.0      # كغم سيم تربيط لكل طن حديد تسليح
BINDING_WIRE_PRICE_IQD_KG = 2000.0  # د.ع/كغم سيم تربيط
BINDING_WIRE_PER_TON = BINDING_WIRE_KG_PER_TON * BINDING_WIRE_PRICE_IQD_KG  # 22,000 د.ع/طن
REBAR_PROD_TON_PER_DAY = 0.50       # إنتاجية فرقة حدادة (1 حداد + 4 عمال غير ماهرين)
REBAR_SKILLED_PER_CREW = 1.0
REBAR_UNSKILLED_PER_CREW = 4.0

# نسب الهدر القياسية عند الخلط الموقعي فقط (الخرسانة الجاهزة = 0% هدر موقعي للمواد)
WASTE_CEMENT_SITE = 1.05
WASTE_SAND_SITE = 1.08
WASTE_GRAVEL_SITE = 1.08
WASTE_REBAR = 1.05

# معاملات المنشأ والبدائل المستخرجة من نشرة تشرين الأول 2026 الرسمية (وزارة التخطيط)
ORIGIN_MULTIPLIERS = {
    "Cement_Res": {
        "عراقي (رسمي — 154,000)": 1.0000,
        "أجنبي (رسمي — 185,000)": round(185.0 / 154.0, 4),   # 1.2013
    },
    "Rebar": {
        "عراقي (رسمي — 1,050,000)": 1.0000,
        "عربي (رسمي — 1,100,000)": round(1100.0 / 1050.0, 4),              # 1.0476
        "أجنبي إيراني/تركي (رسمي — 1,152,000)": round(1152.0 / 1050.0, 4), # 1.0971
    },
    "Wood": {
        "عراقي (رسمي — 487,000)": 1.0000,
        "أجنبي (رسمي — 557,000)": round(557.0 / 487.0, 4),   # 1.1437
    },
}

AGG_ALTERNATIVES = {
    "Sand": {
        "رمل أسود — قياسي (18,000)": 1.0000,
        "رمل أحمر (22,000)": round(22.0 / 18.0, 4),          # 1.2222
    },
    "Gravel": {
        "حصو عادي — قياسي (22,000)": 1.0000,
        "حصو مكسر (24,000)": round(24.0 / 22.0, 4),          # 1.0909
    },
}

# رتب الخرسانة (الصافية لكل 1 م³ خرسانة طرية): مقارنة بين الاسمي القياسي والحجم الجاف (1.54)
CONCRETE_GRADES = {
    "C15 (1:3:6) - قياسي اسمي (200 كغم)":        (200.0, 0.45, 0.90),
    "C15 (1:3:6) - حجم جاف 1.54 (222 كغم)":      (222.0, 0.46, 0.92),
    "C20 (1:2:4) - قياسي اسمي (300 كغم)":        (300.0, 0.42, 0.84),
    "C20 (1:2:4) - حجم جاف 1.54 (317 كغم)":      (317.0, 0.44, 0.88),
    "C25 (1:1.5:3) - قياسي اسمي (400 كغم)":      (400.0, 0.41, 0.82),
    "C25 (1:1.5:3) - حجم جاف 1.54 (403 كغم)":    (403.0, 0.42, 0.84),
    "C30 (420 كغم)":                              (420.0, 0.40, 0.80),
    "C35 (450 كغم)":                              (450.0, 0.39, 0.78),
    "C40 (480 كغم)":                              (480.0, 0.38, 0.76),
}

# مواصفات الفقرتين (مع فصل إنتاجية الصب الموقعي عن الخرسانة الجاهزة)
ITEM_SPECS = {
    1: {
        "name_ar": "صب خرسانة النظافة تحت الأسس (1-1)",
        "name_en": "Blinding Concrete Under Foundations (1-1)",
        "unit_ar": "م³",
        "unit_en": "m3",
        "fw_reuse": 12.0,
        "fw_prod_m2_day": 10.0,
        "fw_skilled": 1.0,
        "fw_unskilled": 2.0,
        "pour_prod_site_m3_day": 20.0,    # خباطة موقعية صغيرة
        "pour_prod_rm_m3_day": 120.0,     # خرسانة جاهزة + مضخة
        "pour_skilled": 1.0,
        "pour_semi": 1.0,
        "pour_unskilled": 5.0,
        "equip_daily_site": 65000.0,      # خباطة + هزاز + عدة صب (أيام الصب فقط)
        "default_rm_fee": 25000.0,        # كلفة خبط ونقل وضخ/م³ للجاهزة
        "allow_rebar": False,
        "default_fw_ratio": 2.75,
        "default_grade": "C15 (1:3:6) - حجم جاف 1.54 (222 كغم)",
    },
    2: {
        "name_ar": "الأعمدة الخرسانية المسلحة",
        "name_en": "Reinforced Concrete Columns",
        "unit_ar": "م³",
        "unit_en": "m3",
        "fw_reuse": 10.0,
        "fw_prod_m2_day": 12.0,
        "fw_skilled": 1.0,
        "fw_unskilled": 2.0,
        "pour_prod_site_m3_day": 16.0,    # خباطة موقعية + رفع/هزاز
        "pour_prod_rm_m3_day": 100.0,     # خرسانة جاهزة + مضخة
        "pour_skilled": 1.0,
        "pour_semi": 1.0,
        "pour_unskilled": 5.0,
        "equip_daily_site": 65000.0,      # خباطة + هزاز (أيام الصب فقط)
        "default_rm_fee": 35000.0,
        "allow_rebar": True,
        "default_fw_ratio": 7.50,
        "default_grade": "C25 (1:1.5:3) - قياسي اسمي (400 كغم)",
    },
}

# الميزات الفيزيائية الخطية/ثنائية الخطية (تسمح بتمديد دقيق 100% حتى عند تغيير الإنتاجيات والأسعار)
ITEM_FEATURES = {
    1: [
        "Cement_Ton_Gross", "Cement_Price_Ton",
        "Sand_M3_Gross", "Sand_Price_m3",
        "Gravel_M3_Gross", "Gravel_Price_m3",
        "Wood_M3_Per_M3", "Wood_Price_m3",
        "Skilled_Days_Per_M3", "Skilled_Wage",
        "Semi_Days_Per_M3", "Semi_Wage",
        "Unskilled_Days_Per_M3", "Unskilled_Wage",
        "Equip_Days_Per_M3", "Equip_Daily_Rate",
        "Sup_Days_Per_M3", "Sup_Daily_Rate",
        "Fixed_Per_M3",
    ],
    2: [
        "Cement_Ton_Gross", "Cement_Price_Ton",
        "Sand_M3_Gross", "Sand_Price_m3",
        "Gravel_M3_Gross", "Gravel_Price_m3",
        "Wood_M3_Per_M3", "Wood_Price_m3",
        "Rebar_Ton_Gross", "Rebar_Price_Ton",
        "Skilled_Days_Per_M3", "Skilled_Wage",
        "Semi_Days_Per_M3", "Semi_Wage",
        "Unskilled_Days_Per_M3", "Unskilled_Wage",
        "Equip_Days_Per_M3", "Equip_Daily_Rate",
        "Sup_Days_Per_M3", "Sup_Daily_Rate",
        "Fixed_Per_M3",
    ],
}

# قوالب هوامش الربح والمصاريف الإرشادية في سوق المقاولين العراقي (غير ملزمة قانونياً)
MARKET_MARKUP_TEMPLATES = {
    "مقاول ثانوي / تنفيذ مباشر (10% – 15%)":   (10.0, 15.0, 0.0),
    "مقاول رئيسي / قطاع خاص (15% – 20%)":       (15.0, 20.0, 0.0),
    "مناقصة رسمية / حكومية (20% – 30%)":        (20.0, 30.0, 5.0),
}

# الأجور الرسمية للمحافظات الـ 15 (تشرين الأول 2026) + تقديريات محافظات إقليم كردستان الـ 3
GOVERNORATES_DATA = [
    {"Governorate": "بغداد",       "Region": "الوسط",  "Transport_Factor": 1.00, "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 25000, "Guard": 20000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "البصرة",      "Region": "الجنوب", "Transport_Factor": 1.04, "Skilled": 50000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 30000, "Guard": 20000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "نينوى",       "Region": "الشمال", "Transport_Factor": 1.02, "Skilled": 65000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 25000, "Guard": 20000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "كركوك",       "Region": "الشمال", "Transport_Factor": 1.02, "Skilled": 50000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 25000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "ديالى",       "Region": "الوسط",  "Transport_Factor": 1.01, "Skilled": 75000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 20000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "الأنبار",     "Region": "الغرب",  "Transport_Factor": 1.03, "Skilled": 70000, "Semi_Skilled": 30000, "Unskilled": 20000, "Engineer": 50000, "Admin": 25000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "بابل",        "Region": "الوسط",  "Transport_Factor": 1.00, "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 55000, "Admin": 20000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "كربلاء",      "Region": "الوسط",  "Transport_Factor": 1.01, "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 50000, "Admin": 25000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "النجف",       "Region": "الوسط",  "Transport_Factor": 1.01, "Skilled": 60000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 60000, "Admin": 25000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "واسط",        "Region": "الوسط",  "Transport_Factor": 1.02, "Skilled": 45000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 75000, "Admin": 25000, "Guard": 10000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "صلاح الدين",  "Region": "الشمال", "Transport_Factor": 1.02, "Skilled": 40000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 20000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "القادسية",    "Region": "الجنوب", "Transport_Factor": 1.02, "Skilled": 75000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 40000, "Admin": 25000, "Guard": 15000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "المثنى",      "Region": "الجنوب", "Transport_Factor": 1.03, "Skilled": 60000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 40000, "Admin": 20000, "Guard": 10000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "ذي قار",      "Region": "الجنوب", "Transport_Factor": 1.02, "Skilled": 60000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 50000, "Admin": 30000, "Guard": 10000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "ميسان",       "Region": "الجنوب", "Transport_Factor": 1.03, "Skilled": 65000, "Semi_Skilled": 30000, "Unskilled": 25000, "Engineer": 40000, "Admin": 20000, "Guard": 10000, "Data_Source": "نشرة رسمية (ت1 2026)"},
    {"Governorate": "أربيل",       "Region": "الإقليم", "Transport_Factor": 1.05, "Skilled": 75000, "Semi_Skilled": 40000, "Unskilled": 30000, "Engineer": 85000, "Admin": 30000, "Guard": 20000, "Data_Source": "تقديري - خارج تغطية النشرة"},
    {"Governorate": "السليمانية",  "Region": "الإقليم", "Transport_Factor": 1.06, "Skilled": 70000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 80000, "Admin": 30000, "Guard": 20000, "Data_Source": "تقديري - خارج تغطية النشرة"},
    {"Governorate": "دهوك",        "Region": "الإقليم", "Transport_Factor": 1.06, "Skilled": 70000, "Semi_Skilled": 35000, "Unskilled": 25000, "Engineer": 75000, "Admin": 25000, "Guard": 20000, "Data_Source": "تقديري - خارج تغطية النشرة"},
]


def build_feature_dict(
    item_code: int,
    *,
    cement_kg_net: float,
    sand_m3_net: float,
    gravel_m3_net: float,
    cement_price_ton: float,
    sand_price_m3: float,
    gravel_price_m3: float,
    wood_price_m3: float,
    rebar_price_ton: float = 0.0,
    rebar_gross_kg_m3: float = 0.0,
    fw_ratio: float,
    is_ready_mix: int,
    rm_fee_per_m3: float = 0.0,
    mob_fee_per_m3: float = 0.0,
    w_skilled: float,
    w_semi: float,
    w_unskilled: float,
    sup_daily_full: float,
    num_crews: int = 1,
    include_rebar_in_sup: bool = True,
    sup_load_ratio: float = 1.0,
    custom_sup_days_per_m3: float = 0.0,
    fw_reuse: float = None,
    fw_prod_m2_day: float = None,
    pour_prod_m3_day: float = None,
    equip_daily_rate: float = None,
) -> tuple:
    """يبني قاموس الميزات الموحد للذكاء الاصطناعي وتفصيل التكاليف التحليلية."""
    sp = ITEM_SPECS[int(item_code)]
    num_crews = max(1, int(num_crews))
    fw_reuse = float(fw_reuse if fw_reuse is not None else sp["fw_reuse"])
    fw_prod = float(fw_prod_m2_day if fw_prod_m2_day is not None else sp["fw_prod_m2_day"])
    if pour_prod_m3_day is None:
        pour_prod = float(sp["pour_prod_rm_m3_day"] if int(is_ready_mix) == 1 else sp["pour_prod_site_m3_day"])
    else:
        pour_prod = float(pour_prod_m3_day)
    eq_rate = float(equip_daily_rate if equip_daily_rate is not None else sp["equip_daily_site"])

    if int(is_ready_mix) == 1:
        c_ton_g = float(cement_kg_net) / 1000.0
        s_m3_g = float(sand_m3_net)
        g_m3_g = float(gravel_m3_net)
        eq_days = 0.0
        fixed_per_m3 = float(rm_fee_per_m3) + float(mob_fee_per_m3)
    else:
        c_ton_g = (float(cement_kg_net) * WASTE_CEMENT_SITE) / 1000.0
        s_m3_g = float(sand_m3_net) * WASTE_SAND_SITE
        g_m3_g = float(gravel_m3_net) * WASTE_GRAVEL_SITE
        eq_days = 1.0 / max(1.0, pour_prod)  # المعدات (خباطة/هزاز) تُحتسب في أيام الصب فقط
        fixed_per_m3 = float(mob_fee_per_m3)

    wood_m3 = (float(fw_ratio) * WOOD_THICKNESS_M) / max(1.0, fw_reuse)
    fw_days = float(fw_ratio) / max(0.5, fw_prod)
    pour_days = 1.0 / max(1.0, pour_prod)

    rb_ton_g = (float(rebar_gross_kg_m3) / 1000.0) if sp["allow_rebar"] else 0.0
    rb_days = (rb_ton_g / REBAR_PROD_TON_PER_DAY) if sp["allow_rebar"] else 0.0

    sk_days = fw_days * sp["fw_skilled"] + pour_days * sp["pour_skilled"] + rb_days * REBAR_SKILLED_PER_CREW
    se_days = pour_days * sp["pour_semi"]
    un_days = fw_days * sp["fw_unskilled"] + pour_days * sp["pour_unskilled"] + rb_days * REBAR_UNSKILLED_PER_CREW

    raw_site_days = fw_days + pour_days + (rb_days if include_rebar_in_sup else 0.0)
    if custom_sup_days_per_m3 > 0.0:
        sup_days = float(custom_sup_days_per_m3) * float(sup_load_ratio)
    else:
        sup_days = (raw_site_days / num_crews) * float(sup_load_ratio)

    feats = {
        "Cement_Ton_Gross": c_ton_g,
        "Cement_Price_Ton": float(cement_price_ton),
        "Sand_M3_Gross": s_m3_g,
        "Sand_Price_m3": float(sand_price_m3),
        "Gravel_M3_Gross": g_m3_g,
        "Gravel_Price_m3": float(gravel_price_m3),
        "Wood_M3_Per_M3": wood_m3,
        "Wood_Price_m3": float(wood_price_m3),
        "Skilled_Days_Per_M3": sk_days,
        "Skilled_Wage": float(w_skilled),
        "Semi_Days_Per_M3": se_days,
        "Semi_Wage": float(w_semi),
        "Unskilled_Days_Per_M3": un_days,
        "Unskilled_Wage": float(w_unskilled),
        "Equip_Days_Per_M3": eq_days,
        "Equip_Daily_Rate": eq_rate if eq_days > 0 else 0.0,
        "Sup_Days_Per_M3": sup_days,
        "Sup_Daily_Rate": float(sup_daily_full),
        "Fixed_Per_M3": fixed_per_m3,
    }
    if sp["allow_rebar"]:
        feats["Rebar_Ton_Gross"] = rb_ton_g
        feats["Rebar_Price_Ton"] = float(rebar_price_ton)

    meta = {
        "fw_days": fw_days,
        "pour_days": pour_days,
        "rb_days": rb_days,
        "raw_site_days_per_m3": raw_site_days,
        "site_days_parallel_per_m3": raw_site_days / num_crews,
        "fw_labor": fw_days * (sp["fw_skilled"] * w_skilled + sp["fw_unskilled"] * w_unskilled),
        "pour_labor": pour_days * (sp["pour_skilled"] * w_skilled + sp["pour_semi"] * w_semi + sp["pour_unskilled"] * w_unskilled),
        "rb_labor": rb_days * (REBAR_SKILLED_PER_CREW * w_skilled + REBAR_UNSKILLED_PER_CREW * w_unskilled),
    }
    return feats, meta


def calculate_direct_unit_rate(item_code: int, feats: dict) -> dict:
    """حساب الكلفة المباشرة لكل 1 م³ مباشرةً من قاموس الميزات (مطابق 100% لنموذج التدريب)."""
    sp = ITEM_SPECS[int(item_code)]
    conc_mat = (
        float(feats["Cement_Ton_Gross"]) * float(feats["Cement_Price_Ton"])
        + float(feats["Sand_M3_Gross"]) * float(feats["Sand_Price_m3"])
        + float(feats["Gravel_M3_Gross"]) * float(feats["Gravel_Price_m3"])
    )
    wood_mat = float(feats["Wood_M3_Per_M3"]) * float(feats["Wood_Price_m3"])
    rb_mat = 0.0
    if sp["allow_rebar"]:
        rb_mat = float(feats["Rebar_Ton_Gross"]) * (float(feats["Rebar_Price_Ton"]) + BINDING_WIRE_PER_TON)

    sk_lab = float(feats["Skilled_Days_Per_M3"]) * float(feats["Skilled_Wage"])
    se_lab = float(feats["Semi_Days_Per_M3"]) * float(feats["Semi_Wage"])
    un_lab = float(feats["Unskilled_Days_Per_M3"]) * float(feats["Unskilled_Wage"])
    labor_total = sk_lab + se_lab + un_lab

    equip_cost = float(feats["Equip_Days_Per_M3"]) * float(feats["Equip_Daily_Rate"])
    sup_cost = float(feats["Sup_Days_Per_M3"]) * float(feats["Sup_Daily_Rate"])
    fixed_cost = float(feats["Fixed_Per_M3"])

    direct_no_sup = conc_mat + wood_mat + rb_mat + labor_total + equip_cost + fixed_cost
    direct_unit = direct_no_sup + sup_cost

    return {
        "conc_mat": conc_mat,
        "wood_mat": wood_mat,
        "rb_mat": rb_mat,
        "sk_lab": sk_lab,
        "se_lab": se_lab,
        "un_lab": un_lab,
        "labor_total": labor_total,
        "equip_cost": equip_cost,
        "sup_cost": sup_cost,
        "fixed_cost": fixed_cost,
        "direct_no_sup": direct_no_sup,
        "direct_unit": direct_unit,
    }


def generate_dataset(item_code: int, n_samples: int = 6000, seed: int = 2026) -> pd.DataFrame:
    """توليد بيانات تدريبية متوازنة تغطي أسعار 2026–2030 وتنوع الإنتاجيات والفرق والجاهز/الموقعي."""
    rng = np.random.default_rng(seed + item_code)
    sp = ITEM_SPECS[item_code]
    rows = []

    for _ in range(n_samples):
        is_rm = int(rng.random() < 0.35)
        c_p = rng.uniform(100000, 320000)
        s_p = rng.uniform(12000, 42000)
        g_p = rng.uniform(15000, 45000)
        w_p = rng.uniform(350000, 900000)
        r_p = rng.uniform(850000, 1650000) if sp["allow_rebar"] else 0.0

        w_sk = rng.uniform(35000, 110000)
        w_se = rng.uniform(25000, 60000)
        w_un = rng.uniform(15000, 50000)
        sup_daily = rng.uniform(60000, 260000)
        num_crews = int(rng.choice([1, 2, 3, 4], p=[0.55, 0.25, 0.12, 0.08]))
        sup_load = float(rng.uniform(0.0, 1.0)) if rng.random() < 0.45 else 1.0
        eq_rate = rng.uniform(45000, 95000)
        rm_fee = rng.uniform(15000, 65000) if is_rm else 0.0
        mob_fee_m3 = rng.uniform(0.0, 15000.0) if rng.random() < 0.35 else 0.0

        if item_code == 1:
            c_net = rng.uniform(170, 270)
            s_net = rng.uniform(0.40, 0.54)
            g_net = rng.uniform(0.80, 1.02)
            fw_r = rng.uniform(0.8, 10.0)
            fw_reuse = rng.uniform(8.0, 16.0)
            fw_prod = rng.uniform(7.0, 16.0)
            pour_prod = rng.uniform(80.0, 160.0) if is_rm else rng.uniform(12.0, 35.0)
            rb_kg = 0.0
            inc_rb_sup = False
        else:
            c_net = rng.uniform(300, 500)
            s_net = rng.uniform(0.35, 0.50)
            g_net = rng.uniform(0.70, 0.90)
            fw_r = rng.uniform(3.5, 20.0)
            fw_reuse = rng.uniform(6.0, 14.0)
            fw_prod = rng.uniform(8.0, 18.0)
            pour_prod = rng.uniform(60.0, 140.0) if is_rm else rng.uniform(10.0, 28.0)
            rb_kg = rng.uniform(50.0, 380.0) if rng.random() < 0.70 else 0.0
            inc_rb_sup = bool(rng.random() < 0.5)

        feats, _ = build_feature_dict(
            item_code,
            cement_kg_net=c_net,
            sand_m3_net=s_net,
            gravel_m3_net=g_net,
            cement_price_ton=c_p,
            sand_price_m3=s_p,
            gravel_price_m3=g_p,
            wood_price_m3=w_p,
            rebar_price_ton=r_p,
            rebar_gross_kg_m3=rb_kg,
            fw_ratio=fw_r,
            is_ready_mix=is_rm,
            rm_fee_per_m3=rm_fee,
            mob_fee_per_m3=mob_fee_m3,
            w_skilled=w_sk,
            w_semi=w_se,
            w_unskilled=w_un,
            sup_daily_full=sup_daily,
            num_crews=num_crews,
            include_rebar_in_sup=inc_rb_sup,
            sup_load_ratio=sup_load,
            fw_reuse=fw_reuse,
            fw_prod_m2_day=fw_prod,
            pour_prod_m3_day=pour_prod,
            equip_daily_rate=eq_rate,
        )
        feats["Direct_Unit_Price_IQD"] = calculate_direct_unit_rate(item_code, feats)["direct_unit"]
        rows.append(feats)

    cols = ITEM_FEATURES[item_code] + ["Direct_Unit_Price_IQD"]
    return pd.DataFrame(rows)[cols]


if __name__ == "__main__":
    gov_df = pd.DataFrame(GOVERNORATES_DATA)
    gov_path = BASE_DIR / "iraq_governorates_factors.csv"
    gov_df.to_csv(gov_path, index=False, encoding="utf-8-sig")

    df1 = generate_dataset(1, n_samples=6000, seed=2026)
    df1.to_csv(BASE_DIR / "iraq_blinding_data.csv", index=False, encoding="utf-8-sig")

    df2 = generate_dataset(2, n_samples=6000, seed=2026)
    df2.to_csv(BASE_DIR / "iraq_columns_data.csv", index=False, encoding="utf-8-sig")

    print(f"[OK] {MODEL_VERSION}")
    print(f" - Governorates saved: {len(gov_df)} -> {gov_path.name} (15 official + 3 estimated KRG)")
    print(f" - Item 1 (Blinding):  {len(df1)} rows x {len(ITEM_FEATURES[1])} features -> iraq_blinding_data.csv")
    print(f" - Item 2 (Columns):   {len(df2)} rows x {len(ITEM_FEATURES[2])} features -> iraq_columns_data.csv")
