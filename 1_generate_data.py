# -*- coding: utf-8 -*-
"""
1_generate_data.py — النسخة الموحّدة والمصحّحة (v3_exact_standard)
المصدر الموحد لقاعدة بيانات المحافظات الـ 18، أسماء الفقرات الإنشائية الـ 19،
معادلات الدليل القياسي العراقي لتحليل الأسعار، وتوليد بيانات التدريب الكاملة.
"""

import pandas as pd
import numpy as np

MODEL_VERSION = "v3_exact_standard"
SAMPLES_PER_ITEM = 1000  # 1000 حالة لكل فقرة × 19 فقرة = 19,000 سجل تدريبي شامل

# ==============================================================================
# 1. قاعدة بيانات المحافظات العراقية الـ 18 (الأجور الرسمية + معامل النقل)
# ==============================================================================
GOVERNORATES_DATA = [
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

# قائمة الميزات الـ 20 المطابقة تماماً لتطبيق 4_app.py (v3_exact_standard)
FEATURE_COLUMNS = [
    "Item_Code",
    "Formwork_Ratio",
    "Cement_Ord_Ton",
    "Cement_Res_Ton",
    "Sand_Price_m3",
    "Gravel_Price_m3",
    "Brick_Price_1000",
    "Rebar_Price_Ton",
    "Asphalt_Price_Ton",
    "Gypsum_Price_Ton",
    "Ceramic_Price_m2",
    "Paint_Price_Liter",
    "Wood_Price_m3",
    "Skilled_Worker_Wage",
    "Semi_Skilled_Wage",
    "Unskilled_Worker_Wage",
    "Engineer_Wage",
    "Admin_Wage",
    "Guard_Wage",
    "Profit_Margin",
]

# الفقرات الـ 11 الأساسية المطابقة للنظام + الفقرات الفرعية (12–19) لتغطية كافة خيارات 4_app.py
ITEM_NAMES = {
    1:  "الأسس - خرسانة غير مسلحة (1-1) [1:3:6] (م³)",
    2:  "الأسس المسلحة [1:2:4] (م³)",
    3:  "الأعمدة الخرسانية المسلحة [1:1.5:3] (م³)",
    4:  "السقوف الخرسانية المسلحة [1:1.5:3] (م³)",
    5:  "الجسور الخرسانية المسلحة [1:1.5:3] (م³)",
    6:  "أعمال البناء بالطابوق [سمك ≥ 20 سم] (م³)",
    7:  "أعمال حديد التسليح (طن)",
    8:  "أعمال الطرق والتبليط الأسفلتي سمك 10 سم (م²)",
    9:  "أعمال البياض بالجص والبورك (م²)",
    10: "أعمال الأرضيات والسيراميك والكاشي (م²)",
    11: "الأعمال الترابية والدفن بالسبيس مع الحدل (م³)",
    12: "أعمال البناء بالطابوق [سمك < 20 سم] (م²)",
    13: "أعمال البناء بالبلوك الإسمنتي [سمك ≥ 20 سم] (م³)",
    14: "أعمال البناء بالبلوك الإسمنتي [سمك < 20 سم] (م²)",
    15: "أعمال البناء بالثرمستون [سمك ≥ 20 سم] (م³)",
    16: "أعمال البناء بالثرمستون [سمك < 20 سم] (م²)",
    17: "أعمال اللبخ الجداري بالسمنت والرمل (م²)",
    18: "أعمال الصبغ بالبنتلايت / الزيتي [وجهين] (م²)",
    19: "أعمال الحفريات الترابية للأسس مع التعديل (م³)",
}


def compute_item_unit_direct_cost(
    item_code,
    fw_r,
    cement_ord_ton,
    cement_res_ton,
    sand_m3,
    gravel_m3,
    brick_1000,
    rebar_ton,
    asphalt_ton,
    gypsum_ton,
    ceramic_m2,
    paint_liter,
    wood_m3,
    skilled_wage,
    semi_skilled_wage,
    unskilled_wage,
    engineer_wage,
    admin_wage,
    guard_wage,
):
    """
    حساب الكلفة المباشرة للوحدة القياسية (مواد + آليات + عمال + كادر إشرافي وإداري وحراسة)
    مطابقة حرفياً لمعادلات الدليل القياسي داخل تطبيق 4_app.py.
    """
    sup_day = engineer_wage + admin_wage + guard_wage

    if item_code == 1:
        # الأسس - خرسانة غير مسلحة [1:3:6] (دينار / م³)
        # سمنت: 200×1.05=210 كغم | رمل: 0.45×1.08=0.486 م³ | حصى: 0.90×1.08=0.972 م³
        return (
            (0.210 * cement_res_ton)
            + (0.486 * sand_m3)
            + (0.972 * gravel_m3)
            + ((fw_r * 0.025 / 12.0) * wood_m3)
            + ((fw_r / 10.0 + 1.0 / 160.0) * 65000.0)
            + (fw_r / 10.0) * (skilled_wage + 2.0 * unskilled_wage)
            + (1.0 / 160.0) * (skilled_wage + semi_skilled_wage + 5.0 * unskilled_wage)
            + (fw_r / 10.0 + 1.0 / 160.0) * sup_day
        )

    if item_code == 2:
        # الأسس المسلحة [1:2:4] (دينار / م³)
        # سمنت: 300×1.05=315 كغم | رمل: 0.42×1.08=0.4536 م³ | حصى: 0.84×1.08=0.9072 م³
        return (
            (0.315 * cement_res_ton)
            + (0.4536 * sand_m3)
            + (0.9072 * gravel_m3)
            + ((fw_r * 0.025 / 12.0) * wood_m3)
            + ((fw_r / 10.0 + 1.0 / 160.0) * 65000.0)
            + (fw_r / 10.0) * (skilled_wage + 2.0 * unskilled_wage)
            + (1.0 / 160.0) * (skilled_wage + semi_skilled_wage + 5.0 * unskilled_wage)
            + (fw_r / 10.0 + 1.0 / 160.0) * sup_day
        )

    if item_code == 3:
        # الأعمدة الخرسانية المسلحة [1:1.5:3] (دينار / م³)
        # سمنت: 400×1.05=420 كغم | رمل: 0.41×1.08=0.4428 م³ | حصى: 0.82×1.08=0.8856 م³
        return (
            (0.420 * cement_res_ton)
            + (0.4428 * sand_m3)
            + (0.8856 * gravel_m3)
            + ((fw_r * 0.025 / 10.0) * wood_m3)
            + ((fw_r / 12.0 + 1.0 / 160.0) * 65000.0)
            + (fw_r / 12.0) * (skilled_wage + 2.0 * unskilled_wage)
            + (1.0 / 160.0) * (skilled_wage + semi_skilled_wage + 5.0 * unskilled_wage)
            + (fw_r / 12.0 + 1.0 / 160.0) * sup_day
        )

    if item_code == 4:
        # السقوف الخرسانية المسلحة [1:1.5:3] (دينار / م³)
        return (
            (0.420 * cement_res_ton)
            + (0.4428 * sand_m3)
            + (0.8856 * gravel_m3)
            + ((fw_r * 0.025 / 10.0) * wood_m3)
            + ((fw_r / 10.0 + 1.0 / 160.0) * 65000.0)
            + (fw_r / 10.0) * (skilled_wage + 1.0 * unskilled_wage)
            + (1.0 / 160.0) * (skilled_wage + semi_skilled_wage + 5.0 * unskilled_wage)
            + (fw_r / 10.0 + 1.0 / 160.0) * sup_day
        )

    if item_code == 5:
        # الجسور الخرسانية المسلحة [1:1.5:3] (دينار / م³)
        return (
            (0.420 * cement_res_ton)
            + (0.4428 * sand_m3)
            + (0.8856 * gravel_m3)
            + ((fw_r * 0.025 / 10.0) * wood_m3)
            + ((fw_r / 7.0 + 1.0 / 160.0) * 65000.0)
            + (fw_r / 7.0) * (skilled_wage + 2.0 * unskilled_wage)
            + (1.0 / 160.0) * (skilled_wage + semi_skilled_wage + 5.0 * unskilled_wage)
            + (fw_r / 7.0 + 1.0 / 160.0) * sup_day
        )

    if item_code == 6:
        # أعمال البناء بالطابوق [سمك ≥ 20 سم] (دينار / م³)
        # 441 × 1.05 = 463.05 طابوقة | سمنت 0.0945×1.05=0.099225 طن | رمل 0.248×1.08=0.26784 م³
        return (
            (0.46305 * brick_1000)
            + (0.099225 * cement_ord_ton)
            + (0.26784 * sand_m3)
            + (15000.0 / 3.5)
            + (skilled_wage + 5.0 * unskilled_wage + sup_day) / 3.5
        )

    if item_code == 7:
        # أعمال حديد التسليح (دينار / طن)
        # 1.05 طن حديد + (1.05 × 11 كغم سيم تربيط × 2000 د.ع = 23,100 د.ع)
        return (
            (1.05 * rebar_ton)
            + 23100.0
            + (skilled_wage + 4.0 * unskilled_wage + sup_day) / 0.5
        )

    if item_code == 8:
        # أعمال الطرق والتبليط الأسفلتي سمك 10 سم (دينار / م²)
        # 0.10 × 2.35 × 1.03 = 0.24205 طن/م² + آليات الفرش والحدل
        return (
            (0.24205 * asphalt_ton)
            + (180000.0 / 200.0)
            + (2.0 * skilled_wage + 4.0 * unskilled_wage + sup_day) / 200.0
        )

    if item_code == 9:
        # أعمال البياض بالجص والبورك (دينار / م²)
        # 0.025 × 1.08 = 0.027 طن/م² + سقالات 12000/18
        return (
            (0.027 * gypsum_ton)
            + (12000.0 / 18.0)
            + (skilled_wage + 2.0 * unskilled_wage + sup_day) / 18.0
        )

    if item_code == 10:
        # أعمال الأرضيات والسيراميك والكاشي (دينار / م²)
        # سيراميك 1.08 م² | سمنت 0.018×1.05=0.0189 طن | رمل 0.060×1.08=0.0648 م³
        return (
            (1.08 * ceramic_m2)
            + (0.0189 * cement_ord_ton)
            + (0.0648 * sand_m3)
            + (10000.0 / 12.0)
            + (skilled_wage + 3.0 * unskilled_wage + sup_day) / 12.0
        )

    if item_code == 11:
        # الأعمال الترابية والدفن بالسبيس مع الحدل (دينار / م³)
        # معامل حدل 1.20 + إنتاجية 160 م³/يوم
        return (
            (1.20 * (sand_m3 * 0.70))
            + (75000.0 / 160.0)
            + (3.0 * unskilled_wage + sup_day) / 160.0
        )

    if item_code == 12:
        # أعمال البناء بالطابوق [سمك < 20 سم] (دينار / م²)
        return (
            (0.05775 * brick_1000)
            + (0.0126 * cement_ord_ton)
            + (0.03402 * sand_m3)
            + (15000.0 / 15.0)
            + (skilled_wage + 3.0 * unskilled_wage + sup_day) / 15.0
        )

    if item_code == 13:
        # أعمال البناء بالبلوك الإسمنتي [سمك ≥ 20 سم] (دينار / م³)
        return (
            (0.065625 * brick_1000)
            + (0.06825 * cement_ord_ton)
            + (0.1944 * sand_m3)
            + (15000.0 / 4.5)
            + (skilled_wage + 4.0 * unskilled_wage + sup_day) / 4.5
        )

    if item_code == 14:
        # أعمال البناء بالبلوك الإسمنتي [سمك < 20 سم] (دينار / م²)
        return (
            (0.013125 * brick_1000)
            + (0.0105 * cement_ord_ton)
            + (0.03024 * sand_m3)
            + (15000.0 / 16.0)
            + (skilled_wage + 2.0 * unskilled_wage + sup_day) / 16.0
        )

    if item_code == 15:
        # أعمال البناء بالثرمستون [سمك ≥ 20 سم] (دينار / م³)
        return (
            (0.0437535 * brick_1000)
            + (0.04725 * cement_ord_ton)
            + (0.1296 * sand_m3)
            + (15000.0 / 4.5)
            + (skilled_wage + 3.0 * unskilled_wage + sup_day) / 4.5
        )

    if item_code == 16:
        # أعمال البناء بالثرمستون [سمك < 20 سم] (دينار / م²)
        return (
            (0.0087465 * brick_1000)
            + (0.0084 * cement_ord_ton)
            + (0.0216 * sand_m3)
            + (15000.0 / 18.0)
            + (skilled_wage + 2.0 * unskilled_wage + sup_day) / 18.0
        )

    if item_code == 17:
        # أعمال اللبخ الجداري بالسمنت والرمل (دينار / م²)
        return (
            (0.00945 * cement_ord_ton)
            + (0.027 * sand_m3)
            + (12000.0 / 20.0)
            + (skilled_wage + 2.0 * unskilled_wage + sup_day) / 20.0
        )

    if item_code == 18:
        # أعمال الصبغ بالبنتلايت / الزيتي [وجهين قياسياً] (دينار / م²)
        return (
            (0.273 * paint_liter)
            + (10000.0 / 40.0)
            + (skilled_wage + 1.0 * unskilled_wage + sup_day) / 40.0
        )

    if item_code == 19:
        # أعمال الحفريات الترابية للأسس مع التعديل (دينار / م³)
        return (
            (120000.0 / 40.0)
            + (skilled_wage + 3.0 * unskilled_wage + sup_day) / 40.0
        )

    raise ValueError(f"رمز الفقرة غير معروف: {item_code}")


def generate_datasets(samples_per_item=SAMPLES_PER_ITEM, seed=42, add_noise=True, save_files=True):
    """توليد قاعدة بيانات المحافظات الـ 18 وقاعدة البيانات التدريبية الشاملة (19 فقرة × 20 ميزة)."""
    np.random.seed(seed)

    gov_df = pd.DataFrame(GOVERNORATES_DATA)
    if save_files:
        gov_df.to_csv("iraq_governorates_factors.csv", index=False)

    all_records = []
    for item_code in sorted(ITEM_NAMES.keys()):
        # نطاق أسعار المواد الإنشائية (يغطي نشرة 2026 والتنبؤ حتى 2030 ومعاملات المنشأ)
        cement_ord_ton = np.random.uniform(100000, 195000, samples_per_item)
        cement_res_ton = np.random.uniform(118000, 245000, samples_per_item)
        sand_m3        = np.random.uniform(15000, 26000, samples_per_item)
        gravel_m3      = np.random.uniform(19000, 30000, samples_per_item)

        # نطاق سعر وحدة البناء يتكيّف مع النوع (طابوق / بلوك / ثرمستون)
        if item_code in (13, 14):
            brick_1000 = np.random.uniform(550000, 850000, samples_per_item)
        elif item_code in (15, 16):
            brick_1000 = np.random.uniform(1650000, 2450000, samples_per_item)
        else:
            brick_1000 = np.random.uniform(155000, 380000, samples_per_item)

        rebar_ton   = np.random.uniform(950000, 1320000, samples_per_item)
        asphalt_ton = np.random.uniform(44000, 66000, samples_per_item)
        gypsum_ton  = np.random.uniform(90000, 138000, samples_per_item)
        ceramic_m2  = np.random.uniform(8000, 17000, samples_per_item)
        paint_liter = np.random.uniform(3000, 7000, samples_per_item)
        wood_m3     = np.random.uniform(440000, 680000, samples_per_item)

        # أجور العمالة والكادر الإشرافي حسب المحافظات الـ 18 مع التضخم حتى 2030 (دينار/يوم)
        skilled_wage      = np.random.uniform(40000, 90000, samples_per_item)
        semi_skilled_wage = np.random.uniform(30000, 48000, samples_per_item)
        unskilled_wage    = np.random.uniform(20000, 32000, samples_per_item)
        engineer_wage     = np.random.uniform(38000, 95000, samples_per_item)
        admin_wage        = np.random.uniform(18000, 36000, samples_per_item)
        guard_wage        = np.random.uniform(0, 25000, samples_per_item)

        # نسبة القالب للفقرات الخرسانية (م² قالب / م³ خرسانة)
        if item_code in (1, 2):
            fw_r = np.random.uniform(1.5, 4.5, samples_per_item)
        elif item_code == 3:
            fw_r = np.random.uniform(4.5, 14.0, samples_per_item)
        elif item_code == 4:
            fw_r = np.random.uniform(5.0, 11.5, samples_per_item)
        elif item_code == 5:
            fw_r = np.random.uniform(7.0, 14.5, samples_per_item)
        else:
            fw_r = np.zeros(samples_per_item)

        # نسبة التحميلات الإدارية والأرباح حسب الدليل القياسي (20% - 25%)
        profit_margin = np.random.uniform(0.20, 0.25, samples_per_item)

        direct_cost = compute_item_unit_direct_cost(
            item_code=item_code,
            fw_r=fw_r,
            cement_ord_ton=cement_ord_ton,
            cement_res_ton=cement_res_ton,
            sand_m3=sand_m3,
            gravel_m3=gravel_m3,
            brick_1000=brick_1000,
            rebar_ton=rebar_ton,
            asphalt_ton=asphalt_ton,
            gypsum_ton=gypsum_ton,
            ceramic_m2=ceramic_m2,
            paint_liter=paint_liter,
            wood_m3=wood_m3,
            skilled_wage=skilled_wage,
            semi_skilled_wage=semi_skilled_wage,
            unskilled_wage=unskilled_wage,
            engineer_wage=engineer_wage,
            admin_wage=admin_wage,
            guard_wage=guard_wage,
        )

        final_unit_price = direct_cost * (1.0 + profit_margin)

        # تباين سوقي طفيف (0.3%) لمحاكاة البيانات الواقعية
        if add_noise:
            final_unit_price = final_unit_price * np.random.uniform(0.997, 1.003, samples_per_item)

        df_item = pd.DataFrame({
            "Item_Code":             item_code,
            "Formwork_Ratio":        np.round(fw_r, 3),
            "Cement_Ord_Ton":        np.round(cement_ord_ton, 0),
            "Cement_Res_Ton":        np.round(cement_res_ton, 0),
            "Sand_Price_m3":         np.round(sand_m3, 0),
            "Gravel_Price_m3":       np.round(gravel_m3, 0),
            "Brick_Price_1000":      np.round(brick_1000, 0),
            "Rebar_Price_Ton":       np.round(rebar_ton, 0),
            "Asphalt_Price_Ton":     np.round(asphalt_ton, 0),
            "Gypsum_Price_Ton":      np.round(gypsum_ton, 0),
            "Ceramic_Price_m2":      np.round(ceramic_m2, 0),
            "Paint_Price_Liter":     np.round(paint_liter, 0),
            "Wood_Price_m3":         np.round(wood_m3, 0),
            "Skilled_Worker_Wage":   np.round(skilled_wage, 0),
            "Semi_Skilled_Wage":     np.round(semi_skilled_wage, 0),
            "Unskilled_Worker_Wage": np.round(unskilled_wage, 0),
            "Engineer_Wage":         np.round(engineer_wage, 0),
            "Admin_Wage":            np.round(admin_wage, 0),
            "Guard_Wage":            np.round(guard_wage, 0),
            "Profit_Margin":         np.round(profit_margin, 3),
            "Final_Unit_Price_IQD":  np.round(final_unit_price, 0),
        })
        all_records.append(df_item)

    full_df = pd.concat(all_records, ignore_index=True)
    if save_files:
        full_df.to_csv("iraq_concrete_data.csv", index=False)

    return full_df, gov_df


if __name__ == "__main__":
    full_df, gov_df = generate_datasets()
    print("✅ تم توليد قاعدة البيانات القياسية الشاملة بنجاح!")
    print(f"🔖 إصدار المخطط: {MODEL_VERSION}")
    print(f"📊 إجمالي السجلات: {len(full_df):,} سجل ({len(ITEM_NAMES)} فقرة × {SAMPLES_PER_ITEM} عيّنة، و{len(FEATURE_COLUMNS)} مدخلاً)")
    print(f"🏛️ عدد المحافظات المحفوظة: {len(gov_df)} محافظة في iraq_governorates_factors.csv")
    print(full_df.head())
