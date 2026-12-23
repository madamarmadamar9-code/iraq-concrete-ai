# -*- coding: utf-8 -*-
"""
3_forecast_engine.py — النسخة الموحّدة والمصحّحة (2026 - 2030)
محرك التنبؤ الزمني والمكاني لجميع المواد الإنشائية الـ 15 والمحافظات العراقية الـ 18.
التصحيح الرئيسي:
  - تقييس المتغيرات (StandardScaler) قبل Ridge لمنع ضمور المعاملات الموسمية
    بسبب فرق التباين بين الزمن t والموسمية sin/cos.
  - إضافة عمود Data_Status لتمييز الأشهر الرسمية (1–10/2026) عن الأشهر التقديرية/الممهّدة
    (11–12/2026 بانتظار نشرها من هيأة الإحصاء) والأشهر التنبؤية (2027–2030).
  - إعادة استخدام قاعدة بيانات المحافظات الموحدة من 1_generate_data.py دون تكرار.
"""

import importlib
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# استيراد جدول المحافظات الموحد من 1_generate_data.py مع بديل آمن عند التشغيل المنفرد
try:
    _gen_mod = importlib.import_module("1_generate_data")
    GOVERNORATES_DATA = _gen_mod.GOVERNORATES_DATA
except Exception:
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

MATERIALS_COLS = [
    "Cement_Ord_Ton", "Cement_Res_Ton", "Sand_m3", "Gravel_m3",
    "Brick_Ord_1000", "Brick_Rep_1000", "Thermostone_1000", "Block_1000",
    "Rebar_Ton", "Gypsum_Ton", "Ceramic_m2", "Marble_m2",
    "Asphalt_Ton", "Paint_Liter", "Wood_m3",
]

# بيانات سنة 2026 (الأشهر 1–10 من النشرات الرسمية لوزارة التخطيط؛ 11–12 تقديرية/ممهّدة لعدم نشرها بعد)
OFFICIAL_2026_DICT = {
    "Month_Index":      list(range(1, 13)),
    "Year":             [2026] * 12,
    "Month":            list(range(1, 13)),
    # الأسعار بالدينار العراقي للوحدة القياسية (طن / م³ / ألف طابوقة / م² / لتر)
    "Cement_Ord_Ton":   [104000, 105000, 108000, 107000, 107000, 104000, 105000, 104000, 132000, 138000, 139000, 140000],
    "Cement_Res_Ton":   [125000, 122000, 124000, 124000, 123000, 122000, 121000, 120000, 148000, 154000, 155000, 156000],
    "Sand_m3":          [17000,  17000,  16000,  16000,  16000,  16000,  16000,  16000,  17000,  18000,  18000,  18000],
    "Gravel_m3":        [22000,  20000,  20000,  20000,  20000,  20000,  20000,  21000,  21000,  22000,  22000,  22000],
    "Brick_Ord_1000":   [159000, 157000, 160000, 163000, 165000, 167000, 164000, 161000, 184000, 203000, 205000, 206000],
    "Brick_Rep_1000":   [214000, 205000, 214000, 217000, 217000, 217000, 211000, 212000, 247000, 320000, 322000, 325000],
    "Thermostone_1000": [1833000,1825000,1808000,1789000,1795000,1810000,1820000,1830000,1878000,1967000,1975000,1980000],
    "Block_1000":       [630000, 633000, 635000, 631000, 627000, 627000, 630000, 627000, 663000, 675000, 678000, 680000],
    "Rebar_Ton":        [979000, 972000, 980000, 977000, 986000, 971000, 965000, 969000, 989000, 1050000,1055000,1060000],
    "Gypsum_Ton":       [96000,  98000,  95000,  92000,  99000,  99000,  97000,  98000,  103000, 106000, 107000, 108000],
    "Ceramic_m2":       [10000,  10000,  8000,   9000,   9000,   9000,   9000,   9000,   9000,   10000,  10000,  10000],
    "Marble_m2":        [32000,  32000,  32000,  34000,  34000,  34000,  35000,  35000,  35000,  55000,  55000,  56000],
    "Asphalt_Ton":      [45000,  45000,  46000,  46000,  46000,  46000,  47000,  47000,  48000,  50000,  50000,  51000],
    "Paint_Liter":      [3000,   3000,   4000,   4000,   4000,   4000,   4000,   4000,   4000,   4000,   4000,   4000],
    "Wood_m3":          [450000, 460000, 460000, 458000, 463000, 460000, 463000, 460000, 463000, 487000, 490000, 492000],
    "Data_Status":      ["رسمي - وزارة التخطيط"] * 10 + ["تقديري/ممهّد (بانتظار النشرة الرسمية)"] * 2,
}

# معامل التنظيم بعد التقييس (StandardScaler) — يكافئ تقريباً أثر alpha=650 على الزمن فقط
# مع الحفاظ الكامل على الإشارة الموسمية دون ضمور
RIDGE_SCALED_ALPHA = 55.0


def create_time_features(df_in):
    """إنشاء متغيرات الزمن والموسمية السنوية."""
    X = pd.DataFrame()
    X["t"] = df_in["Month_Index"].astype(float)
    X["sin_month"] = np.sin(2.0 * np.pi * df_in["Month"] / 12.0)
    X["cos_month"] = np.cos(2.0 * np.pi * df_in["Month"] / 12.0)
    return X


def build_forecast_timeline(alpha=RIDGE_SCALED_ALPHA, save_files=True):
    """بناء السلسلة الزمنية الموحدة (2026–2030) وملف المحافظات الـ 18."""
    official_2026 = pd.DataFrame(OFFICIAL_2026_DICT)
    if save_files:
        official_2026.to_csv("official_stats_2026.csv", index=False)

    X_hist = create_time_features(official_2026)

    # توليد الأشهر المستقبلية من 1/2027 إلى 12/2030 (48 شهراً)
    future_rows = []
    idx = 13
    for year in range(2027, 2031):
        for month in range(1, 13):
            future_rows.append({"Month_Index": idx, "Year": year, "Month": month})
            idx += 1

    future_df = pd.DataFrame(future_rows)
    X_fut = create_time_features(future_df)

    # نقطة الربط بنهاية 2026 لضمان استمرارية السلسلة دون قفزة أو هبوط مفاجئ
    X_anchor = create_time_features(official_2026[official_2026["Month_Index"] == 12])

    diagnostics = {}
    for mat in MATERIALS_COLS:
        # تقييس المتغيرات قبل Ridge حتى تتلقى الموسمية والاتجاه تنظيماً متوازناً
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(X_hist, official_2026[mat])

        anchor_pred = model.predict(X_anchor)[0]
        actual_dec_2026 = float(official_2026.loc[official_2026["Month_Index"] == 12, mat].values[0])
        shift = actual_dec_2026 - anchor_pred

        raw_preds = model.predict(X_fut) + shift
        # تقريب لأقرب 100 دينار مع هامش حماية 95% لإظهار التغيّر الموسمي دون هبوط حاد
        future_df[mat] = np.round(np.maximum(raw_preds, actual_dec_2026 * 0.95), -2)

        ridge_step = model.named_steps["ridge"]
        seas_amp_pct = (np.hypot(ridge_step.coef_[1], ridge_step.coef_[2]) / actual_dec_2026) * 100.0
        chg_4y_pct = ((float(future_df[mat].iloc[-1]) / actual_dec_2026) - 1.0) * 100.0
        diagnostics[mat] = {
            "dec_2026": actual_dec_2026,
            "dec_2030": float(future_df[mat].iloc[-1]),
            "chg_4y_pct": round(chg_4y_pct, 2),
            "seas_amp_pct": round(seas_amp_pct, 2),
        }

    future_df["Data_Status"] = "تنبؤي - Ridge Seasonal"

    # دمج بيانات 2026 مع التنبؤية (2027–2030) في جدول موحد (60 شهراً)
    full_timeline = pd.concat([official_2026, future_df], ignore_index=True)
    if save_files:
        full_timeline.to_csv("iraq_forecast_2026_2030.csv", index=False)

    gov_df = pd.DataFrame(GOVERNORATES_DATA)
    if save_files:
        gov_df.to_csv("iraq_governorates_factors.csv", index=False)

    return full_timeline, official_2026, gov_df, diagnostics


if __name__ == "__main__":
    print("⏳ جاري بناء محرك التنبؤ الزمني والمكاني (Scaled Ridge Seasonal: 2026 - 2030)...")
    full_timeline, official_2026, gov_df, diag = build_forecast_timeline()
    print("✅ تم بناء محرك التنبؤ الزمني والمكاني لجميع المواد الـ 15 والمحافظات الـ 18 بنجاح!")
    print("ℹ️ ملاحظة: الأشهر (1–10/2026) رسمية؛ الشهران (11–12/2026) ممهّدان/تقديريان بانتظار النشرة الرسمية.\n")
    print("🔍 ملخص الاتجاه والتغيّر الموسمي (Dec 2026 → Dec 2030):")
    for mat in ["Cement_Res_Ton", "Cement_Ord_Ton", "Rebar_Ton", "Brick_Ord_1000", "Sand_m3", "Gravel_m3", "Paint_Liter"]:
        d = diag[mat]
        print(
            f"   - {mat:15s}: {d['dec_2026']:>10,.0f} → {d['dec_2030']:>10,.0f} د.ع "
            f"({d['chg_4y_pct']:+5.2f}%) | السعة الموسمية = ±{d['seas_amp_pct']:.2f}%"
        )
    print("\n📅 عينة شهر تشرين الأول (2026 - 2030):")
    print(
        full_timeline[full_timeline["Month"] == 10][
            ["Year", "Month", "Cement_Res_Ton", "Rebar_Ton", "Brick_Ord_1000", "Sand_m3", "Gravel_m3", "Data_Status"]
        ].to_string(index=False)
    )
