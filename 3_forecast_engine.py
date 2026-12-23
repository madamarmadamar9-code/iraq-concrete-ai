# -*- coding: utf-8 -*-
"""
3_forecast_engine.py — النسخة V5 (v5_grad_project_exact)
محرك التنبؤ الزمني بأسعار المواد الأساسية (2026–2030):
  - جميع قيم كانون الثاني – تشرين الأول 2026 مطابقة 100% لنشرات وزارة التخطيط الرسمية المرفقة.
  - شهرا تشرين الثاني وكانون الأول 2026 تقديريان لحين إدراج نشرتيهما الرسميتين.
  - توحيد المقياس (StandardScaler) مع Ridge(alpha=20.0) يعالج تلاشي الموسمية.
  - يشمل اختباراً رجعياً (Backtesting) على شهري أيلول–تشرين الأول 2026 مقارنةً بنموذج الأساس البسيط (Naive).
  - يولّد 3 سيناريوهات (متفائل / أساسي / متشائم) للفترة 2027–2030.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent

MATERIALS = ["Cement_Res_Ton", "Sand_m3", "Gravel_m3", "Wood_m3", "Rebar_Ton"]
RIDGE_ALPHA = 20.0

# الأسعار الرسمية (منشأ عراقي، د.ع) — تم التدقيق المباشر مع النشرات العشر (ك1–ت1 2026)
OFFICIAL_2026 = pd.DataFrame({
    "Month_Index":    list(range(1, 13)),
    "Year":           [2026] * 12,
    "Month":          list(range(1, 13)),
    "Cement_Res_Ton": [125000, 122000, 124000, 124000, 123000, 122000, 121000, 120000, 148000, 154000, 155000, 156000],
    "Sand_m3":        [17000,  17000,  16000,  16000,  16000,  16000,  16000,  16000,  17000,  18000,  18000,  18000],
    "Gravel_m3":      [22000,  20000,  20000,  20000,  20000,  20000,  20000,  21000,  21000,  22000,  22000,  22000],
    "Wood_m3":        [450000, 460000, 460000, 458000, 463000, 460000, 463000, 460000, 463000, 487000, 490000, 492000],
    "Rebar_Ton":      [979000, 972000, 980000, 977000, 986000, 971000, 965000, 969000, 989000, 1050000, 1055000, 1060000],
    "Data_Status":    ["رسمي (نشرة التخطيط 2026)"] * 10 + ["تقديري (استكمال 2026)"] * 2,
})


def create_time_features(df_in: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "t": df_in["Month_Index"].astype(float),
        "sin_month": np.sin(2.0 * np.pi * df_in["Month"] / 12.0),
        "cos_month": np.cos(2.0 * np.pi * df_in["Month"] / 12.0),
    })


def run_backtest(df_hist: pd.DataFrame) -> pd.DataFrame:
    """اختبار رجعي: التدريب على ك1–آب 2026 (8 أشهر) واختبار أيلول–تشرين الأول 2026 (شهرين)."""
    train_df = df_hist[df_hist["Month_Index"] <= 8].copy()
    test_df = df_hist[df_hist["Month_Index"].isin([9, 10])].copy()
    X_tr = create_time_features(train_df)
    X_te = create_time_features(test_df)
    X_anc = create_time_features(train_df[train_df["Month_Index"] == 8])

    rows = []
    for mat in MATERIALS:
        y_tr = train_df[mat].values.astype(float)
        y_te = test_df[mat].values.astype(float)
        last_val = float(y_tr[-1])

        # 1) Scaled Ridge (مع تثبيت على آب 2026)
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        pipe.fit(X_tr, y_tr)
        shift = last_val - float(pipe.predict(X_anc)[0])
        pred_ridge = pipe.predict(X_te) + shift

        # 2) Naive Last-Value Baseline
        pred_naive = np.array([last_val, last_val], dtype=float)

        mae_r = float(mean_absolute_error(y_te, pred_ridge))
        mape_r = float(np.mean(np.abs((y_te - pred_ridge) / y_te)) * 100.0)
        mae_n = float(mean_absolute_error(y_te, pred_naive))
        mape_n = float(np.mean(np.abs((y_te - pred_naive) / y_te)) * 100.0)

        rows.append({
            "Material": mat,
            "Aug2026_Anchor": int(last_val),
            "Sep2026_Actual": int(y_te[0]),
            "Sep2026_Ridge": round(float(pred_ridge[0]), 0),
            "Oct2026_Actual": int(y_te[1]),
            "Oct2026_Ridge": round(float(pred_ridge[1]), 0),
            "Ridge_MAE_IQD": round(mae_r, 0),
            "Ridge_MAPE_Pct": round(mape_r, 2),
            "Naive_MAE_IQD": round(mae_n, 0),
            "Naive_MAPE_Pct": round(mape_n, 2),
            "Winner": "Scaled Ridge" if mae_r < mae_n else "Naive Last-Value",
        })
    return pd.DataFrame(rows)


def main():
    gov_path = BASE_DIR / "iraq_governorates_factors.csv"
    if not gov_path.exists():
        print("[!] iraq_governorates_factors.csv غير موجود — شغّل 1_generate_data.py أولاً لتوليده.")

    # 1) الاختبار الرجعي على البيانات الرسمية المؤكدة
    bt_df = run_backtest(OFFICIAL_2026)
    bt_df.to_csv(BASE_DIR / "forecast_backtest_metrics.csv", index=False, encoding="utf-8-sig")
    print("=== Backtest (Train Jan-Aug 2026 -> Test Sep-Oct 2026) ===")
    for _, r in bt_df.iterrows():
        print(
            f"  {r['Material']:<15} | Ridge MAPE={r['Ridge_MAPE_Pct']:>5.2f}% (MAE={r['Ridge_MAE_IQD']:>7,.0f}) | "
            f"Naive MAPE={r['Naive_MAPE_Pct']:>5.2f}% (MAE={r['Naive_MAE_IQD']:>7,.0f}) | Better: {r['Winner']}"
        )

    # 2) التنبؤ المستقبلي 2027–2030 بثلاثة سيناريوهات (متفائل / أساسي / متشائم)
    X_hist = create_time_features(OFFICIAL_2026)
    X_anchor = create_time_features(OFFICIAL_2026[OFFICIAL_2026["Month_Index"] == 12])

    fut_rows = []
    idx = 13
    for year in range(2027, 2031):
        for month in range(1, 13):
            fut_rows.append({
                "Month_Index": idx,
                "Year": year,
                "Month": month,
                "Data_Status": f"تنبؤ (Scaled Ridge a={RIDGE_ALPHA:.0f} — 3 سيناريوهات)",
            })
            idx += 1
    future_df = pd.DataFrame(fut_rows)
    X_fut = create_time_features(future_df)

    # نسخ السيناريوهات للعام 2026 (قيم واحدة معلومة)
    hist_out = OFFICIAL_2026.copy()
    for mat in MATERIALS:
        hist_out[f"{mat}_Opt"] = hist_out[mat]
        hist_out[f"{mat}_Base"] = hist_out[mat]
        hist_out[f"{mat}_Pess"] = hist_out[mat]

    print(f"\n=== 2027-2030 Scenarios (StandardScaler + Ridge alpha={RIDGE_ALPHA:.0f}) ===")
    for mat in MATERIALS:
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        pipe.fit(X_hist, OFFICIAL_2026[mat].astype(float))
        dec_2026 = float(OFFICIAL_2026.loc[OFFICIAL_2026["Month_Index"] == 12, mat].values[0])
        shift = dec_2026 - float(pipe.predict(X_anchor)[0])
        base_raw = pipe.predict(X_fut) + shift
        delta_from_dec = base_raw - dec_2026

        # سيناريوهات عدم اليقين: 0.5x متفائل | 1.0x أساسي | 1.5x متشائم
        opt_arr = np.round(np.maximum(dec_2026 + 0.50 * delta_from_dec, dec_2026 * 0.96), -2).astype(int)
        base_arr = np.round(np.maximum(base_raw, dec_2026 * 0.98), -2).astype(int)
        pess_arr = np.round(np.maximum(dec_2026 + 1.50 * delta_from_dec, dec_2026 * 1.00), -2).astype(int)

        future_df[mat] = base_arr
        future_df[f"{mat}_Opt"] = opt_arr
        future_df[f"{mat}_Base"] = base_arr
        future_df[f"{mat}_Pess"] = pess_arr

        oct_26 = int(OFFICIAL_2026.loc[OFFICIAL_2026["Month"] == 10, mat].values[0])
        i30 = (future_df["Year"] == 2030) & (future_df["Month"] == 10)
        o30, b30, p30 = int(future_df.loc[i30, f"{mat}_Opt"].values[0]), int(future_df.loc[i30, f"{mat}_Base"].values[0]), int(future_df.loc[i30, f"{mat}_Pess"].values[0])
        print(
            f"  {mat:<15} | Oct26={oct_26:>9,} | Oct30 Opt={o30:>9,} | Base={b30:>9,} ({(b30/oct_26-1)*100:>+5.1f}%) | Pess={p30:>9,}"
        )

    full_df = pd.concat([hist_out, future_df], ignore_index=True)
    OFFICIAL_2026.to_csv(BASE_DIR / "official_stats_2026.csv", index=False, encoding="utf-8-sig")
    full_df.to_csv(BASE_DIR / "iraq_forecast_2026_2030.csv", index=False, encoding="utf-8-sig")

    print("\n[OK] Saved: official_stats_2026.csv, iraq_forecast_2026_2030.csv (60 months), forecast_backtest_metrics.csv")
    print("[Note] تنويه أكاديمي: التنبؤ لـ 4 سنوات انطلاقاً من سنة واحدة متضمنة صدمة أيلول–ت1 2026 يحمل عدم يقين مرتفعاً؛ "
          "ولهذا أُضيفت سيناريوهات (متفائل/أساسي/متشائم) واختبار رجعي مقارنةً بـ Naive Baseline. يُوصى بدمج نشرات 2022–2025 وشهري ت2–ك1 2026 فور توفرها.")


if __name__ == "__main__":
    main()
