# -*- coding: utf-8 -*-
"""
2_train_ai.py — النسخة V5 (v5_grad_project_exact)
تدريب ومقارنة النماذج البديلة (Surrogate Models) لفقرتي صب النظافة والأعمدة:
  - RandomForestRegressor
  - XGBRegressor (أو HistGradientBoostingRegressor تلقائياً إذا لم تتوفر مكتبة xgboost)
  - PolyRidge_Deg2 (StandardScaler + PolynomialFeatures(2) + Ridge)

يُخرج تقييماً أكاديمياً كاملاً:
  1) Hold-out (80/20): R2, RMSE, MAE, MAPE
  2) 5-Fold Cross-Validation: CV R2 (mean ± std), CV MAE (mean ± std)
  3) اختبار إجهاد التضخم لعام 2035 (خارج نطاق أسعار التدريب)
"""

import importlib.util
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent


def load_generator_module():
    for fname in ("1_generate_data.py", "1_generate_data_v5.py"):
        path = BASE_DIR / fname
        if path.exists():
            spec = importlib.util.spec_from_file_location("gen_mod_v5", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("لم يُعثر على ملف 1_generate_data.py أو 1_generate_data_v5.py في نفس المجلد.")


def build_candidates(seed: int = 42):
    boost_name = "XGBoost" if HAS_XGB else "HistGradientBoosting"
    boost_model = (
        XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.9, colsample_bytree=0.9, random_state=seed, n_jobs=-1,
        )
        if HAS_XGB
        else HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.05, max_depth=6, random_state=seed
        )
    )
    return {
        "RandomForest": RandomForestRegressor(n_estimators=80, max_depth=16, random_state=seed, n_jobs=-1),
        boost_name: boost_model,
        "PolyRidge_Deg2": make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            Ridge(alpha=1e-6),
        ),
    }


def make_stress_case(gen, item_code: int) -> tuple:
    """حالة اختبار تضخم حاد خارج نطاق التدريب (سيناريو 2035)."""
    if item_code == 1:
        feats, _ = gen.build_feature_dict(
            1,
            cement_kg_net=222.0, sand_m3_net=0.46, gravel_m3_net=0.92,
            cement_price_ton=480000.0, sand_price_m3=55000.0, gravel_price_m3=65000.0,
            wood_price_m3=1350000.0, fw_ratio=2.35, is_ready_mix=0,
            w_skilled=140000.0, w_semi=75000.0, w_unskilled=60000.0,
            sup_daily_full=310000.0, num_crews=1, sup_load_ratio=1.0,
        )
    else:
        feats, _ = gen.build_feature_dict(
            2,
            cement_kg_net=400.0, sand_m3_net=0.41, gravel_m3_net=0.82,
            cement_price_ton=480000.0, sand_price_m3=55000.0, gravel_price_m3=65000.0,
            wood_price_m3=1350000.0, rebar_price_ton=2350000.0, rebar_gross_kg_m3=157.0,
            fw_ratio=7.50, is_ready_mix=0,
            w_skilled=140000.0, w_semi=75000.0, w_unskilled=60000.0,
            sup_daily_full=310000.0, num_crews=1, include_rebar_in_sup=True, sup_load_ratio=1.0,
        )
    exact_val = gen.calculate_direct_unit_rate(item_code, feats)["direct_unit"]
    df_row = pd.DataFrame([feats])[gen.ITEM_FEATURES[item_code]]
    return df_row, float(exact_val)


def main():
    gen = load_generator_module()
    datasets = {
        1: BASE_DIR / "iraq_blinding_data.csv",
        2: BASE_DIR / "iraq_columns_data.csv",
    }

    models, model_names, metrics_all, stress_all = {}, {}, {}, {}
    summary_rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print(f"=== Training Pipeline: {gen.MODEL_VERSION} (XGBoost available: {HAS_XGB}) ===")

    for ic, csv_path in datasets.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"الملف غير موجود: {csv_path.name} — شغّل 1_generate_data.py أولاً.")

        df = pd.read_csv(csv_path)
        feats = gen.ITEM_FEATURES[ic]
        X = df[feats]
        y = df["Direct_Unit_Price_IQD"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)

        stress_X, stress_exact = make_stress_case(gen, ic)
        stress_all[ic] = {"exact": stress_exact, "preds": {}}

        print(f"\n=== Item {ic}: {gen.ITEM_SPECS[ic]['name_en']} (N={len(df)}, features={len(feats)}) ===")
        results = {}
        best_name, best_model, best_mae = None, None, float("inf")

        for name, mdl in build_candidates().items():
            # 5-Fold Cross-Validation على كامل البيانات لإثبات الاستقرار الإحصائي
            cv_scores = cross_validate(
                mdl, X, y, cv=kf,
                scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
                n_jobs=-1,
            )
            cv_r2_mean = float(cv_scores["test_r2"].mean() * 100.0)
            cv_r2_std = float(cv_scores["test_r2"].std() * 100.0)
            cv_mae_mean = float(-cv_scores["test_mae"].mean())
            cv_mae_std = float(cv_scores["test_mae"].std())

            # تدريب على 80% واختبار على 20% (Hold-out)
            mdl.fit(X_tr, y_tr)
            preds = mdl.predict(X_te)
            r2 = float(r2_score(y_te, preds) * 100.0)
            mae = float(mean_absolute_error(y_te, preds))
            rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
            mape = float(np.mean(np.abs((y_te - preds) / y_te)) * 100.0)

            # اختبار التضخم المتطرف 2035 (خارج نطاق أسعار التدريب)
            stress_pred = float(mdl.predict(stress_X)[0])
            stress_err_pct = float((stress_pred - stress_exact) / stress_exact * 100.0)
            stress_all[ic]["preds"][name] = {
                "pred": stress_pred,
                "err_iqd": stress_pred - stress_exact,
                "err_pct": stress_err_pct,
            }

            results[name] = {
                "r2": r2, "mae": mae, "rmse": rmse, "mape": mape,
                "cv_r2_mean": cv_r2_mean, "cv_r2_std": cv_r2_std,
                "cv_mae_mean": cv_mae_mean, "cv_mae_std": cv_mae_std,
                "stress_exact": stress_exact, "stress_pred": stress_pred,
                "stress_err_pct": stress_err_pct,
            }
            summary_rows.append({
                "Item_Code": ic,
                "Item_Name": gen.ITEM_SPECS[ic]["name_ar"],
                "Model": name,
                "Holdout_R2_Pct": round(r2, 4),
                "Holdout_MAE_IQD": round(mae, 2),
                "Holdout_RMSE_IQD": round(rmse, 2),
                "Holdout_MAPE_Pct": round(mape, 4),
                "CV5_R2_Mean_Pct": round(cv_r2_mean, 4),
                "CV5_R2_Std_Pct": round(cv_r2_std, 4),
                "CV5_MAE_Mean_IQD": round(cv_mae_mean, 2),
                "CV5_MAE_Std_IQD": round(cv_mae_std, 2),
                "Stress2035_Exact_IQD": round(stress_exact, 0),
                "Stress2035_Pred_IQD": round(stress_pred, 0),
                "Stress2035_Err_Pct": round(stress_err_pct, 3),
            })

            print(
                f"  {name:<21} | R2={r2:>8.4f}% | MAE={mae:>9,.2f} | MAPE={mape:>6.4f}% | "
                f"CV5_MAE={cv_mae_mean:>9,.2f}±{cv_mae_std:,.1f} | "
                f"Stress2035={stress_pred:>9,.0f} vs {stress_exact:>9,.0f} ({stress_err_pct:>+6.2f}%)"
            )

            if mae < best_mae:
                best_mae = mae
                best_name = name
                best_model = mdl

        models[ic] = best_model
        model_names[ic] = best_name
        metrics_all[ic] = {
            "all": results,
            "best": results[best_name],
            "best_name": best_name,
            "stress": stress_all[ic],
        }
        print(f"  --> Selected Best: {best_name} (Hold-out MAE = {best_mae:,.2f} IQD/m3)")

    # حفظ النتائج في CSV لتضمينها مباشرة في فصل النتائج والمناقشة
    metrics_df = pd.DataFrame(summary_rows)
    metrics_df.to_csv(BASE_DIR / "model_comparison_metrics.csv", index=False, encoding="utf-8-sig")

    bundle = {
        "version": gen.MODEL_VERSION,
        "has_xgb": HAS_XGB,
        "models": models,
        "model_names": model_names,
        "features": gen.ITEM_FEATURES,
        "metrics": metrics_all,
        "stress": stress_all,
        "note_ar": (
            "ملاحظة أكاديمية: نظراً لتوليد البيانات من معادلة تسعير هندسية ثنائية الخطية بدون ضوضاء، "
            "فإن PolyRidge_Deg2 يعمل كنموذج بديل (Surrogate Model) يتعلم البنية الرياضية الدقيقة ويتمدد خارج النطاق. "
            "أما التقييم الميداني الحقيقي فيُحسب من عروض أسعار المقاولين داخل تبويب التحقق الميداني بالتطبيق."
        ),
    }
    out_path = BASE_DIR / "concrete_ai_model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n[OK] Saved: {out_path.name} & model_comparison_metrics.csv (version={gen.MODEL_VERSION})")


if __name__ == "__main__":
    main()
