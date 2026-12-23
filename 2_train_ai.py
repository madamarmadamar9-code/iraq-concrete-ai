# -*- coding: utf-8 -*-
"""
2_train_ai.py — النسخة الموحّدة والمصحّحة (v3_exact_standard)
تدريب ومقارنة Random Forest وXGBoost على بيانات الدليل القياسي العراقي (19 فقرة، 20 مدخلاً)
وحفظ حزمة concrete_ai_model.pkl المتوافقة مباشرةً مع 4_app.py مع مقاييس اختبار حقيقية.
"""

from datetime import datetime
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None
    HAS_XGBOOST = False

# استيراد الثوابت الموحدة من 1_generate_data.py إن وُجد في نفس المجلد
try:
    import importlib
    _gen_mod = importlib.import_module("1_generate_data")
    MODEL_VERSION = _gen_mod.MODEL_VERSION
    ITEM_NAMES = _gen_mod.ITEM_NAMES
    FEATURE_COLUMNS = _gen_mod.FEATURE_COLUMNS
    generate_datasets = _gen_mod.generate_datasets
except Exception:
    MODEL_VERSION = "v3_exact_standard"
    FEATURE_COLUMNS = None
    generate_datasets = None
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


def train_and_save_model(data_path="iraq_concrete_data.csv", output_path="concrete_ai_model.pkl"):
    # 1. قراءة قاعدة البيانات الهندسية (أو توليدها تلقائياً إن لم تكن موجودة)
    if not os.path.exists(data_path):
        if generate_datasets is None:
            raise FileNotFoundError(f"لم يُعثر على {data_path}. يرجى تشغيل 1_generate_data.py أولاً.")
        print(f"ℹ️ الملف {data_path} غير موجود؛ جاري توليده تلقائياً من 1_generate_data.py...")
        df, _ = generate_datasets()
    else:
        df = pd.read_csv(data_path)

    if FEATURE_COLUMNS is not None:
        missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"ملف {data_path} قديم وينقصه الأعمدة التالية: {missing_cols}. يرجى إعادة تشغيل 1_generate_data.py."
            )
        X = df[FEATURE_COLUMNS].copy()
    else:
        X = df.drop("Final_Unit_Price_IQD", axis=1).copy()

    y = df["Final_Unit_Price_IQD"].copy()
    n_items = int(df["Item_Code"].nunique())

    # تقسيم البيانات بشكل متوازن (Stratified) عبر جميع الفقرات: 80% للتدريب و20% للاختبار
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df["Item_Code"]
    )

    print(
        f"⏳ جاري تدريب نماذج الذكاء الاصطناعي على جميع فقرات الدليل القياسي العراقي "
        f"({n_items} فقرة | {len(X.columns)} مدخلاً | {len(df):,} سجل)...\n"
    )

    # 2. بناء وتدريب النموذج الأول: Random Forest
    rf_model = RandomForestRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_r2 = r2_score(y_test, rf_preds) * 100.0
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_preds)))
    rf_mape = float(np.mean(np.abs((y_test - rf_preds) / y_test)) * 100.0)

    print(
        f"📊 نتائج نموذج Random Forest -> الدقة الكلية (R²): {rf_r2:.3f}% | "
        f"MAE: {rf_mae:,.0f} د.ع | RMSE: {rf_rmse:,.0f} د.ع | MAPE: {rf_mape:.2f}%"
    )

    # 3. بناء وتدريب النموذج الثاني: XGBoost (عند توفر المكتبة)
    candidates = [("Random Forest", rf_model, rf_preds, rf_r2, rf_mae, rf_rmse, rf_mape)]
    if HAS_XGBOOST:
        xgb_model = XGBRegressor(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
        )
        xgb_model.fit(X_train, y_train)
        xgb_preds = xgb_model.predict(X_test)
        xgb_r2 = r2_score(y_test, xgb_preds) * 100.0
        xgb_mae = mean_absolute_error(y_test, xgb_preds)
        xgb_rmse = float(np.sqrt(mean_squared_error(y_test, xgb_preds)))
        xgb_mape = float(np.mean(np.abs((y_test - xgb_preds) / y_test)) * 100.0)
        print(
            f"📊 نتائج نموذج XGBoost       -> الدقة الكلية (R²): {xgb_r2:.3f}% | "
            f"MAE: {xgb_mae:,.0f} د.ع | RMSE: {xgb_rmse:,.0f} د.ع | MAPE: {xgb_mape:.2f}%"
        )
        candidates.append(("XGBoost", xgb_model, xgb_preds, xgb_r2, xgb_mae, xgb_rmse, xgb_mape))
    else:
        print(
            "⚠️ تنبيه: مكتبة xgboost غير مثبتة في هذه البيئة الحالية؛ سيتم اعتماد Random Forest مؤقتاً. "
            "عند التشغيل على جهازك بعد pip install -r requirements.txt سيُدرَّب XGBoost ويُقارن تلقائياً."
        )

    # 4. اختيار النموذج الأدق وفق معيار R² على بيانات الاختبار (وعند التعادل يختار أقل MAPE)
    best_name, best_model, best_preds, best_acc, best_mae, best_rmse, best_mape = max(
        candidates, key=lambda item: (round(item[3], 6), -item[6])
    )

    print(f"\n📋 تقرير دقة التنبؤ لكل فقرة إنشائية على بيانات الاختبار (20% غير مرئية):")
    test_eval = X_test.copy()
    test_eval["Actual"] = y_test.values
    test_eval["Pred"] = best_preds

    per_item_metrics = {}
    for code in sorted(test_eval["Item_Code"].unique()):
        code_int = int(code)
        name = ITEM_NAMES.get(code_int, f"الفقرة ({code_int})")
        sub = test_eval[test_eval["Item_Code"] == code]
        mape_i = float(np.mean(np.abs((sub["Actual"] - sub["Pred"]) / sub["Actual"])) * 100.0)
        mae_i = float(mean_absolute_error(sub["Actual"], sub["Pred"]))
        r2_i = float(r2_score(sub["Actual"], sub["Pred"]) * 100.0)
        per_item_metrics[code_int] = {
            "name": name,
            "r2": round(r2_i, 2),
            "mape": round(mape_i, 2),
            "accuracy_pct": round(100.0 - mape_i, 2),
            "mae": round(mae_i, 0),
        }
        print(
            f"   - الفقرة ({code_int:2d}) {name}: "
            f"تطابق = {100.0 - mape_i:.2f}% | R² = {r2_i:.2f}% | MAE = {mae_i:,.0f} د.ع"
        )

    # 5. حفظ حزمة النموذج المدرب بالمفاتيح القياسية المتوافقة مباشرةً مع 4_app.py
    model_bundle = {
        "version": MODEL_VERSION,
        "schema_items": n_items,
        "model": best_model,
        "model_name": best_name,
        "r2_score": round(float(best_acc), 3),
        "mae": round(float(best_mae), 0),
        "rmse": round(float(best_rmse), 0),
        "mape": round(float(best_mape), 3),
        "features": list(X.columns),
        "item_names": {int(k): v for k, v in ITEM_NAMES.items() if int(k) in set(df["Item_Code"].unique())},
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "per_item_metrics": per_item_metrics,
    }
    joblib.dump(model_bundle, output_path)

    print(
        f"\n✅ تم اعتماد وحفظ النموذج الأفضل ({best_name}) بإصدار ({MODEL_VERSION}) "
        f"ودقة R² = {best_acc:.3f}% (MAPE = {best_mape:.2f}%) في ملف: {output_path}"
    )
    return model_bundle


if __name__ == "__main__":
    train_and_save_model()
