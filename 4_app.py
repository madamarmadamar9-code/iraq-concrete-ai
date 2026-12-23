# -*- coding: utf-8 -*-
"""
update_4_app.py — تحديث 4_app.py لربطه مباشرة بالملفات الثلاثة بدون حذف أي واجهة أو ميزة.
ينشئ نسخة احتياطية 4_app_backup.py ويتحقق من سلامة الصياغة قبل الاعتماد.
"""

import os
import shutil
import py_compile
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_PATH = os.path.join(BASE_DIR, "4_app.py")
BACKUP_PATH = os.path.join(BASE_DIR, "4_app_backup.py")


def replace_exact(src, old, new, label):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(
            f"تعذّر تطبيق التعديل [{label}]: النص المستهدف وُجد ({count}) مرة بدلاً من (1). "
            "لم يتم تعديل 4_app.py."
        )
    print(f"✅ تم تجهيز التعديل: {label}")
    return src.replace(old, new, 1)


def replace_between(src, start_marker, end_marker, replacement, label):
    s_count = src.count(start_marker)
    e_count = src.count(end_marker)
    if s_count != 1 or e_count != 1:
        raise RuntimeError(
            f"تعذّر تطبيق التعديل [{label}]: start={s_count}, end={e_count}. "
            "لم يتم تعديل 4_app.py."
        )
    s_idx = src.index(start_marker)
    e_idx = src.index(end_marker)
    if e_idx <= s_idx:
        raise RuntimeError(f"ترتيب العلامات غير صحيح في [{label}].")
    print(f"✅ تم تجهيز التعديل: {label}")
    return src[:s_idx] + replacement + src[e_idx + len(end_marker):]


def main():
    if not os.path.exists(APP_PATH):
        print(f"❌ لم يُعثر على الملف: {APP_PATH}")
        sys.exit(1)

    with open(APP_PATH, "r", encoding="utf-8") as f:
        src = f.read()

    if "def _run_pipeline_script(" in src:
        print("ℹ️ ملف 4_app.py محدّث مسبقاً بهذا السكربت.")
        return

    # 1) إضافة sys و subprocess لتشغيل الملفات الثلاثة بنفس بيئة بايثون
    src = replace_exact(
        src,
        "import os\nimport re",
        "import os\nimport sys\nimport subprocess\nimport re",
        "1. استيراد sys و subprocess",
    )

    # 2) استبدال load_ai_and_data() الاحتياطي القديم بتحميل/تشغيل مباشر من الملفات الثلاثة
    start_m = (
        "# 2. تحميل البيانات وتدريب محرك الذكاء الاصطناعي وفق الدليل القياسي العراقي\n"
        "# ==========================================\n"
        "@st.cache_resource\n"
        "def load_ai_and_data():"
    )
    end_m = 'ai_features = ai_bundle["features"]'

    new_loader = '''# 2. تحميل البيانات وتدريب النموذج مباشرة من الملفات الثلاثة (بدون أسعار احتياطية قديمة)
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_GENERATE = os.path.join(BASE_DIR, "1_generate_data.py")
SCRIPT_TRAIN = os.path.join(BASE_DIR, "2_train_ai.py")
SCRIPT_FORECAST = os.path.join(BASE_DIR, "3_forecast_engine.py")

MODEL_PATH = os.path.join(BASE_DIR, "concrete_ai_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "iraq_concrete_data.csv")
FORECAST_PATH = os.path.join(BASE_DIR, "iraq_forecast_2026_2030.csv")
GOV_PATH = os.path.join(BASE_DIR, "iraq_governorates_factors.csv")


def _is_stale(script_path, output_path):
    if not os.path.exists(output_path):
        return True
    if os.path.exists(script_path) and os.path.getmtime(script_path) > os.path.getmtime(output_path):
        return True
    return False


def _run_pipeline_script(script_path, label):
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"الملف الأساسي مفقود: {script_path} ({label})")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    res = subprocess.run(
        [sys.executable, script_path],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip()[-1500:]
        raise RuntimeError(f"فشل تشغيل {os.path.basename(script_path)} ({label}):\\n{err_tail}")


def _is_valid_bundle(bundle):
    if not (
        isinstance(bundle, dict)
        and bundle.get("version") == "v3_exact_standard"
        and "model" in bundle
        and "features" in bundle
        and "Formwork_Ratio" in bundle.get("features", [])
        and int(bundle.get("schema_items", 0)) >= 19
    ):
        return False
    try:
        test_df = pd.DataFrame([{f: 1.0 for f in bundle["features"]}])
        _ = float(bundle["model"].predict(test_df)[0])
        return True
    except Exception:
        return False


def _is_valid_forecast(df):
    return (
        isinstance(df, pd.DataFrame)
        and len(df) >= 60
        and all(c in df.columns for c in ("Year", "Month", "Cement_Res_Ton", "Data_Status"))
    )


def _is_valid_gov(df):
    return (
        isinstance(df, pd.DataFrame)
        and len(df) >= 18
        and all(c in df.columns for c in ("Governorate", "Semi_Skilled", "Transport_Factor"))
    )


@st.cache_resource
def load_ai_and_data(scripts_sig):
    # التحقق من صلاحية قاعدة البيانات القديمة (مثل ملف 9 فقرات قديم)
    need_gen = _is_stale(SCRIPT_GENERATE, DATA_PATH)
    if not need_gen:
        try:
            ic_count = pd.read_csv(DATA_PATH, usecols=["Item_Code"])["Item_Code"].nunique()
            if ic_count < 19:
                need_gen = True
        except Exception:
            need_gen = True

    if need_gen:
        _run_pipeline_script(SCRIPT_GENERATE, "توليد قاعدة البيانات القياسية 19 فقرة")

    need_train = (
        need_gen
        or _is_stale(SCRIPT_TRAIN, MODEL_PATH)
        or _is_stale(DATA_PATH, MODEL_PATH)
    )
    if need_train:
        _run_pipeline_script(SCRIPT_TRAIN, "تدريب نموذج الذكاء الاصطناعي")

    need_forecast = (
        _is_stale(SCRIPT_FORECAST, FORECAST_PATH)
        or not os.path.exists(GOV_PATH)
    )
    if need_forecast:
        _run_pipeline_script(SCRIPT_FORECAST, "توليد توقعات الأسعار 2026–2030")

    # القراءة والتحقق النهائي مع إعادة التشغيل مرة واحدة إذا كان أي ملف تالفاً أو بنسخة قديمة
    bundle = None
    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception:
        bundle = None

    if not _is_valid_bundle(bundle):
        _run_pipeline_script(SCRIPT_GENERATE, "إعادة توليد البيانات")
        _run_pipeline_script(SCRIPT_TRAIN, "إعادة تدريب النموذج")
        bundle = joblib.load(MODEL_PATH)

    forecast_df = None
    try:
        forecast_df = pd.read_csv(FORECAST_PATH)
    except Exception:
        forecast_df = None

    if not _is_valid_forecast(forecast_df):
        _run_pipeline_script(SCRIPT_FORECAST, "إعادة توليد جدول التوقعات")
        forecast_df = pd.read_csv(FORECAST_PATH)

    gov_df = None
    try:
        gov_df = pd.read_csv(GOV_PATH)
    except Exception:
        gov_df = None

    if not _is_valid_gov(gov_df):
        _run_pipeline_script(SCRIPT_FORECAST, "إعادة توليد جدول المحافظات")
        gov_df = pd.read_csv(GOV_PATH)

    if not (_is_valid_bundle(bundle) and _is_valid_forecast(forecast_df) and _is_valid_gov(gov_df)):
        raise RuntimeError(
            "مخرجات الملفات الثلاثة غير مكتملة أو غير مطابقة للمخطط (v3_exact_standard / 19 فقرة / Data_Status)."
        )

    return bundle, forecast_df, gov_df


# تمرير توقيت تعديل الملفات الثلاثة بدون شرطة سفلية حتى يتحدّث الكاش تلقائياً عند تعديل أي ملف منها
scripts_sig = tuple(
    round(os.path.getmtime(p), 3) if os.path.exists(p) else 0.0
    for p in (SCRIPT_GENERATE, SCRIPT_TRAIN, SCRIPT_FORECAST)
)
try:
    ai_bundle, timeline_df, gov_df = load_ai_and_data(scripts_sig)
except Exception as _load_err:
    st.error(f"❌ تعذّر تحميل الأسعار والنماذج من الملفات الثلاثة:\\n\\n{_load_err}")
    st.stop()

ai_model = ai_bundle["model"]
ai_model_name = ai_bundle["model_name"]
ai_r2_score = ai_bundle["r2_score"]
ai_features = ai_bundle["features"]
ai_schema_items = ai_bundle.get("schema_items", 19)
ai_mae = ai_bundle.get("mae", None)'''

    src = replace_between(
        src,
        start_m,
        end_m,
        new_loader,
        "2. ربط load_ai_and_data() مباشرة بالملفات الثلاثة",
    )

    # 3) إضافة زر تحديث يدوي للأسعار والنماذج بالشريط الجانبي فوق زر القفل
    src = replace_exact(
        src,
        '    if st.button("🔒 قفل البرنامج"):\n'
        '        st.session_state.is_activated = False\n'
        '        st.rerun()',
        '    if st.button("🔄 إعادة قراءة الأسعار والنماذج من الملفات الثلاثة"):\n'
        '        st.cache_resource.clear()\n'
        '        st.rerun()\n'
        '    if st.button("🔒 قفل البرنامج"):\n'
        '        st.session_state.is_activated = False\n'
        '        st.rerun()',
        "3. إضافة زر إعادة قراءة الأسعار بالشريط الجانبي",
    )

    # 4) تحديث شريط المعلومات العلوي لعرض عدد الفقرات وMAE الحقيقي من النموذج
    src = replace_exact(
        src,
        'st.info(f"🤖 محرك الذكاء الاصطناعي المعتمد: **{ai_model_name}** (دقة التدريب: **{ai_r2_score}%**) | محرك التنبؤ الزمني: **Ridge Seasonal (2026–2030)** | المستشار التفاعلي: **المحرك المحلي + Google Gemini** | المرجع: **الدليل القياسي العراقي والمدونة العراقية (MBC 304)**")',
        '_mae_txt = f" | MAE: **{ai_mae:,.0f} د.ع**" if ai_mae is not None else ""\n'
        'st.info(f"🤖 محرك الذكاء الاصطناعي المعتمد: **{ai_model_name}** (الدقة: **{ai_r2_score}%**{_mae_txt} | **{ai_schema_items} فقرة**) | محرك التنبؤ الزمني: **Ridge Seasonal (2026–2030)** | المستشار التفاعلي: **المحرك المحلي + Google Gemini** | المرجع: **الدليل القياسي العراقي والمدونة العراقية (MBC 304)**")',
        "4. تحديث شريط دقة النموذج والفقرات",
    )

    # 5) قراءة عمود Data_Status الحقيقي لتمييز الأشهر الرسمية (1–10) عن التقديرية (11–12) والتنبؤية
    src = replace_exact(
        src,
        '    status_badge = "🟢 نشرة رسمية معتمدة (وزارة التخطيط 2026)" if selected_year == 2026 else f"🔮 تنبؤ محرك Ridge لسنة {selected_year}"',
        '    raw_status = "" if ("Data_Status" not in row_m.index or pd.isna(row_m["Data_Status"])) else str(row_m["Data_Status"])\n'
        '    if raw_status:\n'
        '        if "رسمي" in raw_status:\n'
        '            status_badge = f"🟢 {raw_status} ({selected_month}/{selected_year})"\n'
        '        elif "تقديري" in raw_status or "ممهّد" in raw_status:\n'
        '            status_badge = f"🟡 {raw_status} ({selected_month}/{selected_year})"\n'
        '        else:\n'
        '            status_badge = f"🔮 {raw_status} ({selected_month}/{selected_year})"\n'
        '    else:\n'
        '        status_badge = "🟢 نشرة رسمية معتمدة (وزارة التخطيط 2026)" if selected_year == 2026 else f"🔮 تنبؤ محرك Ridge لسنة {selected_year}"',
        "5. عرض Data_Status الحقيقي للشهر المختار",
    )

    # 6) ربط ic_val بجميع الفقرات الـ 19 في 1_generate_data.py وتعديل عدد أوجه الصبغ
    old_ic_block = (
        '    if "(1-1)" in item_choice:\n'
        '        ic_val = 1\n'
        '    elif "الأسس المسلحة" in item_choice:\n'
        '        ic_val = 2\n'
        '    elif "الأعمدة" in item_choice:\n'
        '        ic_val = 3\n'
        '    elif "السقوف" in item_choice:\n'
        '        ic_val = 5 if "جسور" in slab_beam_type else 4\n'
        '    elif "الطابوق" in item_choice:\n'
        '        ic_val = 6\n'
        '    elif "حديد" in item_choice:\n'
        '        ic_val = 7\n'
        '    elif "الطرق" in item_choice:\n'
        '        ic_val = 8\n'
        '    elif "الإنهاء" in item_choice:\n'
        '        ic_val = 9\n'
        '    elif "الأرضيات" in item_choice:\n'
        '        ic_val = 10\n'
        '    else:\n'
        '        ic_val = 11'
    )
    new_ic_block = (
        '    if "(1-1)" in item_choice:\n'
        '        ic_val = 1\n'
        '    elif "الأسس المسلحة" in item_choice:\n'
        '        ic_val = 2\n'
        '    elif "الأعمدة" in item_choice:\n'
        '        ic_val = 3\n'
        '    elif "السقوف" in item_choice:\n'
        '        ic_val = 5 if "جسور" in slab_beam_type else 4\n'
        '    elif "الطابوق" in item_choice:\n'
        '        if "ثرمستون" in brick_type:\n'
        '            ic_val = 15 if thickness_cm >= 20 else 16\n'
        '        elif "بلوك" in brick_type:\n'
        '            ic_val = 13 if thickness_cm >= 20 else 14\n'
        '        else:\n'
        '            ic_val = 6 if thickness_cm >= 20 else 12\n'
        '    elif "حديد" in item_choice:\n'
        '        ic_val = 7\n'
        '    elif "الطرق" in item_choice:\n'
        '        ic_val = 8\n'
        '    elif "الإنهاء" in item_choice:\n'
        '        if "اللبخ" in finishing_subtype:\n'
        '            ic_val = 17\n'
        '        elif "البياض" in finishing_subtype:\n'
        '            ic_val = 9\n'
        '        else:\n'
        '            ic_val = 18\n'
        '    elif "الأرضيات" in item_choice:\n'
        '        ic_val = 10\n'
        '    else:\n'
        '        ic_val = 11 if "دفن" in earthwork_subtype else 19'
    )
    src = replace_exact(src, old_ic_block, new_ic_block, "6a. ربط جميع الفقرات الـ 19 بالنموذج")

    src = replace_exact(
        src,
        '                ai_unit_pred += (rb_mat_u + rb_lab_u) * (1.0 + profit_pct / 100.0)\n'
        '    except Exception:\n'
        '        ai_unit_pred = unit_price_final',
        '                ai_unit_pred += (rb_mat_u + rb_lab_u) * (1.0 + profit_pct / 100.0)\n'
        '        elif ic_val == 18 and paint_coats != 2:\n'
        '            ai_unit_pred += ((paint_coats - 2) * 0.13 * 1.05 * p_paint) * (1.0 + profit_pct / 100.0)\n'
        '    except Exception:\n'
        '        ai_unit_pred = unit_price_final',
        "6b. تعديل مرجع الذكاء الاصطناعي لعدد أوجه الصبغ",
    )

    # 7) إظهار عمود Data_Status ومصدر التنبؤ وتفاصيل أشهر 2026 داخل تبويب التنبؤ (tab3)
    old_tab3 = (
        "    annual_summary = chart_df[chart_df['Month'] == 10][['Year', 'Cement_Res_Ton', 'Cement_Ord_Ton', 'Rebar_Ton', 'Brick_Ord_1000', 'Sand_m3', 'Gravel_m3']].copy()\n"
        "    annual_summary.insert(0, \"ت\", range(1, len(annual_summary) + 1))\n"
        "    annual_summary = annual_summary.rename(columns={\n"
        "        'Year': 'السنة',\n"
        "        'Cement_Res_Ton': 'السمنت المقاوم (د.ع/طن)',\n"
        "        'Cement_Ord_Ton': 'السمنت العادي (د.ع/طن)',\n"
        "        'Rebar_Ton': 'حديد التسليح (د.ع/طن)',\n"
        "        'Brick_Ord_1000': 'الطابوق العادي (د.ع/ألف)',\n"
        "        'Sand_m3': 'الرمل الأسود (د.ع/م³)',\n"
        "        'Gravel_m3': 'الحصى العادي (د.ع/م³)'\n"
        "    })\n"
        "    st.dataframe(annual_summary, use_container_width=True, hide_index=True)"
    )
    new_tab3 = (
        "    cols_summary = ['Year', 'Cement_Res_Ton', 'Cement_Ord_Ton', 'Rebar_Ton', 'Brick_Ord_1000', 'Sand_m3', 'Gravel_m3']\n"
        "    if 'Data_Status' in chart_df.columns:\n"
        "        cols_summary.append('Data_Status')\n"
        "    annual_summary = chart_df[chart_df['Month'] == 10][cols_summary].copy()\n"
        "    annual_summary.insert(0, \"ت\", range(1, len(annual_summary) + 1))\n"
        "    annual_summary = annual_summary.rename(columns={\n"
        "        'Year': 'السنة',\n"
        "        'Cement_Res_Ton': 'السمنت المقاوم (د.ع/طن)',\n"
        "        'Cement_Ord_Ton': 'السمنت العادي (د.ع/طن)',\n"
        "        'Rebar_Ton': 'حديد التسليح (د.ع/طن)',\n"
        "        'Brick_Ord_1000': 'الطابوق العادي (د.ع/ألف)',\n"
        "        'Sand_m3': 'الرمل الأسود (د.ع/م³)',\n"
        "        'Gravel_m3': 'الحصى العادي (د.ع/م³)',\n"
        "        'Data_Status': 'حالة البيانات'\n"
        "    })\n"
        "    st.caption('المصدر المباشر: **iraq_forecast_2026_2030.csv** (ناتج من **3_forecast_engine.py**) — الأشهر 1–10/2026 رسمية، 11–12/2026 تقديرية، 2027–2030 تنبؤية.')\n"
        "    st.dataframe(annual_summary, use_container_width=True, hide_index=True)\n"
        "    with st.expander('📅 عرض جميع أشهر سنة 2026 مع حالة كل شهر', expanded=False):\n"
        "        cols_2026 = ['Month', 'Cement_Res_Ton', 'Cement_Ord_Ton', 'Rebar_Ton', 'Brick_Ord_1000']\n"
        "        if 'Data_Status' in chart_df.columns:\n"
        "            cols_2026.append('Data_Status')\n"
        "        df_2026 = chart_df[chart_df['Year'] == 2026][cols_2026].copy().rename(columns={\n"
        "            'Month': 'الشهر',\n"
        "            'Cement_Res_Ton': 'السمنت المقاوم',\n"
        "            'Cement_Ord_Ton': 'السمنت العادي',\n"
        "            'Rebar_Ton': 'حديد التسليح',\n"
        "            'Brick_Ord_1000': 'الطابوق العادي',\n"
        "            'Data_Status': 'حالة البيانات'\n"
        "        })\n"
        "        st.dataframe(df_2026, use_container_width=True, hide_index=True)"
    )
    src = replace_exact(src, old_tab3, new_tab3, "7. عرض Data_Status وتفاصيل 2026 في التبويب الثالث")

    # أخذ نسخة احتياطية قبل الكتابة
    shutil.copy2(APP_PATH, BACKUP_PATH)
    print(f"💾 تم حفظ نسخة احتياطية في: {BACKUP_PATH}")

    with open(APP_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)

    # فحص الصياغة والتراجع التلقائي إذا ظهر خطأ
    try:
        py_compile.compile(APP_PATH, doraise=True)
        print("🎉 تم تحديث 4_app.py وفحص الصياغة بنجاح! تقدر تشغّل التطبيق الآن.")
    except Exception as exc:
        shutil.copy2(BACKUP_PATH, APP_PATH)
        raise RuntimeError(f"ظهر خطأ صياغة وتمت استعادة النسخة الأصلية تلقائياً: {exc}")


if __name__ == "__main__":
    main()
