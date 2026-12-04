import os
import re
import io
import asyncio
import tempfile
import threading
import pandas as pd
import numpy as np
import joblib
import streamlit as st

# ==============================================================================
# 1. محرك الصوت الواقعي (صوت عراقي بشري أونلاين + بديل محلي أوفلاين بدون نت)
# ==============================================================================
def generate_realistic_voice(text: str, voice_id: str = "ar-IQ-BasselNeural") -> tuple[bytes | None, str, str]:
    """
    يحول النص الهندسي إلى صوت عراقي واقعي (Neural) عبر الإنترنت،
    وفي حال انقطاع الإنترنت يتحول تلقائياً إلى محرك الصوت المحلي (Offline).
    """
    # تنظيف النص من الرموز البرمجية ليقرأه الروبوت بسلاسة طبيعية
    clean_text = re.sub(r"[*#_`~>|]", " ", text)
    clean_text = clean_text.replace("م³", "متر مكعب").replace("م²", "متر مربع")
    clean_text = clean_text.replace("IQD", "دينار عراقي").replace("USD", "دولار")
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    # المحاولة الأولى: صوت عراقي بشري واقعي (Online - Edge Neural TTS)
    try:
        import edge_tts

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp_path = tmp.name

        async def _synthesize():
            communicate = edge_tts.Communicate(clean_text, voice_id, rate="+0%", pitch="+0Hz")
            await communicate.save(tmp_path)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            err_box = []
            def _worker():
                try:
                    asyncio.run(_synthesize())
                except Exception as exc:
                    err_box.append(exc)
            t = threading.Thread(target=_worker)
            t.start()
            t.join()
            if err_box:
                raise err_box[0]
        else:
            asyncio.run(_synthesize())

        with open(tmp_path, "rb") as f:
            audio_data = f.read()
        os.remove(tmp_path)
        if audio_data:
            return audio_data, "audio/mp3", "صوت عراقي واقعي (Online Neural)"
    except Exception:
        pass

    # المحاولة الثانية: صوت محلي يعمل بدون إنترنت نهائياً (Offline - pyttsx3)
    try:
        import pyttsx3

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp_path = tmp.name

        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.save_to_file(clean_text, tmp_path)
        engine.runAndWait()

        with open(tmp_path, "rb") as f:
            audio_data = f.read()
        os.remove(tmp_path)
        if audio_data:
            return audio_data, "audio/wav", "صوت محلي بدون إنترنت (Offline Local)"
    except Exception:
        pass

    return None, "", "وضع القراءة النصية"


# ==============================================================================
# 2. محرك تحويل الصوت إلى نص (Speech-to-Text)
# ==============================================================================
def transcribe_audio_input(audio_bytes: bytes) -> str:
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        # التعرف على اللهجة العراقية / العربية
        return recognizer.recognize_google(audio_data, language="ar-IQ")
    except Exception:
        return ""


# ==============================================================================
# 3. تحميل بيانات المشروع ونموذج الذكاء الاصطناعي تلقائياً
# ==============================================================================
@st.cache_resource
def load_project_assets():
    assets = {
        "model": None,
        "gov_df": None,
        "forecast_df": None,
        "stats_df": None,
    }
    base_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(base_dir, "concrete_ai_model.pkl")
    if os.path.exists(model_path):
        try:
            assets["model"] = joblib.load(model_path)
        except Exception:
            pass

    for key, filename in [
        ("gov_df", "iraq_governorates_factors.csv"),
        ("forecast_df", "iraq_forecast_2026_2030.csv"),
        ("stats_df", "official_stats_2026.csv"),
    ]:
        file_path = os.path.join(base_dir, filename)
        if os.path.exists(file_path):
            try:
                assets[key] = pd.read_csv(file_path)
            except Exception:
                pass

    return assets


DEFAULT_GOV_FACTORS = {
    "بغداد": 1.00,
    "البصرة": 1.08,
    "أربيل": 1.05,
    "نينوى": 1.03,
    "النجف": 1.01,
    "كربلاء": 1.01,
    "بابل": 0.99,
    "ذي قار": 1.04,
    "المثنى": 1.05,
    "الأنبار": 1.04,
    "ديالى": 1.02,
    "كركوك": 1.03,
    "صلاح الدين": 1.02,
    "واسط": 1.01,
    "ميسان": 1.05,
    "الديوانية": 1.02,
    "السليمانية": 1.05,
    "دهوك": 1.06,
}

DEFAULT_YEAR_PRICES_IQD = {
    2026: 135000,
    2027: 141500,
    2028: 148000,
    2029: 155000,
    2030: 162500,
}

GRADE_MULTIPLIER = {
    "C20": 0.92,
    "C25": 1.00,
    "C30": 1.08,
    "C35": 1.16,
    "C40": 1.25,
}

STEEL_RATIO_KG_PER_M3 = {
    "C": 135.0,  # أعمدة (Columns)
    "B": 115.0,  # جسور/عتبات (Beams)
    "S": 95.0,   # سقوف/بلاطات (Slabs)
    "F": 85.0,   # أسس (Foundations)
    "W": 100.0,  # جدران خرسانية (Walls)
    "G": 90.0,   # عام
}


def get_governorate_factor(gov_name: str, gov_df: pd.DataFrame | None) -> float:
    if gov_df is not None and not gov_df.empty:
        str_cols = gov_df.select_dtypes(include=["object"]).columns
        num_cols = gov_df.select_dtypes(include=[np.number]).columns
        if len(str_cols) > 0 and len(num_cols) > 0:
            match = gov_df[gov_df[str_cols[0]].astype(str).str.contains(gov_name, na=False)]
            if not match.empty:
                return float(match[num_cols[0]].iloc[0])
    return DEFAULT_GOV_FACTORS.get(gov_name, 1.00)


def get_forecast_base_price(year: int, forecast_df: pd.DataFrame | None) -> float:
    if forecast_df is not None and not forecast_df.empty:
        num_cols = forecast_df.select_dtypes(include=[np.number]).columns
        year_col = None
        for c in num_cols:
            if "year" in c.lower() or "سنة" in c.lower() or forecast_df[c].isin([2026, 2027, 2028]).any():
                year_col = c
                break
        if year_col is not None:
            price_cols = [c for c in num_cols if c != year_col]
            if price_cols:
                row = forecast_df[forecast_df[year_col] == year]
                if not row.empty:
                    val = float(row[price_cols[0]].iloc[0])
                    if val > 1000:  # التأكد أنه بالدينار العراقي
                        return val
    return float(DEFAULT_YEAR_PRICES_IQD.get(year, 135000))


# ==============================================================================
# 4. محلل الأوامر الهندسية الذكي (يفهم الكلام الحر أو الرموز والأبعاد)
# ==============================================================================
def parse_engineering_command(text: str) -> dict:
    parsed = {
        "code": "C1",
        "element_type": "عمود خرساني (Column)",
        "length": None,
        "width": None,
        "height": None,
        "count": 1,
        "grade": "C25",
        "governorate": "بغداد",
        "year": 2026,
    }

    # استخراج رمز العنصر مثل C1, B2, S1, F1, W1
    code_match = re.search(r"\b([CBSFWcbsfw]\d+)\b", text)
    if code_match:
        parsed["code"] = code_match.group(1).upper()
    elif any(w in text for w in ["عمود", "اعمدة", "أعمدة"]):
        parsed["code"] = "C1"
    elif any(w in text for w in ["جسر", "عتبة", "عتبات", "جسور"]):
        parsed["code"] = "B1"
    elif any(w in text for w in ["سقف", "بلاطة", "سقوف"]):
        parsed["code"] = "S1"
    elif any(w in text for w in ["اساس", "أساس", "قاعدة", "أسس"]):
        parsed["code"] = "F1"
    elif any(w in text for w in ["جدار", "حائط", "جدران"]):
        parsed["code"] = "W1"

    prefix = parsed["code"][0]
    type_map = {
        "C": "عمود خرساني (Column)",
        "B": "جسر خرساني (Beam)",
        "S": "سقف خرساني (Slab)",
        "F": "أساس خرساني (Foundation)",
        "W": "جدار خرساني (Wall)",
    }
    parsed["element_type"] = type_map.get(prefix, "عنصر إنشائي")

    # استخراج عيار الخرسانة C20 - C40
    grade_match = re.search(r"\b[Cc](20|25|30|35|40)\b", text)
    if grade_match:
        parsed["grade"] = f"C{grade_match.group(1)}"

    # استخراج السنة 2026 - 2030
    year_match = re.search(r"\b(202[6-9]|2030)\b", text)
    if year_match:
        parsed["year"] = int(year_match.group(1))

    # استخراج المحافظة
    for gov in DEFAULT_GOV_FACTORS.keys():
        if gov in text:
            parsed["governorate"] = gov
            break

    # استخراج العدد
    count_match = re.search(r"(?:عدد|العدد)\s*(\d+)", text)
    if count_match:
        parsed["count"] = max(1, int(count_match.group(1)))

    # استخراج الأبعاد الثلاثة (طول × عرض × ارتفاع)
    clean_for_nums = re.sub(r"\b[Cc]\d+\b", "", text)
    clean_for_nums = re.sub(r"\b20\d{2}\b", "", clean_for_nums)
    if count_match:
        clean_for_nums = clean_for_nums.replace(count_match.group(0), "")

    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", clean_for_nums)]
    if len(nums) >= 3:
        parsed["length"], parsed["width"], parsed["height"] = nums[0], nums[1], nums[2]

    return parsed


# ==============================================================================
# 5. محرك الحسابات الهندسية والتسعير الذكي الشامل
# ==============================================================================
def run_full_engineering_analysis(
    code: str,
    length: float,
    width: float,
    height: float,
    count: int,
    grade: str,
    governorate: str,
    year: int,
    assets: dict,
) -> dict:
    # 1. حساب الحجم الصافي والهدر (5%)
    unit_volume = length * width * height
    net_volume = unit_volume * count
    total_volume_with_waste = net_volume * 1.05

    # 2. تحليل مكونات الخلطة الخرسانية التقريبية (نسبة 1:1.5:3 أو حسب العيار)
    cement_kg_per_m3 = {"C20": 300, "C25": 350, "C30": 400, "C35": 430, "C40": 460}.get(grade, 350)
    cement_tons = (total_volume_with_waste * cement_kg_per_m3) / 1000.0
    cement_bags = int(np.ceil((total_volume_with_waste * cement_kg_per_m3) / 50.0))
    sand_m3 = total_volume_with_waste * 0.45
    gravel_m3 = total_volume_with_waste * 0.85

    # 3. تقدير حديد التسليح حسب رمز العنصر
    prefix = code[0].upper() if code else "G"
    steel_kg = net_volume * STEEL_RATIO_KG_PER_M3.get(prefix, 90.0)
    steel_tons = steel_kg / 1000.0

    # 4. التسعير الذكي والتنبؤ بالأسعار حسب المحافظة والسنة
    base_price_m3 = get_forecast_base_price(year, assets.get("forecast_df"))
    gov_factor = get_governorate_factor(governorate, assets.get("gov_df"))
    grade_mult = GRADE_MULTIPLIER.get(grade, 1.0)

    final_m3_price_iqd = base_price_m3 * gov_factor * grade_mult
    concrete_total_iqd = total_volume_with_waste * final_m3_price_iqd

    # سعر طن الحديد التقديري مع التضخم السنوي
    year_inflation = 1.0 + (year - 2026) * 0.045
    steel_price_per_ton_iqd = 980000 * gov_factor * year_inflation
    steel_total_iqd = steel_tons * steel_price_per_ton_iqd

    grand_total_iqd = concrete_total_iqd + steel_total_iqd
    grand_total_usd = grand_total_iqd / 1320.0

    return {
        "code": code.upper(),
        "count": count,
        "dimensions": f"{length} × {width} × {height} م",
        "grade": grade,
        "governorate": governorate,
        "year": year,
        "gov_factor": round(gov_factor, 3),
        "net_volume_m3": round(net_volume, 3),
        "total_volume_m3": round(total_volume_with_waste, 3),
        "cement_bags": cement_bags,
        "cement_tons": round(cement_tons, 2),
        "sand_m3": round(sand_m3, 2),
        "gravel_m3": round(gravel_m3, 2),
        "steel_kg": round(steel_kg, 1),
        "steel_tons": round(steel_tons, 2),
        "m3_price_iqd": round(final_m3_price_iqd, 0),
        "concrete_total_iqd": round(concrete_total_iqd, 0),
        "steel_total_iqd": round(steel_total_iqd, 0),
        "grand_total_iqd": round(grand_total_iqd, 0),
        "grand_total_usd": round(grand_total_usd, 2),
    }


def format_spoken_and_written_report(res: dict) -> tuple[str, str]:
    written = (
        f"### التقرير الهندسي والتسعير الذكي — العنصر `{res['code']}`\n"
        f"- **المواصفات:** العدد `{res['count']}` | الأبعاد `{res['dimensions']}` | عيار الخرسانة `{res['grade']}`\n"
        f"- **الموقع والزمن:** محافظة **{res['governorate']}** (معامل السعر `{res['gov_factor']}`) | سنة التنبؤ **{res['year']}**\n"
        f"- **حجم الخرسانة الصافي:** `{res['net_volume_m3']} م³` (ومع نسبة الهدر 5%: **`{res['total_volume_m3']} م³`**)\n"
        f"- **المواد الأولية المطلوبة:** `{res['cement_bags']}` كيس إسمنت (`{res['cement_tons']}` طن) | `{res['sand_m3']} م³` رمل | `{res['gravel_m3']} م³` حصى\n"
        f"- **حديد التسليح التقديري:** `{res['steel_kg']} كغم` (`{res['steel_tons']}` طن)\n"
        f"- **سعر المتر المكعب المتوقع ({res['year']}):** `{res['m3_price_iqd']:,.0f}` دينار عراقي\n"
        f"- **كلفة الخرسانة:** `{res['concrete_total_iqd']:,.0f}` دينار | **كلفة الحديد:** `{res['steel_total_iqd']:,.0f}` دينار\n"
        f"- **الكلفة الإجمالية التقديرية:** **`{res['grand_total_iqd']:,.0f}` دينار عراقي** (ما يعادل **`${res['grand_total_usd']:,.2f}`**)"
    )

    spoken = (
        f"تم إكمال التحليل الهندسي والتسعير الذكي للعنصر {res['code']} في محافظة {res['governorate']} لسنة {res['year']}. "
        f"الحجم الكلي للخرسانة مع الهدر هو {res['total_volume_m3']} متر مكعب من عيار {res['grade']}، "
        f"وتحتاج إلى {res['cement_bags']} كيس إسمنت، وكمية حديد تسليح تقديرية تبلغ {res['steel_kg']} كيلوغرام. "
        f"سعر المتر المكعب المتوقع هو {int(res['m3_price_iqd'])} دينار عراقي، "
        f"وتبلغ الكلفة الإجمالية للمشروع {int(res['grand_total_iqd'])} دينار عراقي."
    )
    return written, spoken


# ==============================================================================
# 6. واجهة الروبوت الصوتي التفاعلي المتكاملة داخل Streamlit
# ==============================================================================
def render_voice_robot_interface():
    st.markdown("## 🤖 المهندس الصوتي الذكي (منظومة التسعير والتنبؤ IAPS)")
    st.caption("تحدّث بالصوت أو أدخل الرمز والأبعاد يدوياً ليقوم الروبوت بالحساب والتنبؤ بالأسعار ونطق النتيجة بصوت واقعي.")

    assets = load_project_assets()

    if "robot_messages" not in st.session_state:
        welcome_text = (
            "أهلاً بك في منظومة التسعير الذكي وحساب الكميات الإنشائية. "
            "يمكنك التحدث معي بالصوت أو إدخال رمز العنصر والأبعاد والمحافظة وسنة التنبؤ وسأحسب لك كل التفاصيل فوراً."
        )
        st.session_state.robot_messages = [
            {"role": "assistant", "content": welcome_text, "spoken": welcome_text}
        ]

    # إعدادات الصوت في أعلى الواجهة
    col_v1, col_v2 = st.columns([2, 1])
    with col_v1:
        voice_label = st.selectbox(
            "اختر نبرة صوت الروبوت:",
            options=[
                "صوت عراقي رجالي واقعي (باسل)",
                "صوت عراقي نسائي واقعي (رنا)",
            ],
            index=0,
        )
        voice_id = "ar-IQ-BasselNeural" if "باسل" in voice_label else "ar-IQ-RanaNeural"
    with col_v2:
        auto_speak = st.toggle("تشغيل النطق الصوتي تلقائياً 🔊", value=True)

    # تبويبان: إدخال بالرمز والأبعاد يدوياً + إدخال صوتي ومحادثة حرة
    tab_form, tab_voice_chat = st.tabs(["📐 إدخال الرمز والأبعاد يدوياً", "🎙️ التحدث بالصوت أو الكتابة الحرة"])

    # --- التبويب الأول: إدخال الرمز والأبعاد والمواصفات بدقة ---
    with tab_form:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            el_code = st.text_input("رمز العنصر (مثل C1, B1, S1, F1):", value="C1")
        with c2:
            el_count = st.number_input("العدد:", min_value=1, max_value=1000, value=1, step=1)
        with c3:
            el_grade = st.selectbox("عيار الخرسانة:", ["C20", "C25", "C30", "C35", "C40"], index=2)
        with c4:
            el_year = st.selectbox("سنة التنبؤ:", [2026, 2027, 2028, 2029, 2030], index=0)

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            el_len = st.number_input("الطول (متر):", min_value=0.05, max_value=500.0, value=0.40, step=0.05)
        with d2:
            el_wid = st.number_input("العرض / السمك (متر):", min_value=0.05, max_value=500.0, value=0.40, step=0.05)
        with d3:
            el_hgt = st.number_input("الارتفاع / العمق (متر):", min_value=0.05, max_value=500.0, value=3.50, step=0.10)
        with d4:
            el_gov = st.selectbox("المحافظة:", list(DEFAULT_GOV_FACTORS.keys()), index=0)

        if st.button("🚀 احسب الكميات والسعر وانطق النتيجة", type="primary", use_container_width=True):
            res = run_full_engineering_analysis(
                code=el_code.strip() or "C1",
                length=el_len,
                width=el_wid,
                height=el_hgt,
                count=int(el_count),
                grade=el_grade,
                governorate=el_gov,
                year=int(el_year),
                assets=assets,
            )
            written, spoken = format_spoken_and_written_report(res)
            user_summary = (
                f"احسب العنصر **{res['code']}** (العدد: {res['count']}) بأبعاد `{res['dimensions']}`، "
                f"عيار `{res['grade']}`، في محافظة **{res['governorate']}** لسنة **{res['year']}**."
            )
            st.session_state.robot_messages.append({"role": "user", "content": user_summary})
            st.session_state.robot_messages.append({"role": "assistant", "content": written, "spoken": spoken})

    # --- التبويب الثاني: التحدث بالصوت أو الكتابة الحرة ---
    with tab_voice_chat:
        st.info(
            "💡 **أمثلة لما يمكنك قوله أو كتابته:**\n"
            "- *احسب عمود C1 أبعاده 0.4 في 0.5 ارتفاع 3.5 عدد 4 في بغداد سنة 2027 عيار C30*\n"
            "- *سقف S1 أبعاده 10 في 12 سمك 0.2 في البصرة سنة 2028*"
        )

        # زر التسجيل الصوتي المدمج في Streamlit
        if hasattr(st, "audio_input"):
            recorded_audio = st.audio_input("اضغط على المايكروفون وتحدث بأمرك الهندسي:")
            if recorded_audio is not None:
                audio_id = hash(recorded_audio.getvalue())
                if st.session_state.get("last_audio_id") != audio_id:
                    st.session_state.last_audio_id = audio_id
                    with st.spinner("جارٍ تحليل صوتك وفهم المعطيات الهندسية..."):
                        recognized_text = transcribe_audio_input(recorded_audio.getvalue())
                    if recognized_text:
                        st.success(f"تم سماع: **{recognized_text}**")
                        st.session_state.pending_command = recognized_text
                    else:
                        st.warning("لم يتم التقاط النص صوتياً (قد يكون الإنترنت مفصولاً)؛ يمكنك كتابة الأمر في الخانة أدناه.")

        typed_command = st.chat_input("اكتب طلبك الهندسي هنا (مثل: جسر B1 أبعاده 5 في 0.3 في 0.6 النجف 2027)...")
        command_to_process = typed_command or st.session_state.pop("pending_command", None)

        if command_to_process:
            st.session_state.robot_messages.append({"role": "user", "content": command_to_process})
            parsed = parse_engineering_command(command_to_process)

            if parsed["length"] is not None and parsed["width"] is not None and parsed["height"] is not None:
                res = run_full_engineering_analysis(
                    code=parsed["code"],
                    length=parsed["length"],
                    width=parsed["width"],
                    height=parsed["height"],
                    count=parsed["count"],
                    grade=parsed["grade"],
                    governorate=parsed["governorate"],
                    year=parsed["year"],
                    assets=assets,
                )
                written, spoken = format_spoken_and_written_report(res)
            else:
                written = (
                    f"تم التعرف على العنصر **{parsed['element_type']}** (`{parsed['code']}`) في محافظة **{parsed['governorate']}** لسنة **{parsed['year']}**، "
                    f"لكنني أحتاج إلى **الأبعاد الثلاثة (الطول، العرض، الارتفاع)** لإكمال الحساب. "
                    f"اكتب الأبعاد الثلاثة الآن (مثلاً: `0.4 في 0.4 في 3.5`) أو أدخلها في تبويب **إدخال الرمز والأبعاد يدوياً**."
                )
                spoken = (
                    f"تم التعرف على {parsed['element_type']} في محافظة {parsed['governorate']} لسنة {parsed['year']}. "
                    f"يرجى تزويدي بالأبعاد الثلاثة الطول والعرض والارتفاع لإكمال الحساب والتسعير."
                )

            st.session_state.robot_messages.append({"role": "assistant", "content": written, "spoken": spoken})

    # --- عرض سجل المحادثة وتشغيل الصوت الواقعي لآخر رد ---
    st.divider()
    for idx, msg in enumerate(st.session_state.robot_messages):
        with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👷"):
            st.markdown(msg["content"])
            # تشغيل الصوت تلقائياً لآخر رسالة من الروبوت
            if msg["role"] == "assistant" and idx == len(st.session_state.robot_messages) - 1 and auto_speak:
                spoken_text = msg.get("spoken", msg["content"])
                audio_bytes, mime_type, engine_label = generate_realistic_voice(spoken_text, voice_id=voice_id)
                if audio_bytes:
                    st.audio(audio_bytes, format=mime_type, autoplay=True)
                    st.caption(f"🔊 وضع الصوت النشط: {engine_label}")
