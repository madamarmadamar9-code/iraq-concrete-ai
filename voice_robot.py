import os
import re
import io
import math
import base64
import asyncio
import tempfile
import threading
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components


# ==============================================================================
# 1. محوّل الأرقام إلى كلمات عربية طبيعية (لينطق الروبوت الرقم كاملاً لا رقماً رقماً)
# ==============================================================================
def _under_1000_to_arabic(n: int) -> str:
    ones = ["", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"]
    teens = [
        "عشرة", "إحدى عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر",
        "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر"
    ]
    tens = ["", "", "عشرين", "ثلاثين", "أربعين", "خمسين", "ستين", "سبعين", "ثمانين", "تسعين"]
    hundreds = ["", "مية", "ميتين", "ثلاثمية", "أربعمية", "خمسمية", "ستمية", "سبعمية", "ثمنمية", "تسعمية"]

    parts = []
    h = n // 100
    rem = n % 100
    if h > 0:
        parts.append(hundreds[h])

    if rem > 0:
        if rem < 10:
            parts.append(ones[rem])
        elif rem < 20:
            parts.append(teens[rem - 10])
        else:
            t = rem // 10
            o = rem % 10
            if o > 0:
                parts.append(f"{ones[o]} و{tens[t]}")
            else:
                parts.append(tens[t])

    return " و".join(parts)


def number_to_arabic_speech(value: float | int) -> str:
    try:
        val = round(float(value), 2)
    except Exception:
        return str(value)

    if val < 0:
        return "سالب " + number_to_arabic_speech(abs(val))

    int_part = int(val)
    frac_part = int(round((val - int_part) * 100))
    if frac_part == 100:
        int_part += 1
        frac_part = 0

    if int_part == 0:
        int_words = "صفر"
    else:
        chunks = []
        billions = int_part // 1_000_000_000
        millions = (int_part % 1_000_000_000) // 1_000_000
        thousands = (int_part % 1_000_000) // 1_000
        rest = int_part % 1_000

        if billions > 0:
            if billions == 1:
                chunks.append("مليار")
            elif billions == 2:
                chunks.append("مليارين")
            elif 3 <= billions <= 10:
                chunks.append(f"{_under_1000_to_arabic(billions)} مليارات")
            else:
                chunks.append(f"{_under_1000_to_arabic(billions)} مليار")

        if millions > 0:
            if millions == 1:
                chunks.append("مليون")
            elif millions == 2:
                chunks.append("مليونين")
            elif 3 <= millions <= 10:
                chunks.append(f"{_under_1000_to_arabic(millions)} ملايين")
            else:
                chunks.append(f"{_under_1000_to_arabic(millions)} مليون")

        if thousands > 0:
            if thousands == 1:
                chunks.append("ألف")
            elif thousands == 2:
                chunks.append("ألفين")
            elif 3 <= thousands <= 10:
                chunks.append(f"{_under_1000_to_arabic(thousands)} آلاف")
            else:
                chunks.append(f"{_under_1000_to_arabic(thousands)} ألف")

        if rest > 0:
            chunks.append(_under_1000_to_arabic(rest))

        int_words = " و".join(chunks)

    if frac_part == 0:
        return int_words
    if frac_part == 50:
        return "نص" if int_part == 0 else f"{int_words} ونص"
    if frac_part % 10 == 0:
        tenths_word = _under_1000_to_arabic(frac_part // 10)
        return f"{tenths_word} بالعشرة" if int_part == 0 else f"{int_words} فاصلة {tenths_word}"

    hundredths_word = _under_1000_to_arabic(frac_part)
    return f"{hundredths_word} بالمية" if int_part == 0 else f"{int_words} فاصلة {hundredths_word}"


def symbol_to_arabic_speech(symbol: str) -> str:
    m = re.match(r"^([A-Za-z]+)(\d+)$", symbol.strip())
    if not m:
        return symbol
    letters, digits = m.group(1).upper(), int(m.group(2))
    return f"{' '.join(letters)} {number_to_arabic_speech(digits)}"


# ==============================================================================
# 2. محرك الصوت الهادئ والواقعي (صوت عراقي بشري + تشغيل فوري بدون واجهة بصمة)
# ==============================================================================
def generate_realistic_voice(text: str, voice_id: str = "ar-IQ-BasselNeural") -> tuple[bytes | None, str]:
    clean_text = re.sub(r"[*#_`~>|]", " ", str(text))
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    # المحاولة الأولى: صوت عراقي بشري هادئ وواضح (Edge Neural TTS)
    try:
        import edge_tts

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp_path = tmp.name

        async def _synthesize():
            communicate = edge_tts.Communicate(clean_text, voice_id, rate="-8%", pitch="-2Hz")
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
            return audio_data, "audio/mp3"
    except Exception:
        pass

    # المحاولة الثانية: صوت محلي يعمل بدون إنترنت (Offline Local)
    try:
        import pyttsx3

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp_path = tmp.name

        engine = pyttsx3.init()
        engine.setProperty("rate", 140)
        engine.save_to_file(clean_text, tmp_path)
        engine.runAndWait()

        with open(tmp_path, "rb") as f:
            audio_data = f.read()
        os.remove(tmp_path)
        if audio_data:
            return audio_data, "audio/wav"
    except Exception:
        pass

    return None, ""


def play_voice_directly(audio_bytes: bytes, mime_type: str):
    b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    components.html(
        f"""
        <audio autoplay style="display:none;">
            <source src="data:{mime_type};base64,{b64_audio}" type="{mime_type}">
        </audio>
        """,
        height=0,
    )


# ==============================================================================
# 3. محرك تحويل الصوت إلى نص (Speech-to-Text)
# ==============================================================================
def transcribe_audio_input(audio_bytes: bytes) -> str:
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language="ar-IQ")
    except Exception:
        return ""


# ==============================================================================
# 4. القوائم القياسية المطابقة تماماً لتطبيق الدليل القياسي العراقي
# ==============================================================================
ROBOT_ITEMS = [
    "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]",
    "الأسس المسلحة (Reinforced Foundations) [1:2:4]",
    "الأعمدة الخرسانية المسلحة (RC Columns)",
    "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)",
    "أعمال البناء بالطابوق / البلوك (Masonry Walls)",
    "أعمال حديد التسليح والشيلمان (Reinforcement Steel)",
    "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)",
    "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)",
    "أعمال الأرضيات والسيراميك والمرمر (Flooring)",
    "الأعمال الترابية والحفريات والدفن (Earthworks)"
]

ITEM_CODE_MAP = {
    "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]": 1,
    "الأسس المسلحة (Reinforced Foundations) [1:2:4]": 2,
    "الأعمدة الخرسانية المسلحة (RC Columns)": 3,
    "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)": 3,
    "أعمال البناء بالطابوق / البلوك (Masonry Walls)": 4,
    "أعمال حديد التسليح والشيلمان (Reinforcement Steel)": 5,
    "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)": 6,
    "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)": 7,
    "أعمال الأرضيات والسيراميك والمرمر (Flooring)": 8,
    "الأعمال الترابية والحفريات والدفن (Earthworks)": 9
}

EN_ITEM_MAP = {
    "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]": "Foundation Blinding Concrete",
    "الأسس المسلحة (Reinforced Foundations) [1:2:4]": "Reinforced Concrete Footings",
    "الأعمدة الخرسانية المسلحة (RC Columns)": "RC Columns (Formwork & Cast)",
    "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)": "RC Slabs & Beams",
    "أعمال البناء بالطابوق / البلوك (Masonry Walls)": "Brick / Block Masonry Wall",
    "أعمال حديد التسليح والشيلمان (Reinforcement Steel)": "Reinforcement Rebar Steel",
    "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)": "Road Asphalt & Sub-base",
    "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)": "Finishing, Plaster & Painting",
    "أعمال الأرضيات والسيراميك والمرمر (Flooring)": "Ceramic & Marble Flooring",
    "الأعمال الترابية والحفريات والدفن (Earthworks)": "Earthworks & Backfill"
}

GRADE_PRESETS = {
    "C15/C16 (1:3:6)": (200.0, 0.450, 0.900),
    "C20 (1:2:4)": (300.0, 0.420, 0.840),
    "C25 (1:1.5:3)": (400.0, 0.410, 0.820),
    "C30 (1:1.4:2.8)": (430.0, 0.400, 0.800),
    "C35 (1:1.25:2.5)": (452.0, 0.390, 0.780),
    "C40 (1:1.15:2.3)": (476.0, 0.380, 0.750),
    "C45 (1:1:2)": (505.0, 0.360, 0.720),
}


# ==============================================================================
# 5. محلل الأوامر الصوتية والكتابية الذكي
# ==============================================================================
def parse_voice_engineering_command(text: str, gov_names: list[str]) -> dict:
    parsed = {
        "symbol": "C1",
        "item": "الأعمدة الخرسانية المسلحة (RC Columns)",
        "grade": "C25 (1:1.5:3)",
        "gov": "بغداد" if "بغداد" in gov_names else gov_names[0],
        "year": 2026,
        "month": 11,
        "count": 1,
        "length": None,
        "width": None,
        "thickness_cm": None,
    }

    sym_match = re.search(r"\b([A-Za-z]\d+)\b", text)
    if sym_match:
        parsed["symbol"] = sym_match.group(1).upper()

    if any(w in text for w in ["غير مسلحة", "تعمية", "نظافة", "1-1"]):
        parsed["item"] = "الأسس - صب خرسانة غير مسلحة (1-1) [1:3:6]"
    elif any(w in text for w in ["اساس", "أساس", "أسس", "قاعدة", "قواعد"]):
        parsed["item"] = "الأسس المسلحة (Reinforced Foundations) [1:2:4]"
    elif any(w in text for w in ["عمود", "اعمدة", "أعمدة"]):
        parsed["item"] = "الأعمدة الخرسانية المسلحة (RC Columns)"
    elif any(w in text for w in ["سقف", "سقوف", "جسر", "جسور", "بلاطة"]):
        parsed["item"] = "السقوف والجسور الخرسانية المسلحة (RC Slabs & Beams)"
    elif any(w in text for w in ["طابوق", "بلوك", "بناء", "جدار", "ثرمستون"]):
        parsed["item"] = "أعمال البناء بالطابوق / البلوك (Masonry Walls)"
    elif any(w in text for w in ["حديد", "تسليح", "شيش", "شيلمان"]):
        parsed["item"] = "أعمال حديد التسليح والشيلمان (Reinforcement Steel)"
    elif any(w in text for w in ["طريق", "طرق", "تبليط", "اسفلت", "أسفلت"]):
        parsed["item"] = "أعمال الطرق والتبليط الأسفلتي (Asphalt & Sub-base)"
    elif any(w in text for w in ["انهاء", "إنهاء", "لبخ", "بياض", "جص", "صبغ"]):
        parsed["item"] = "أعمال الإنهاء واللياسة والأصباغ (Plaster & Paint)"
    elif any(w in text for w in ["ارضيات", "أرضيات", "سيراميك", "مرمر", "كاشي"]):
        parsed["item"] = "أعمال الأرضيات والسيراميك والمرمر (Flooring)"
    elif any(w in text for w in ["ترابية", "حفر", "حفريات", "دفن", "سبيس"]):
        parsed["item"] = "الأعمال الترابية والحفريات والدفن (Earthworks)"

    g_match = re.search(r"\b[Cc](15|16|20|25|30|35|40|45)\b", text)
    if g_match:
        code_g = g_match.group(1)
        for k in GRADE_PRESETS.keys():
            if code_g in k:
                parsed["grade"] = k
                break

    y_match = re.search(r"\b(202[6-9]|2030)\b", text)
    if y_match:
        parsed["year"] = int(y_match.group(1))

    for g in gov_names:
        if g in text:
            parsed["gov"] = g
            break

    c_match = re.search(r"(?:عدد|العدد)\s*(\d+)", text)
    if c_match:
        parsed["count"] = max(1, int(c_match.group(1)))

    cleaned = re.sub(r"\b[A-Za-z]\d+\b", "", text)
    cleaned = re.sub(r"\b20\d{2}\b", "", cleaned)
    if c_match:
        cleaned = cleaned.replace(c_match.group(0), "")

    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", cleaned)]
    if len(nums) >= 3:
        parsed["length"] = nums[0]
        parsed["width"] = nums[1]
        third = nums[2]
        parsed["thickness_cm"] = third * 100.0 if third <= 10.0 else third
    elif len(nums) == 2:
        parsed["length"] = nums[0]
        parsed["width"] = nums[1]
        parsed["thickness_cm"] = 15.0

    return parsed


# ==============================================================================
# 6. محرك الحسابات المطابق 100% لمعادلات الدليل القياسي العراقي في التطبيق
# ==============================================================================
def calculate_with_app_engine(
    symbol: str,
    item_choice: str,
    grade_choice: str,
    gov_name: str,
    year: int,
    month: int,
    origin_choice: str,
    profit_pct: int,
    apply_transport: bool,
    count_num: int,
    length_m: float,
    width_m: float,
    thickness_cm: float,
    ai_bundle: dict,
    timeline_df: pd.DataFrame,
    gov_df: pd.DataFrame,
    origin_multipliers: dict,
) -> dict:
    sub_m = timeline_df[(timeline_df['Year'] == year) & (timeline_df['Month'] == month)]
    row_m = sub_m.iloc[0] if len(sub_m) > 0 else timeline_df.iloc[0]

    sub_g = gov_df[gov_df['Governorate'] == gov_name]
    gov_row = sub_g.iloc[0] if len(sub_g) > 0 else gov_df.iloc[0]

    t_factor = float(gov_row["Transport_Factor"]) if apply_transport else 1.00
    o_factor = origin_multipliers.get(origin_choice, 1.00)

    p_cement_ord = float(row_m["Cement_Ord_Ton"]) * t_factor * (1.0 if "عراقي" in origin_choice else 1.08)
    p_cement_res = float(row_m["Cement_Res_Ton"]) * t_factor * (1.0 if "عراقي" in origin_choice else 1.25)
    p_sand       = float(row_m["Sand_m3"]) * t_factor
    p_gravel     = float(row_m["Gravel_m3"]) * t_factor
    p_brick_ord  = float(row_m["Brick_Ord_1000"]) * t_factor
    p_rebar      = float(row_m["Rebar_Ton"]) * t_factor * (1.0 if "عراقي" in origin_choice else 1.06)
    p_gypsum     = float(row_m["Gypsum_Ton"]) * t_factor
    p_ceramic    = float(row_m["Ceramic_m2"]) * o_factor
    p_asphalt    = float(row_m["Asphalt_Ton"]) * t_factor
    p_paint      = float(row_m["Paint_Liter"]) * o_factor
    p_wood       = float(row_m["Wood_m3"]) * o_factor

    years_diff = year - 2026
    wage_inflation = 1.025 ** years_diff
    w_skilled   = float(gov_row["Skilled"]) * wage_inflation
    w_semi      = float(gov_row["Semi_Skilled"]) * wage_inflation
    w_unskilled = float(gov_row["Unskilled"]) * wage_inflation
    w_engineer  = float(gov_row["Engineer"]) * wage_inflation
    w_admin     = float(gov_row["Admin"]) * wage_inflation
    w_guard     = float(gov_row["Guard"]) * wage_inflation

    net_area_m2 = count_num * length_m * width_m
    vol_m3 = net_area_m2 * (thickness_cm / 100.0)

    c_kg_net, s_m3_net, g_m3_net = GRADE_PRESETS.get(grade_choice, (400.0, 0.410, 0.820))
    unit_label = "م³"
    final_qty = vol_m3
    mat_cost = 0.0
    labor_cost = 0.0
    crew_days = 1
    details_list = []
    is_concrete = False

    if "خرسانة" in item_choice or "الأسس" in item_choice or "الأعمدة" in item_choice or "السقوف" in item_choice:
        is_concrete = True
        unit_label = "م³"
        final_qty = vol_m3

        if "الأعمدة" in item_choice:
            fw_ratio, fw_reuse, fw_prod, fw_unskilled = 8.80, 10.0, 12.0, 2
        elif "السقوف" in item_choice:
            fw_ratio, fw_reuse, fw_prod, fw_unskilled = 8.25, 10.0, 10.0, 1
        elif "الأسس المسلحة" in item_choice:
            fw_ratio, fw_reuse, fw_prod, fw_unskilled = 2.75, 12.0, 10.0, 2
        else:
            fw_ratio, fw_reuse, fw_prod, fw_unskilled = 2.75, 12.0, 10.0, 2

        tot_cement_ton = (final_qty * c_kg_net / 1000.0) * 1.05
        tot_sand_m3    = (final_qty * s_m3_net) * 1.08
        tot_gravel_m3  = (final_qty * g_m3_net) * 1.08

        fw_area_m2  = final_qty * fw_ratio
        tot_wood_m3 = (fw_area_m2 * 0.025) / fw_reuse

        fw_days   = max(1, math.ceil(fw_area_m2 / fw_prod)) if fw_area_m2 > 0 else 0
        pour_days = max(1, math.ceil(final_qty / 160.0))
        crew_days = max(1, fw_days + pour_days)

        equip_cost = crew_days * 65000.0
        mat_cost = (tot_cement_ton * p_cement_res) + (tot_sand_m3 * p_sand) + (tot_gravel_m3 * p_gravel) + (tot_wood_m3 * p_wood) + equip_cost

        sk_days = fw_days + pour_days
        semi_days = pour_days
        un_days = (fw_days * fw_unskilled) + (pour_days * 5)
        labor_cost = (sk_days * w_skilled) + (semi_days * w_semi) + (un_days * w_unskilled)

        details_list = [
            f"السمنت المقاوم: **{tot_cement_ton:.2f} طن** ({math.ceil(tot_cement_ton * 20)} كيس)",
            f"الرمل: **{tot_sand_m3:.2f} م³** | الحصى: **{tot_gravel_m3:.2f} م³**",
            f"القالب الخشبي: **{fw_area_m2:.1f} م²** | مدة التنفيذ: **{crew_days} يوم**"
        ]
    elif "الطابوق" in item_choice:
        if thickness_cm >= 20:
            unit_label = "م³"
            final_qty = vol_m3
            tot_bricks = math.ceil(final_qty * 441.0 * 1.05)
            tot_cem = final_qty * 0.0945 * 1.05
            tot_snd = final_qty * 0.248 * 1.08
            crew_days = max(1, math.ceil(final_qty / 3.5))
            un_cnt = 5
        else:
            unit_label = "م²"
            final_qty = net_area_m2
            tot_bricks = math.ceil(final_qty * 55.0 * 1.05)
            tot_cem = final_qty * 0.012 * 1.05
            tot_snd = final_qty * 0.0315 * 1.08
            crew_days = max(1, math.ceil(final_qty / 15.0))
            un_cnt = 3
        mat_cost = (tot_bricks * (p_brick_ord / 1000.0)) + (tot_cem * p_cement_ord) + (tot_snd * p_sand) + (crew_days * 15000.0)
        labor_cost = crew_days * (w_skilled + un_cnt * w_unskilled)
        details_list = [
            f"عدد الطابوق: **{tot_bricks:,} طابوقة**",
            f"السمنت العادي: **{tot_cem:.2f} طن** | الرمل: **{tot_snd:.2f} م³**"
        ]
    elif "حديد" in item_choice:
        unit_label = "طن"
        kg_per_m = (16 ** 2) / 162.0
        tot_ton = ((count_num * length_m * kg_per_m) / 1000.0) * 1.05
        final_qty = round(tot_ton, 3)
        mat_cost = (tot_ton * p_rebar) + (tot_ton * 11.0 * 2000.0)
        crew_days = max(1, math.ceil(tot_ton / 0.5))
        labor_cost = crew_days * (w_skilled + 4 * w_unskilled)
        details_list = [f"الوزن الكلي للحديد: **{final_qty:.3f} طن**"]
    elif "الطرق" in item_choice:
        unit_label = "م²"
        final_qty = net_area_m2
        asphalt_ton = vol_m3 * 2.35 * 1.03
        crew_days = max(1, math.ceil(final_qty / 200.0))
        mat_cost = (asphalt_ton * p_asphalt) + (crew_days * 180000.0)
        labor_cost = crew_days * (2 * w_skilled + 4 * w_unskilled)
        details_list = [f"الكونكريت الأسفلتي: **{asphalt_ton:.2f} طن**"]
    elif "الإنهاء" in item_choice:
        unit_label = "م²"
        final_qty = net_area_m2
        gypsum_ton = final_qty * 0.025 * 1.08
        crew_days = max(1, math.ceil(final_qty / 18.0))
        mat_cost = (gypsum_ton * p_gypsum) + (crew_days * 12000.0)
        labor_cost = crew_days * (w_skilled + 2 * w_unskilled)
        details_list = [f"الجص والبورك: **{gypsum_ton:.2f} طن**"]
    elif "الأرضيات" in item_choice:
        unit_label = "م²"
        final_qty = net_area_m2
        tile_m2 = final_qty * 1.08
        cem_ton = final_qty * 0.018 * 1.05
        snd_m3 = final_qty * 0.060 * 1.08
        crew_days = max(1, math.ceil(final_qty / 12.0))
        mat_cost = (tile_m2 * p_ceramic) + (cem_ton * p_cement_ord) + (snd_m3 * p_sand) + (crew_days * 10000.0)
        labor_cost = crew_days * (w_skilled + 3 * w_unskilled)
        details_list = [f"السيراميك: **{tile_m2:.2f} م²** | السمنت: **{cem_ton:.2f} طن**"]
    else:
        unit_label = "م³"
        final_qty = vol_m3
        loose_m3 = final_qty * 1.20
        crew_days = max(1, math.ceil(final_qty / 160.0))
        mat_cost = (loose_m3 * p_sand * 0.70) + (crew_days * 75000.0)
        labor_cost = crew_days * (3 * w_unskilled)
        details_list = [f"التراب النظيف / السبيس المفكك: **{loose_m3:.2f} م³**"]

    supervision_cost = crew_days * (w_engineer + w_admin + w_guard)
    direct_cost = mat_cost + labor_cost + supervision_cost
    profit_amount = direct_cost * (profit_pct / 100.0)
    total_price = direct_cost + profit_amount
    unit_price = total_price / final_qty if final_qty > 0 else 0.0

    ic_val = ITEM_CODE_MAP.get(item_choice, 3)
    ai_unit_pred = unit_price
    if ai_bundle and "model" in ai_bundle and "features" in ai_bundle:
        try:
            ai_df = pd.DataFrame([{
                'Item_Code': ic_val,
                'Cement_Ord_Ton': p_cement_ord,
                'Cement_Res_Ton': p_cement_res,
                'Sand_Price_m3': p_sand,
                'Gravel_Price_m3': p_gravel,
                'Brick_Price_1000': p_brick_ord,
                'Rebar_Price_Ton': p_rebar,
                'Asphalt_Price_Ton': p_asphalt,
                'Gypsum_Price_Ton': p_gypsum,
                'Ceramic_Price_m2': p_ceramic,
                'Paint_Price_Liter': p_paint,
                'Wood_Price_m3': p_wood,
                'Skilled_Worker_Wage': w_skilled,
                'Semi_Skilled_Wage': w_semi,
                'Unskilled_Worker_Wage': w_unskilled,
                'Engineer_Wage': w_engineer,
                'Admin_Wage': w_admin,
                'Guard_Wage': w_guard,
                'Profit_Margin': profit_pct / 100.0
            }])
            ai_unit_pred = float(ai_bundle["model"].predict(ai_df[ai_bundle["features"]])[0])
            if is_concrete and ic_val in (1, 2, 3):
                base_mix_map = {1: (200.0, 0.450, 0.900), 2: (300.0, 0.420, 0.840), 3: (400.0, 0.410, 0.820)}
                bc, bs, bg = base_mix_map[ic_val]
                diff_mat = (((c_kg_net - bc) / 1000.0) * 1.05 * p_cement_res + (s_m3_net - bs) * 1.08 * p_sand + (g_m3_net - bg) * 1.08 * p_gravel)
                ai_unit_pred += diff_mat * (1.0 + profit_pct / 100.0)
        except Exception:
            ai_unit_pred = unit_price

    return {
        "symbol": symbol.upper(),
        "item": item_choice,
        "grade": grade_choice,
        "gov": gov_name,
        "year": year,
        "month": month,
        "count": count_num,
        "length": length_m,
        "width": width_m,
        "thickness_cm": thickness_cm,
        "net_area_m2": round(net_area_m2, 2),
        "unit": unit_label,
        "qty": round(final_qty, 2),
        "unit_price": round(unit_price, 0),
        "ai_unit_price": round(ai_unit_pred, 0),
        "mat_cost": round(mat_cost, 0),
        "labor_cost": round(labor_cost, 0),
        "sup_cost": round(supervision_cost, 0),
        "total_price": round(total_price, 0),
        "crew_days": crew_days,
        "details": details_list,
    }


def build_natural_spoken_speech(res: dict) -> str:
    item_clean = res["item"].split("(")[0].strip()
    sym_spoken = symbol_to_arabic_speech(res["symbol"])
    year_words = number_to_arabic_speech(int(res["year"]))
    qty_words = number_to_arabic_speech(res["qty"])
    unit_spoken = "متر مكعب" if res["unit"] == "م³" else ("متر مربع" if res["unit"] == "م²" else "طن")
    unit_price_words = number_to_arabic_speech(int(round(res["unit_price"])))
    total_price_words = number_to_arabic_speech(int(round(res["total_price"])))

    return (
        f"أهلاً بكم. تم إكمال التحليل الهندسي والتسعير القياسي للعنصر {sym_spoken}، "
        f"لفقرة {item_clean} في محافظة {res['gov']}، لسنة {year_words}. "
        f"الكمية الهندسية المحسوبة هي {qty_words} {unit_spoken}. "
        f"وسعر الوحدة القياسي يبلغ {unit_price_words} دينار عراقي. "
        f"وبذلك تكون الكلفة الإجمالية التقديرية للفقرة {total_price_words} دينار عراقي."
    )


# ==============================================================================
# 7. واجهة المهندس الصوتي الذكي (واجهة تنفيذية منظمة بدون بصمة صوتية)
# ==============================================================================
def render_voice_robot_interface(
    ai_bundle=None,
    timeline_df=None,
    gov_df=None,
    origin_multipliers=None,
):
    st.markdown("## 🤖 المهندس الصوتي الذكي للتسعير الهندسي والتنبؤ (2026 - 2030)")
    st.caption("أدخل أبعاد العنصر أو تحدّث بالصوت ليقوم المهندس الذكي بالحساب الفوري ونطق النتيجة بصوت طبيعي وواضح.")

    if origin_multipliers is None:
        origin_multipliers = {
            "عراقي المنشأ (السعر القياسي للنشرة)": 1.00,
            "عربي المنشأ": 1.18,
            "أجنبي المنشأ (تركي/إيراني/مستورد)": 1.32,
        }

    gov_names = gov_df["Governorate"].tolist() if gov_df is not None else ["بغداد", "المثنى", "البصرة", "النجف", "كربلاء", "أربيل"]

    if "boq_list" not in st.session_state:
        st.session_state.boq_list = []
    if "robot_should_speak" not in st.session_state:
        st.session_state.robot_should_speak = False

    # شريط اختيار الصوت
    v_col1, v_col2 = st.columns([2, 1])
    with v_col1:
        voice_choice = st.selectbox(
            "🎙️ اختيار نبرة صوت المهندس:",
            options=[
                "صوت عراقي رجالي هادئ (المهندس باسل)",
                "صوت عراقي نسائي هادئ (المهندسة رنا)",
            ],
            index=0,
        )
        voice_id = "ar-IQ-BasselNeural" if "باسل" in voice_choice else "ar-IQ-RanaNeural"
    with v_col2:
        st.write("")
        auto_speak = st.checkbox("تفعيل النطق الصوتي الفوري 🔊", value=True)

    tab_direct, tab_voice = st.tabs([
        "📐 إدخال الأبعاد والمواصفات (حساب ونطق فوري)",
        "🎙️ التحدث بالمايكروفون أو الأمر السريع"
    ])

    # --- التبويب الأول: إدخال مباشر للأبعاد ---
    with tab_direct:
        r_c1, r_c2, r_c3 = st.columns([1, 2, 1.2])
        with r_c1:
            el_symbol = st.text_input("رمز العنصر / الجزء:", value="C1")
        with r_c2:
            el_item = st.selectbox("الفقرة الإنشائية (الدليل القياسي):", options=ROBOT_ITEMS, index=2)
        with r_c3:
            el_grade = st.selectbox("فئة مقاومة الخرسانة:", options=list(GRADE_PRESETS.keys()), index=2)

        r_l1, r_l2, r_l3, r_l4 = st.columns(4)
        with r_l1:
            default_g = gov_names.index("المثنى") if "المثنى" in gov_names else 0
            el_gov = st.selectbox("المحافظة (18 محافظة):", options=gov_names, index=default_g)
        with r_l2:
            el_year = st.selectbox("سنة التنبؤ:", options=[2026, 2027, 2028, 2029, 2030], index=0)
        with r_l3:
            el_month = st.selectbox("الشهر:", options=list(range(1, 13)), index=10)
        with r_l4:
            el_profit = st.slider("نسبة الأرباح (%):", min_value=20, max_value=25, value=20)

        r_d1, r_d2, r_d3, r_d4 = st.columns(4)
        with r_d1:
            el_count = st.number_input("العدد:", min_value=1, max_value=1000, value=1, step=1)
        with r_d2:
            el_len = st.number_input("الطول (متر):", min_value=0.1, max_value=500.0, value=0.40, step=0.10)
        with r_d3:
            el_wid = st.number_input("العرض / الارتفاع (متر):", min_value=0.1, max_value=500.0, value=0.50, step=0.10)
        with r_d4:
            el_thk = st.number_input("السمك / الارتفاع (سم):", min_value=0.5, max_value=5000.0, value=350.0, step=5.0)

        if st.button("🚀 احسب وانطق التقرير الهندسي الآن"):
            res = calculate_with_app_engine(
                symbol=el_symbol.strip() or "C1",
                item_choice=el_item,
                grade_choice=el_grade,
                gov_name=el_gov,
                year=int(el_year),
                month=int(el_month),
                origin_choice="عراقي المنشأ (السعر القياسي للنشرة)",
                profit_pct=int(el_profit),
                apply_transport=False,
                count_num=int(el_count),
                length_m=float(el_len),
                width_m=float(el_wid),
                thickness_cm=float(el_thk),
                ai_bundle=ai_bundle,
                timeline_df=timeline_df,
                gov_df=gov_df,
                origin_multipliers=origin_multipliers,
            )
            st.session_state.last_robot_result = res
            st.session_state.robot_should_speak = True

    # --- التبويب الثاني: التحدث بالمايكروفون أو كتابة أمر سريع ---
    with tab_voice:
        st.info(
            "💡 **مثال للأمر الصوتي أو الكتابي المباشر:**\n"
            "- *احسب أعمدة رمز C1 عدد 4 طول 0.4 عرض 0.5 ارتفاع 3.5 في بغداد سنة 2027 عيار C30*\n"
            "- *أسس مسلحة رمز F1 عدد 6 طول 2 عرض 2 سمك 50 في المثنى سنة 2026*"
        )

        if hasattr(st, "audio_input"):
            try:
                audio_in = st.audio_input("اضغط على المايكروفون وتحدث طلبك الهندسي:")
                if audio_in is not None:
                    a_id = hash(audio_in.getvalue())
                    if st.session_state.get("robot_last_audio") != a_id:
                        st.session_state.robot_last_audio = a_id
                        with st.spinner("جارٍ تحليل الصوت وفهم المعطيات الهندسية..."):
                            heard = transcribe_audio_input(audio_in.getvalue())
                        if heard:
                            st.success(f"تم فهم الطلب: **{heard}**")
                            st.session_state.robot_pending_cmd = heard
                        else:
                            st.warning("تعذر التقاط الصوت (تأكد من الاتصال بالإنترنت) أو اكتب طلبك في الخانة أدناه.")
            except Exception:
                pass

        free_txt = st.text_input(
            "أو اكتب طلبك الهندسي هنا:",
            placeholder="مثال: احسب أعمدة رمز C1 عدد 4 طول 0.4 عرض 0.5 ارتفاع 3.5 في بغداد سنة 2027 عيار C30",
            key="robot_free_text_input"
        )
        send_clicked = st.button("🎙️ تنفيذ ونطق النتيجة")
        cmd = (free_txt.strip() if send_clicked and free_txt.strip() else None) or st.session_state.pop("robot_pending_cmd", None)

        if cmd:
            parsed = parse_voice_engineering_command(cmd, gov_names)
            if parsed["length"] is not None and parsed["width"] is not None and parsed["thickness_cm"] is not None:
                res = calculate_with_app_engine(
                    symbol=parsed["symbol"],
                    item_choice=parsed["item"],
                    grade_choice=parsed["grade"],
                    gov_name=parsed["gov"],
                    year=parsed["year"],
                    month=parsed["month"],
                    origin_choice="عراقي المنشأ (السعر القياسي للنشرة)",
                    profit_pct=20,
                    apply_transport=False,
                    count_num=parsed["count"],
                    length_m=parsed["length"],
                    width_m=parsed["width"],
                    thickness_cm=parsed["thickness_cm"],
                    ai_bundle=ai_bundle,
                    timeline_df=timeline_df,
                    gov_df=gov_df,
                    origin_multipliers=origin_multipliers,
                )
                st.session_state.last_robot_result = res
                st.session_state.robot_should_speak = True
            else:
                st.warning(
                    f"تم التعرف على الرمز **{parsed['symbol']}** وفقرة **{parsed['item']}** في **{parsed['gov']}** ({parsed['year']})، "
                    f"يرجى ذكر الأبعاد الثلاثة (الطول والعرض والارتفاع/السمك) لإكمال الحساب."
                )

    # ==========================================================================
    # بطاقة التقرير الهندسي المنظمة (نتيجة واحدة واضحة + نطق صوتي فوري)
    # ==========================================================================
    if "last_robot_result" in st.session_state and st.session_state.last_robot_result is not None:
        lr = st.session_state.last_robot_result
        st.divider()
        st.markdown(f"### 📋 التقرير الهندسي والتسعير القياسي — عنصر `{lr['symbol']}`")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("الكمية الهندسية", f"{lr['qty']:,.2f} {lr['unit']}", f"المساحة: {lr['net_area_m2']:,.2f} م²")
        k2.metric(f"سعر الوحدة ({lr['unit']})", f"{lr['unit_price']:,.0f} د.ع")
        k3.metric("تقدير الذكاء الاصطناعي", f"{lr['ai_unit_price']:,.0f} د.ع")
        k4.metric("الكلفة الإجمالية للفقرة", f"{lr['total_price']:,.0f} د.ع")

        info_c1, info_c2 = st.columns(2)
        with info_c1:
            st.markdown(
                f"- **الفقرة الإنشائية:** {lr['item']} (`{lr['grade']}`)\n"
                f"- **المحافظة والتاريخ:** {lr['gov']} ({lr['month']}/{lr['year']})\n"
                f"- **العدد والأبعاد:** العدد `{lr['count']}` | `{lr['length']} م × {lr['width']} م × {lr['thickness_cm']} سم`"
            )
        with info_c2:
            for d in lr["details"]:
                st.markdown(f"- {d}")
            st.markdown(
                f"- **توزيع الكلف:** المواد `{lr['mat_cost']:,.0f}` | العمال `{lr['labor_cost']:,.0f}` | الإشراف `{lr['sup_cost']:,.0f}` د.ع"
            )

        # أزرار التحكم بالنتيجة الحالية
        act1, act2, act3 = st.columns(3)
        with act1:
            if st.button("➕ إضافة إلى جدول الكميات (BOQ)"):
                st.session_state.boq_list.append({
                    "ت": len(st.session_state.boq_list) + 1,
                    "الجزء الإنشائي": f"{lr['symbol']} (المهندس الذكي)",
                    "الفقرة": lr["item"],
                    "المواصفات والمقاومة": lr["grade"],
                    "نوع الفقرة_EN": EN_ITEM_MAP.get(lr["item"], "Engineering Item"),
                    "المحافظة والتاريخ": f"{lr['gov']} ({lr['month']}/{lr['year']})",
                    "العدد": lr["count"],
                    "الأبعاد": f"{lr['length']}m x {lr['width']}m x {lr['thickness_cm']}cm",
                    "المساحة (م²)": lr["net_area_m2"],
                    "الوحدة": lr["unit"],
                    "الكمية": lr["qty"],
                    "سعر الوحدة (د.ع)": lr["unit_price"],
                    "كلفة المواد (د.ع)": lr["mat_cost"],
                    "كلفة العمال (د.ع)": lr["labor_cost"],
                    "كلفة الإشراف والإدارة (د.ع)": lr["sup_cost"],
                    "المبلغ الإجمالي (دينار)": lr["total_price"],
                    "تفاصيل المواد والسيارات": " | ".join([re.sub(r'\*+', '', x) for x in lr["details"]]),
                })
                st.success(f"✅ تمت إضافة العنصر ({lr['symbol']}) إلى جدول الكميات الرسمي!")
        with act2:
            if st.button("🔊 إعادة سماع التقرير الصوتي"):
                st.session_state.robot_should_speak = True
        with act3:
            if st.button("🗑️ مسح النتيجة الحالية"):
                st.session_state.last_robot_result = None
                st.session_state.robot_should_speak = False
                st.rerun()

        # تشغيل الصوت مباشرة في الخلفية بدون إظهار شريط بصمة صوتية
        if st.session_state.robot_should_speak and auto_speak:
            spoken_script = build_natural_spoken_speech(lr)
            audio_bytes, mime_type = generate_realistic_voice(spoken_script, voice_id=voice_id)
            if audio_bytes:
                play_voice_directly(audio_bytes, mime_type)
            st.session_state.robot_should_speak = False

    # ==========================================================================
    # قسم إدارة جدول الكميات وحذف أي فقرة مباشرة من نفس الشاشة
    # ==========================================================================
    if len(st.session_state.boq_list) > 0:
        st.divider()
        st.markdown("### 📑 إدارة الفقرات المضافة إلى جدول الكميات (BOQ)")
        boq_preview = pd.DataFrame(st.session_state.boq_list)[
            ["ت", "الجزء الإنشائي", "الفقرة", "الكمية", "الوحدة", "سعر الوحدة (د.ع)", "المبلغ الإجمالي (دينار)"]
        ]
        st.dataframe(boq_preview, use_container_width=True, hide_index=True)

        del_c1, del_c2, del_c3 = st.columns([2.2, 1, 1])
        with del_c1:
            item_options = [
                f"{row['ت']} - {row['الجزء الإنشائي']} | {row['الفقرة'].split('(')[0].strip()}"
                for row in st.session_state.boq_list
            ]
            selected_to_del = st.selectbox("اختر الفقرة المراد حذفها:", options=item_options, label_visibility="collapsed")
        with del_c2:
            if st.button("🗑️ حذف الفقرة المختارة"):
                del_idx = item_options.index(selected_to_del)
                st.session_state.boq_list.pop(del_idx)
                for idx, item_row in enumerate(st.session_state.boq_list, start=1):
                    item_row["ت"] = idx
                st.rerun()
        with del_c3:
            if st.button("🧹 مسح الجدول بالكامل"):
                st.session_state.boq_list = []
                st.rerun()
