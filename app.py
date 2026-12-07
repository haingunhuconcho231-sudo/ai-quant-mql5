import os
import re
import streamlit as st
from PIL import Image

from quant_parser import parse_mt5_passview, extract_video_keyframes
from ai_brain import run_3_tier_brain, generate_bot_set

st.set_page_config(page_title="AI Quant & MQL5 Brain", layout="wide")

st.title("🧠 AI Quant & MQL5 Studio")
st.caption("Giải mã Passview/Video • Viết & Kiểm lỗi EA MQL5 • Tìm File .SET theo yêu cầu")

# --- SIDEBAR CẤU HÌNH ---
with st.sidebar:
    st.header("⚙️ Cấu hình Não bộ")
    env_key = os.environ.get("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=env_key,
        type="password",
        help="Đã tự động lấy từ Secrets nếu bạn đã cài đặt.",
    )
    model_name = st.selectbox(
        "Chọn mô hình AI",
        options=["gemini-2.5-pro", "gemini-2.5-flash"],
        index=0,
        help="gemini-2.5-pro thông minh nhất; gemini-2.5-flash nhanh và nhiều lượt miễn phí hơn.",
    )
    max_frames = st.slider("Số khung hình cắt từ Video", min_value=4, max_value=20, value=10)

# --- 2 CHẾ ĐỘ CHÍNH ---
mode_decode, mode_set = st.tabs([
    "🔬 1. Giải mã Passview / Video & Viết EA",
    "🎯 2. Tìm & Tạo File .SET theo yêu cầu"
])

# ==========================================================
# TAB 1: GIẢI MÃ PASSVIEW / VIDEO -> CODE MQL5
# ==========================================================
with mode_decode:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Tải báo cáo Passview MT5")
        passview_file = st.file_uploader(
            "Hỗ trợ .html, .htm, .csv, .txt xuất từ MT5",
            type=["html", "htm", "csv", "txt"],
            key="pv_upload",
        )
    with col2:
        st.subheader("Tải Video hoặc Ảnh Biểu đồ")
        media_files = st.file_uploader(
            "Hỗ trợ Video (.mp4, .mov) hoặc Ảnh (.png, .jpg)",
            type=["mp4", "mov", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="media_upload",
        )

    user_notes = st.text_area(
        "Ghi chú thêm cho AI (Cặp tiền, khung thời gian, điểm bạn nghi ngờ...)",
        placeholder="Ví dụ: EA chạy XAUUSD M5, nhồi lệnh khi ngược chiều 200 points...",
        height=85,
    )

    if st.button("🚀 Kích hoạt Não bộ 3 Tầng", type="primary", use_container_width=True):
        if not api_key:
            st.error("Vui lòng nhập Gemini API Key ở cột bên trái.")
            st.stop()
        if not passview_file and not media_files and not user_notes.strip():
            st.warning("Vui lòng tải lên ít nhất 1 file Passview, Video/Ảnh hoặc nhập ghi chú.")
            st.stop()

        quant_report = ""
        extracted_images = []

        with st.status("Đang xử lý dữ liệu...", expanded=True) as status:
            if passview_file is not None:
                st.write("📊 Python Quant Engine đang bóc tách Passview...")
                quant_report = parse_mt5_passview(passview_file.read(), passview_file.name)

            if media_files:
                for mf in media_files:
                    ext = mf.name.lower().split(".")[-1]
                    if ext in ["mp4", "mov"]:
                        st.write(f"🎬 OpenCV đang cắt {max_frames} khung hình từ `{mf.name}`...")
                        extracted_images.extend(extract_video_keyframes(mf.read(), max_frames=max_frames))
                    else:
                        img = Image.open(mf)
                        img.thumbnail((1280, 720))
                        extracted_images.append(img)

            try:
                result = run_3_tier_brain(
                    api_key=api_key,
                    model_name=model_name,
                    quant_report=quant_report,
                    images=extracted_images,
                    user_notes=user_notes,
                    status_callback=lambda msg: st.write(f"🧠 {msg}"),
                )
                status.update(label="✅ Hoàn tất phân tích 3 tầng!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="❌ Lỗi khi gọi AI", state="error")
                st.error(f"Chi tiết lỗi: {e}")
                st.stop()

        t1, t2, t3 = st.tabs(["📑 Đặc tả Logic", "💻 Mã nguồn MQL5 (.mq5)", "📊 Dữ liệu Python bóc tách"])
        with t1:
            st.markdown(result["strategy_spec"])
        with t2:
            final_text = result["final_output"]
            st.markdown(final_text)
            code_match = re.search(r"```(?:mql5|cpp|c)?\n(.*?)```", final_text, re.DOTALL)
            if code_match:
                st.download_button(
                    label="⬇️ Tải file mã nguồn (.mq5)",
                    data=code_match.group(1),
                    file_name="AI_Quant_EA.mq5",
                    mime="text/plain",
                    type="primary",
                )
        with t3:
            if quant_report:
                st.code(quant_report, language="text")
            if extracted_images:
                st.image(extracted_images[:6], width=260)

# ==========================================================
# TAB 2: TÌM & TẠO FILE .SET THEO YÊU CẦU
# ==========================================================
with mode_set:
    st.subheader("🎯 Thiết kế & Tối ưu Bộ thông số (.SET) theo Vốn và Rủi ro")
    st.write("Tải lên file `.set` mặc định hoặc file `.mq5` của bot (hoặc dán danh sách Input), AI sẽ tính toán bộ Set chuẩn theo đúng số vốn của bạn.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        capital = st.number_input("Số vốn ($ USD)", min_value=50.0, max_value=1000000.0, value=1000.0, step=100.0)
    with c2:
        symbol = st.text_input("Cặp tiền (Symbol)", value="XAUUSD")
    with c3:
        timeframe = st.selectbox("Khung thời gian", ["M1", "M5", "M15", "M30", "H1", "H4", "D1"], index=1)
    with c4:
        risk_style = st.selectbox(
            "Phong cách rủi ro",
            [
                "Siêu an toàn (DD < 10%, lợi nhuận 3-5%/tháng)",
                "Cân bằng (DD < 20%, lợi nhuận 8-15%/tháng)",
                "Thi quỹ Prop Firm (Max Daily DD 4%, Max DD 8%)",
                "Mạo hiểm / Đánh nhanh (Rủi ro cao)",
            ],
            index=1,
        )

    set_upload = st.file_uploader(
        "Tải lên file .set gốc hoặc file .mq5 của bot (Tùy chọn)",
        type=["set", "mq5", "txt"],
        key="set_file_upload",
    )

    bot_input_text = ""
    if set_upload is not None:
        raw_bytes = set_upload.read()
        try:
            bot_input_text = raw_bytes.decode("utf-16")
        except UnicodeDecodeError:
            bot_input_text = raw_bytes.decode("utf-8", errors="ignore")
        st.success(f"Đã đọc thành công file `{set_upload.name}` ({len(bot_input_text)} ký tự).")

    pasted_inputs = st.text_area(
        "Hoặc dán danh sách tham số (Input) của bot vào đây:",
        placeholder="Ví dụ:\nInpLot=0.01\nInpGridStep=150\nInpMultiplier=1.5\nInpTakeProfit=200",
        height=100,
    )

    custom_req = st.text_input(
        "Yêu cầu đặc biệt (Tùy chọn)",
        placeholder="Ví dụ: Chỉ chạy phiên Á, chịu được bão tin Non-Farm đi 500 pip không cháy...",
    )

    if st.button("⚡ Tính toán & Tạo File .SET", type="primary", use_container_width=True):
        if not api_key:
            st.error("Vui lòng nhập Gemini API Key ở cột bên trái.")
            st.stop()

        combined_bot_info = (bot_input_text + "\n" + pasted_inputs).strip()

        with st.spinner("🧠 Chuyên gia Risk Quant đang tính toán chịu giá và tạo file .SET..."):
            try:
                set_result = generate_bot_set(
                    api_key=api_key,
                    model_name=model_name,
                    bot_input_text=combined_bot_info,
                    capital=capital,
                    symbol=symbol,
                    timeframe=timeframe,
                    risk_style=risk_style,
                    custom_req=custom_req,
                )
            except Exception as e:
                st.error(f"Lỗi khi gọi AI: {e}")
                st.stop()

        st.markdown(set_result)

        set_match = re.search(r"```(?:ini|set|text)?\n(.*?)```", set_result, re.DOTALL)
        if set_match:
            clean_set = set_match.group(1).strip()
            file_out_name = f"AI_Set_{symbol}_{int(capital)}USD.set"
            st.download_button(
                label=f"⬇️ Tải file cấu hình ({file_out_name})",
                data=clean_set.encode("utf-16"),
                file_name=file_out_name,
                mime="text/plain",
                type="primary",
            )
