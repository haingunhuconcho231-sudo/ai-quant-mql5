import os
from google import genai
from google.genai import types


def _build_clients(api_key: str) -> list:
    clean_key = api_key.strip().strip('"').strip("'")
    if clean_key.startswith("AQ."):
        return [
            genai.Client(vertexai=True, api_key=clean_key),
            genai.Client(api_key=clean_key),
        ]
    return [genai.Client(api_key=clean_key)]


def _call_gemini(api_key: str, model_name: str, contents, temperature: float = 0.2, use_thinking: bool = True) -> str:
    clients = _build_clients(api_key)
    fallback_models = []
    for m in [model_name, "gemini-2.5-flash", "gemini-2.5-pro"]:
        if m not in fallback_models:
            fallback_models.append(m)

    last_err = None
    for client in clients:
        for m in fallback_models:
            try:
                cfg = types.GenerateContentConfig(
                    temperature=temperature,
                    thinking_config=types.ThinkingConfig(thinking_budget=4096) if use_thinking else None,
                )
                res = client.models.generate_content(model=m, contents=contents, config=cfg)
                return res.text or ""
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if "thinking" in err_str:
                    try:
                        cfg = types.GenerateContentConfig(temperature=temperature)
                        res = client.models.generate_content(model=m, contents=contents, config=cfg)
                        return res.text or ""
                    except Exception as e2:
                        last_err = e2
                continue
    raise last_err


def run_3_tier_brain(
    api_key: str,
    model_name: str,
    quant_report: str,
    images: list,
    user_notes: str,
    status_callback=None,
) -> dict:
    template_code = ""
    if os.path.exists("mql5_template.mq5"):
        with open("mql5_template.mq5", "r", encoding="utf-8", errors="ignore") as f:
            template_code = f.read()

    if status_callback:
        status_callback("Tầng 1/4: Chuyên gia Quant đang bóc tách tín hiệu & dấu vân tay lệnh...")

    prompt_tier1 = f"""
Bạn là Chuyên gia Dịch ngược Thuật toán Giao dịch (Senior Quantitative Reverse-Engineer).
Hãy phân tích toàn bộ dữ liệu dưới đây để giải mã cách con bot này hoạt động:

[GHI CHÚ NGƯỜI DÙNG]:
{user_notes or "Không có"}

[BÁO CÁO ĐỊNH LƯỢNG TỪ PYTHON]:
{quant_report or "Không có file Passview, hãy suy luận từ hình ảnh biểu đồ."}

Hãy trình bày chi tiết:
1. Tín hiệu vào lệnh (Entry Logic): Bot đánh theo xu hướng (Breakout/Trend) hay đánh đảo chiều (Mean Reversion)? Chỉ báo nào khớp nhất (EMA, Bollinger Bands, RSI, ATR, Price Action)?
2. Cơ chế quản lý lệnh & nhồi lệnh: Đánh đơn lệnh hay Grid/DCA? Khoảng cách nhồi bao nhiêu point? Hệ số nhân lot bao nhiêu?
3. Cơ chế thoát lệnh (Exit Logic): Chốt lời/cắt lỗ cứng hay đóng gộp theo tổng tiền rổ lệnh (Basket TP/SL) / Trailing Stop ẩn?
4. Bộ lọc thời gian & điều kiện thị trường.
"""
    contents_t1 = [prompt_tier1]
    if images:
        contents_t1.extend(images)

    draft_spec = _call_gemini(api_key, model_name, contents_t1, temperature=0.25, use_thinking=True)

    if status_callback:
        status_callback("Tầng 2/4: Giám đốc Kiểm toán đang phản biện & bịt lỗ hổng giả thuyết...")

    prompt_tier2 = f"""
Bạn là Giám đốc Kiểm toán Thuật toán (Quant Risk Auditor) cực kỳ khắt khe.
Hãy đối chiếu giả thuyết của Tầng 1 với số liệu thực tế từ Python để loại bỏ mọi suy đoán sai lệch:

[GIẢ THUYẾT TẦNG 1]:
{draft_spec}

[DỮ LIỆU GỐC TỪ PYTHON]:
{quant_report[:6000]}

NHIỆM VỤ:
1. Chỉ ra các điểm Tầng 1 đang đoán mò hoặc mâu thuẫn với số liệu.
2. Chốt lại **BẢN ĐẶC TẢ THUẬT TOÁN CHUẨN XÁC NHẤT (FINAL SPEC)** bằng tiếng Việt rõ ràng, kèm bảng tham số Input đề xuất.
"""
    verified_spec = _call_gemini(api_key, model_name, prompt_tier2, temperature=0.15, use_thinking=True)

    if status_callback:
        status_callback("Tầng 3/4: Kiến trúc sư MQL5 đang viết mã nguồn EA hoàn chỉnh...")

    prompt_tier3 = f"""
Bạn là Lập trình viên MQL5 cao cấp (MetaTrader 5).
Dựa trên Bản Đặc Tả đã kiểm toán dưới đây, hãy viết trọn bộ mã nguồn Expert Advisor (.mq5) hoàn chỉnh, chạy thực chiến được ngay.

[BẢN ĐẶC TẢ ĐÃ KIỂM TOÁN]:
{verified_spec}

[KHUNG MẪU MQL5 CHUẨN]:
{template_code}

YÊU CẦU KỸ THUẬT BẮT BUỘC:
- Sử dụng thư viện chuẩn `#include <Trade\\Trade.mqh>` và class `CTrade`.
- Đầy đủ tham số `input` để người dùng tùy chỉnh (Lot, GridStep, Multiplier, TP/SL tiền hoặc point, Giờ chạy, MaxSpread, MagicNumber).
- Xử lý chuẩn `SymbolInfoDouble`, `NormalizeDouble`, `CopyBuffer` cho các chỉ báo (nếu dùng) và kiểm tra lỗi handle.
- Chỉ xuất mã nguồn MQL5 đầy đủ trong khối ```mql5 ... ```, không viết tắt `// TODO`.
"""
    raw_mql5 = _call_gemini(api_key, model_name, prompt_tier3, temperature=0.15, use_thinking=True)

    if status_callback:
        status_callback("Tầng 4/4: Chuyên gia kiểm thử đang soi lỗi biên dịch MQL5...")

    prompt_tier4 = f"""
Bạn là Trình kiểm duyệt Mã nguồn MQL5 (MetaEditor Compiler Auditor).
Hãy kiểm tra toàn bộ đoạn code MQL5 dưới đây:

{raw_mql5}

NHIỆM VỤ:
1. Sửa triệt để mọi lỗi cú pháp MQL5 (khác MQL4), lỗi thiếu dấu chấm phẩy, sai kiểu biến, lỗi chia cho 0, hoặc lỗi handle chỉ báo chưa giải phóng.
2. Đảm bảo logic nhồi lệnh / đóng rổ lệnh hoạt động trơn tru trên tài khoản Hedging và Netting.
3. Xuất ra phiên bản code MQL5 SẠCH LỖI CUỐI CÙNG nằm gọn trong khối ```mql5 ... ``` kèm hướng dẫn ngắn gọn cách cài đặt và chạy Strategy Tester trên MT5.
"""
    final_output = _call_gemini(api_key, model_name, prompt_tier4, temperature=0.1, use_thinking=False)

    return {
        "strategy_spec": verified_spec,
        "final_output": final_output,
    }


def generate_bot_set(
    api_key: str,
    model_name: str,
    bot_input_text: str,
    capital: float,
    symbol: str,
    timeframe: str,
    risk_style: str,
    custom_req: str,
) -> str:
    prompt = f"""
Bạn là Chuyên gia Quản trị Rủi ro & Tối ưu Tham số EA (Quant Risk & Optimization Specialist).
Hãy thiết kế bộ file cấu hình `.SET` chuẩn MetaTrader 5 theo thông số thực tế sau:

- **Số vốn tài khoản:** ${capital:,.2f} USD
- **Cặp tiền giao dịch:** {symbol}
- **Khung thời gian:** {timeframe}
- **Mục tiêu rủi ro:** {risk_style}
- **Yêu cầu đặc biệt:** {custom_req or "Không có"}

[DANH SÁCH THAM SỐ / CODE CỦA BOT]:
{bot_input_text or "Người dùng chưa tải file .set gốc — hãy tạo bộ tham số chuẩn cho chiến lược Grid/Trend phù hợp cặp tiền này."}

YÊU CẦU ĐẦU RA:
1. **Bảng tính toán chịu giá & rủi ro:** Tính rõ với số vốn ${capital:,.2f}, lot khởi điểm bao nhiêu, nếu bot nhồi 5–8 tầng thì chịu được biên độ chạy bao nhiêu giá/pip của {symbol} trước khi chạm ngưỡng Drawdown cho phép.
2. **File cấu hình `.SET` chuẩn MT5:** Đặt toàn bộ nội dung file `.set` (định dạng `TenThamSo=GiaTri`) bên trong khối ```ini ... ``` để người dùng tải về nạp thẳng vào MT5.
"""
    return _call_gemini(api_key, model_name, prompt, temperature=0.2, use_thinking=True)
