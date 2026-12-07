import io
import os
import re
import tempfile
from collections import Counter
import cv2
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from PIL import Image


def _decode_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-16", "utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except Exception:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def _to_float(val) -> float:
    if val is None:
        return 0.0
    s = re.sub(r"[^\d.\-]", "", str(val).replace(" ", ""))
    try:
        return float(s) if s not in ("", "-", ".") else 0.0
    except ValueError:
        return 0.0


def parse_mt5_passview(file_bytes: bytes, filename: str) -> str:
    text = _decode_bytes(file_bytes)
    ext = filename.lower().split(".")[-1]
    summary_lines = []
    trades = []

    if ext in ("html", "htm"):
        soup = BeautifulSoup(text, "lxml")
        rows = soup.find_all("tr")

        for tr in rows:
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if not cells:
                continue
            row_joined = " | ".join(cells)

            for kw in ("Initial Deposit", "Total Net Profit", "Profit Factor", "Maximal Drawdown",
                       "Balance Drawdown", "Equity Drawdown", "Total Trades", "Profit Trades", "Loss Trades"):
                if any(kw.lower() in c.lower() for c in cells) and len(cells) <= 8:
                    summary_lines.append(row_joined)
                    break

            if len(cells) >= 8:
                joined_lower = row_joined.lower()
                if any(t in joined_lower for t in ("buy", "sell")) and re.search(r"\d{4}\.\d{2}\.\d{2}", cells[0]):
                    trades.append(cells)
    else:
        for line in text.splitlines():
            parts = [p.strip() for p in re.split(r"[\t;,]", line) if p.strip()]
            if len(parts) >= 6 and any(p.lower() in ("buy", "sell") for p in parts):
                trades.append(parts)

    report = [f"=== BÁO CÁO PHÂN TÍCH ĐỊNH LƯỢNG: {filename} ==="]
    if summary_lines:
        report.append("\n[1. CHỈ SỐ TỔNG QUAN TỪ BÁO CÁO]")
        for s in dict.fromkeys(summary_lines[:15]):
            report.append(f"- {s}")

    if not trades:
        report.append("\n[DỮ LIỆU THÔ TRÍCH XUẤT]")
        report.append(text[:4000])
        return "\n".join(report)

    parsed_records = []
    for r in trades:
        time_str = r[0]
        hour_match = re.search(r"\b(\d{2}):\d{2}", time_str)
        hour = int(hour_match.group(1)) if hour_match else -1

        trade_type = next((c.lower() for c in r if c.lower() in ("buy", "sell")), "")
        direction = next((c.lower() for c in r if c.lower() in ("in", "out", "in/out")), "unknown")

        nums = [_to_float(c) for c in r[2:] if re.search(r"\d", c)]
        vol = 0.0
        price = 0.0
        sl = 0.0
        tp = 0.0
        profit = 0.0

        if len(r) >= 12 and r[4].lower() in ("in", "out", "in/out"):
            symbol = r[2]
            vol = _to_float(r[5])
            price = _to_float(r[6])
            profit = _to_float(r[11])
        else:
            symbol = r[2] if len(r) > 2 else "UNKNOWN"
            if len(nums) >= 4:
                vol = nums[0] if nums[0] <= 100 else nums[1]
                price = nums[1] if nums[1] > 0 else nums[2]
                sl = nums[2] if len(nums) > 4 else 0.0
                tp = nums[3] if len(nums) > 4 else 0.0
                profit = nums[-2] if abs(nums[-1]) > abs(nums[-2]) * 3 else nums[-1]

        parsed_records.append({
            "time": time_str,
            "hour": hour,
            "symbol": symbol,
            "type": trade_type,
            "dir": direction,
            "vol": vol,
            "price": price,
            "sl": sl,
            "tp": tp,
            "profit": profit,
            "raw": " | ".join(r[:13]),
        })

    df = pd.DataFrame(parsed_records)
    entry_df = df[df["dir"].isin(["in", "unknown"])].copy()
    if entry_df.empty:
        entry_df = df.copy()

    report.append(f"\n[2. DẤU VÂN TAY THUẬT TOÁN (TỔNG {len(df)} DÒNG LỆNH)]")
    report.append(f"- Cặp tiền giao dịch: {', '.join(df['symbol'].unique()[:10])}")
    report.append(f"- Tỷ lệ Buy / Sell: {sum(entry_df['type'] == 'buy')} Buy / {sum(entry_df['type'] == 'sell')} Sell")

    valid_vols = [v for v in entry_df["vol"] if 0 < v <= 500]
    if valid_vols:
        min_v, max_v = min(valid_vols), max(valid_vols)
        lot_mode = "Cố định (Fixed Lot)" if min_v == max_v else f"Biến đổi / Nhồi tăng dần ({min_v} -> {max_v})"
        ratios = [round(valid_vols[i] / valid_vols[i - 1], 2) for i in range(1, len(valid_vols))
                  if valid_vols[i - 1] > 0 and valid_vols[i] > valid_vols[i - 1]]
        top_ratios = Counter(ratios).most_common(3)
        report.append(f"- Quản lý Volume: {lot_mode} | Hệ số nhân phổ biến: {top_ratios if top_ratios else 'Không gấp thếp'}")

    grid_steps = []
    for (sym, t_type), grp in entry_df.groupby(["symbol", "type"]):
        prices = [p for p in grp["price"] if p > 0]
        times = pd.to_datetime(grp["time"], errors="coerce").tolist()
        for i in range(1, len(prices)):
            if pd.notna(times[i]) and pd.notna(times[i - 1]):
                mins_apart = abs((times[i] - times[i - 1]).total_seconds()) / 60.0
                if mins_apart <= 240:
                    diff = abs(prices[i] - prices[i - 1])
                    if diff > 0:
                        grid_steps.append(round(diff, 5))

    if grid_steps:
        report.append(
            f"- Khoảng cách nhồi lệnh (Grid Step): Min={min(grid_steps)}, "
            f"Trung vị={round(float(np.median(grid_steps)), 5)}, Max={max(grid_steps)} (đơn vị giá)"
        )
    else:
        report.append("- Khoảng cách nhồi lệnh: Không thấy nhồi nhiều lệnh liên tiếp (Khả năng đánh đơn lệnh / Sniper).")

    valid_hours = [h for h in entry_df["hour"] if 0 <= h <= 23]
    if valid_hours:
        top_hours = Counter(valid_hours).most_common(5)
        report.append(f"- Khung giờ vào lệnh nhiều nhất (Giờ Server): {top_hours}")

    has_sl = sum(entry_df["sl"] > 0)
    has_tp = sum(entry_df["tp"] > 0)
    report.append(f"- SL/TP đặt cứng trên lệnh: {has_sl}/{len(entry_df)} lệnh có SL | {has_tp}/{len(entry_df)} lệnh có TP")

    report.append("\n[3. MẪU 25 LỆNH ĐẦU TIÊN]")
    for line in df["raw"].head(25):
        report.append(line)

    out_df = df[df["profit"] != 0]
    if not out_df.empty:
        report.append("\n[4. TOP 5 LỆNH CHỐT LỜI LỚN NHẤT]")
        for line in out_df.sort_values(by="profit", ascending=False).head(5)["raw"]:
            report.append(line)

        report.append("\n[5. TOP 5 LỆNH CẮT LỖ LỚN NHẤT]")
        for line in out_df.sort_values(by="profit", ascending=True).head(5)["raw"]:
            report.append(line)

    return "\n".join(report)


def extract_video_keyframes(video_bytes: bytes, max_frames: int = 12) -> list[Image.Image]:
    scored_frames = []
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []

        sample_step = max(1, total_frames // 80)
        prev_gray = None

        for idx in range(0, total_frames, sample_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff_score = float(np.mean(cv2.absdiff(prev_gray, gray)))
                scored_frames.append((diff_score, idx, frame))
            else:
                scored_frames.append((999.0, idx, frame))
            prev_gray = gray
        cap.release()

        top_frames = sorted(scored_frames, key=lambda x: x[0], reverse=True)[:max_frames]
        top_frames = sorted(top_frames, key=lambda x: x[1])

        images = []
        for _, _, frame in top_frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            pil_img.thumbnail((1280, 720))
            images.append(pil_img)
        return images
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
