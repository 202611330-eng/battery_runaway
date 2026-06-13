import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ─────────────────────────────────────────────
# 페이지 기본 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="배터리 열폭주 예측 시스템",
    page_icon="🔋",
    layout="wide"
)

# 업로드 이미지 (base64 임베드)
FIRE_IMG_DATA = "data:image/avif;base64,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"

# ─────────────────────────────────────────────
# 전역 CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 40%, #1a0a2e 100%);
    color: #e8f4f8;
}
section[data-testid="stSidebar"] { background: rgba(10,14,26,0.95); }

/* ── 배터리 인트로 카드 ── */
#intro-screen {
    position: fixed; inset: 0;
    background: radial-gradient(ellipse at center, #0d1b2a 0%, #050810 100%);
    z-index: 9999;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    cursor: pointer;
    transition: opacity 0.7s ease;
}
#battery-wrap { animation: float 2.5s ease-in-out infinite; }
@keyframes float {
    0%,100% { transform: translateY(0); }
    50%      { transform: translateY(-18px); }
}
#tap-hint {
    margin-top: 32px; font-size: 1.15rem;
    color: #7ecef4; letter-spacing: 0.18em;
    animation: blink 1.6s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }

/* ── 열폭주 이미지 패널 ── */
#runaway-screen {
    position: fixed; inset: 0;
    background: rgba(0,0,0,0.93);
    z-index: 9998;
    display: none; flex-direction: column;
    align-items: center; justify-content: center; gap: 24px;
}
#runaway-screen.show { display: flex; }
#runaway-img {
    width: min(520px, 88vw);
    border-radius: 16px; border: 2px solid #ff4444;
    box-shadow: 0 0 60px #ff222288;
    animation: pulse-red 1s ease-in-out infinite alternate;
}
@keyframes pulse-red {
    from { box-shadow: 0 0 40px #ff222255; }
    to   { box-shadow: 0 0 90px #ff2222cc; }
}
#runaway-label { font-size: 1.3rem; color: #ffcccc; letter-spacing: 0.1em; }
#countdown     { font-size: 2.2rem; color: #ff6b6b; font-weight: 700; }

/* ── 메인 UI ── */
.main-header {
    background: linear-gradient(90deg, #1e3a5f, #2d1b4e);
    border-radius: 16px; padding: 28px 36px; margin-bottom: 28px;
    border: 1px solid #2a5080;
    box-shadow: 0 4px 30px rgba(30,90,180,0.3);
}
.main-header h1 { color: #7ecef4; font-size: 2rem; margin: 0 0 6px 0; }
.main-header p  { color: #a8d8ea; margin: 0; font-size: 1rem; }

.input-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(126,206,244,0.2);
    border-radius: 14px; padding: 24px 28px; margin-bottom: 20px;
}
.input-card h3 {
    color: #7ecef4; margin-top: 0; font-size: 1.1rem;
    border-bottom: 1px solid rgba(126,206,244,0.2); padding-bottom: 10px;
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label,
div[data-testid="stSelectbox"] label { color: #a8d8ea !important; font-weight: 500; }

/* ── number_input 타이핑 가능하도록 수정 ── */
div[data-testid="stNumberInput"] input {
    background: rgba(30, 50, 80, 0.85) !important;
    color: #e8f4f8 !important;
    border: 1px solid rgba(126,206,244,0.5) !important;
    border-radius: 8px !important;
    font-size: 1rem !important;
    pointer-events: auto !important;
    user-select: text !important;
    -webkit-user-select: text !important;
    z-index: 1 !important;
    position: relative !important;
}
div[data-testid="stNumberInput"] input:focus {
    border-color: #7ecef4 !important;
    box-shadow: 0 0 0 2px rgba(126,206,244,0.25) !important;
    outline: none !important;
}
div[data-testid="stNumberInput"] button {
    background: rgba(30,58,95,0.8) !important;
    border-color: rgba(126,206,244,0.3) !important;
    color: #7ecef4 !important;
}

div[data-testid="stButton"] > button {
    background: linear-gradient(90deg, #e74c3c, #c0392b) !important;
    color: white !important; font-weight: 700 !important;
    font-size: 1.05rem !important; border: none !important;
    border-radius: 10px !important; padding: 14px 40px !important;
    letter-spacing: 0.05em !important;
    box-shadow: 0 4px 20px rgba(231,76,60,0.4) !important;
    width: 100% !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(231,76,60,0.6) !important;
}

.result-safe   { background:linear-gradient(135deg,#0d3321,#0a2218); border:1px solid #27ae60; border-radius:14px; padding:24px 28px; box-shadow:0 0 30px rgba(39,174,96,.25); }
.result-warn   { background:linear-gradient(135deg,#2d2000,#1a1200); border:1px solid #f39c12; border-radius:14px; padding:24px 28px; box-shadow:0 0 30px rgba(243,156,18,.25); }
.result-danger { background:linear-gradient(135deg,#2d0a0a,#1a0505); border:1px solid #e74c3c; border-radius:14px; padding:24px 28px; box-shadow:0 0 30px rgba(231,76,60,.35); animation:shake .4s ease-in-out; }
@keyframes shake { 0%,100%{transform:translateX(0)} 20%{transform:translateX(-6px)} 40%{transform:translateX(6px)} 60%{transform:translateX(-4px)} 80%{transform:translateX(4px)} }
.result-number { font-size:3.5rem; font-weight:900; line-height:1; }
.result-label  { font-size:1rem; color:#a8d8ea; margin-top:6px; }
hr { border-color: rgba(126,206,244,0.15) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# session_state 초기화
# ─────────────────────────────────────────────
if "stage" not in st.session_state:
    st.session_state.stage = "battery"

# ─────────────────────────────────────────────
# ① 배터리 클릭 화면
# ─────────────────────────────────────────────
if st.session_state.stage == "battery":

    st.markdown("""
    <div id="intro-screen">
        <div id="battery-wrap">
            <svg width="220" height="340" viewBox="0 0 220 340" xmlns="http://www.w3.org/2000/svg">
                <rect x="75" y="0" width="70" height="28" rx="8"
                      fill="#2a5080" stroke="#7ecef4" stroke-width="2"/>
                <rect x="10" y="24" width="200" height="310" rx="20"
                      fill="url(#battBody)" stroke="#7ecef4" stroke-width="2.5"/>
                <rect x="22" y="86" width="176" height="235" rx="12"
                      fill="url(#battLevel)" opacity="0.9"/>
                <path d="M125 110 L90 185 H118 L95 250 L155 165 H122 Z"
                      fill="#ffe066" filter="url(#glow)" opacity="0.95"/>
                <text x="110" y="310" text-anchor="middle"
                      font-size="22" font-weight="700" fill="#7ecef4"
                      font-family="Arial,sans-serif">80%</text>
                <defs>
                    <linearGradient id="battBody" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%"   stop-color="#1e3a5f"/>
                        <stop offset="100%" stop-color="#0d1b2a"/>
                    </linearGradient>
                    <linearGradient id="battLevel" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%"   stop-color="#27ae60"/>
                        <stop offset="60%"  stop-color="#2ecc71"/>
                        <stop offset="100%" stop-color="#1abc9c"/>
                    </linearGradient>
                    <filter id="glow">
                        <feGaussianBlur stdDeviation="4" result="blur"/>
                        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                    </filter>
                </defs>
            </svg>
        </div>
        <div id="tap-hint">▶ 배터리를 눌러 시작하기</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    div[data-testid="stButton"]:first-of-type > button {
        position: fixed !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        opacity: 0 !important;
        z-index: 99999 !important;
        cursor: pointer !important;
        border-radius: 0 !important;
        padding: 0 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    if st.button("click_intro", key="btn_battery"):
        st.session_state.stage = "fire"
        st.rerun()

    st.stop()

# ─────────────────────────────────────────────
# ② 열폭주 이미지 + 카운트다운 화면
# ─────────────────────────────────────────────
if st.session_state.stage == "fire":

    st.markdown(f"""
    <div id="runaway-screen" class="show">
        <div id="runaway-label">⚠️ 열폭주(Thermal Runaway) 위험</div>
        <img id="runaway-img" src="{FIRE_IMG_DATA}" alt="thermal runaway"/>
        <div id="countdown">시스템 로딩 중… <span id="cnt">5</span>초</div>
    </div>

    <script>
    (function() {{
        let n = 5;
        const el = document.getElementById('cnt');
        const iv = setInterval(() => {{
            n--;
            if (el) el.textContent = n;
            if (n <= 0) {{
                clearInterval(iv);
                const btn = document.querySelector('button[data-testid="baseButton-secondary"]');
                if (btn) btn.click();
            }}
        }}, 1000);
    }})();
    </script>
    """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    div[data-testid="stButton"] > button {
        position: fixed !important;
        left: -9999px !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

    if st.button("goto_main", key="btn_fire"):
        st.session_state.stage = "main"
        st.rerun()

    import time
    if "fire_start" not in st.session_state:
        st.session_state.fire_start = time.time()

    elapsed = time.time() - st.session_state.fire_start
    if elapsed >= 5.5:
        del st.session_state["fire_start"]
        st.session_state.stage = "main"
        st.rerun()
    else:
        remaining = max(0, 5.5 - elapsed)
        time.sleep(min(remaining, 0.5))
        st.rerun()

    st.stop()

# ─────────────────────────────────────────────
# ③ 모델 로드
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        model  = joblib.load("battery_runaway_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler
    except:
        return None, None

model, scaler = load_models()

charge_stage_map = {
    "End_Of_Charge (충전 완료)":        3.0,
    "Recharge (충전 중 / 재충전)":      2.0,
    "Parameter_Config (파라미터 설정)": 1.0,
    "Handshake (접속 확인 단계)":        0.0,
}
bms_status_map = {
    "OK (정상)":             2.0,
    "Warning (주의 / 경고)": 1.0,
    "Critical (위험 / 심각)": 0.0,
}

# ─────────────────────────────────────────────
# ④ 메인 UI
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔋 배터리 열폭주 확률 예측 시스템</h1>
    <p>배터리 현재 상태 데이터를 입력하면 열폭주 확률을 실시간으로 예측합니다.</p>
</div>
""", unsafe_allow_html=True)

col_l, col_r = st.columns(2, gap="large")

with col_l:
    st.markdown('<div class="input-card"><h3>⚡ 충전 정보</h3>', unsafe_allow_html=True)
    selected_stage = st.selectbox("충전단계 선택", options=list(charge_stage_map.keys()))
    a = charge_stage_map[selected_stage]
    b = st.number_input("충전전류 (A)",  min_value=0.0, max_value=1000.0, value=15.0, step=0.1, format="%.1f")
    c = st.number_input("충전전력 (kW)", min_value=0.0, max_value=1000.0, value=3.5,  step=0.1, format="%.1f")
    st.markdown('</div>', unsafe_allow_html=True)

with col_r:
    st.markdown('<div class="input-card"><h3>📊 배터리 상태</h3>', unsafe_allow_html=True)
    d = st.slider("배터리잔량 (SOC %)",   min_value=0.0, max_value=100.0, value=50.0, step=0.1)
    e = st.slider("배터리건강도 (SOH %)", min_value=0.0, max_value=100.0, value=95.0, step=0.1)
    f = st.number_input("내부저항 (mOhm)", min_value=0.0, max_value=100.0, value=0.5, step=0.01, format="%.2f")
    selected_bms = st.selectbox("BMS 상태 선택", options=list(bms_status_map.keys()))
    g = bms_status_map[selected_bms]
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ⑤ 예측 버튼
# ─────────────────────────────────────────────
if st.button("🔥 열폭주 확률 예측하기", type="primary"):
    if model is not None and scaler is not None:
        input_data = pd.DataFrame(
            [[a, b, c, d, e, f, g]],
            columns=['충전단계','충전전류_A','충전전력_kW','배터리잔량_SOC','배터리건강도_SOH','내부저항_mOhm','BMS상태']
        )
        scaled = scaler.transform(input_data)
        prob   = model.predict(scaled)[0] * 100

        st.markdown("---")
        st.markdown("### 📊 예측 결과")

        if prob >= 70:
            st.markdown(f"""<div class="result-danger">
                <div class="result-number" style="color:#ff6b6b">⚠️ {prob:.1f}%</div>
                <div class="result-label">열폭주 위험 — 즉각적인 점검이 필요합니다!</div>
            </div>""", unsafe_allow_html=True)
        elif prob >= 30:
            st.markdown(f"""<div class="result-warn">
                <div class="result-number" style="color:#f39c12">⚡ {prob:.1f}%</div>
                <div class="result-label">열폭주 주의 — 지속 모니터링이 필요합니다.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="result-safe">
                <div class="result-number" style="color:#2ecc71">✅ {prob:.1f}%</div>
                <div class="result-label">안전 구간 — 정상 범위입니다.</div>
            </div>""", unsafe_allow_html=True)

        bar_color = "#e74c3c" if prob >= 70 else ("#f39c12" if prob >= 30 else "#2ecc71")
        st.markdown(f"""
        <div style="margin-top:20px">
            <div style="color:#a8d8ea;margin-bottom:6px;font-size:.9rem">위험도 게이지</div>
            <div style="background:rgba(255,255,255,.08);border-radius:999px;height:18px;overflow:hidden">
                <div style="width:{prob:.1f}%;height:100%;background:linear-gradient(90deg,{bar_color}88,{bar_color});
                            border-radius:999px;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;color:#5a8fa8;font-size:.8rem;margin-top:4px">
                <span>0%</span><span>50%</span><span>100%</span>
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("⚠️ 모델 파일이 로드되지 않아 예측을 수행할 수 없습니다.")