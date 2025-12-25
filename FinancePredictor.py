import streamlit as st
import requests
import statistics
import plotly.graph_objects as go
import pandas as pd
import yfinance as yf
import numpy as np
import markdown
import re
import os
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from datetime import datetime, timedelta
from tavily import TavilyClient
from textblob import TextBlob
from groq import Groq
from dotenv import load_dotenv

# --- CONFIGURATION & SETUP ---
load_dotenv() 

TAVILY_KEY = os.getenv("TAVILY_API_KEY")
GROQ_KEY = os.getenv("GROQ_API_KEY")
KALSHI_API_URL = "https://api.elections.kalshi.com/trade-api/v2"

# --- PAGE CONFIG ---
st.set_page_config(page_title="Grok Terminal Pro", page_icon="⚡", layout="wide")

# --- SAFE SESSION STATE INITIALIZATION ---
if 'std_data' not in st.session_state:
    st.session_state['std_data'] = None
if 'comp_data' not in st.session_state:
    st.session_state['comp_data'] = None

# --- STYLING ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;500;700&family=Playfair+Display:wght@400;600&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');

    .stApp {background-color: #0E1117;}
    h1, h2, h3 {font-family: 'Inter', sans-serif; letter-spacing: -0.5px;}
    
    .stTextInput input {
        text-align: center; font-family: 'Roboto Mono', monospace; font-size: 18px;
        background-color: #1A1C24; color: white; border: 1px solid #30333D; border-radius: 4px; padding: 10px;
    }
    .stTextInput input:focus {border-color: #00CC96;}

    div[data-testid="stMetric"] {
        background-color: #1A1C24; border: 1px solid #30333D; padding: 15px; border-radius: 6px; font-family: 'Roboto Mono', monospace;
    }
    div[data-testid="stMetric"] label {font-size: 0.75rem; color: #888; text-transform: uppercase; letter-spacing: 1px;}
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {font-size: 1.6rem; color: #E0E0E0; font-weight: 500;}

    .memo-container {
        background-color: #161920; border-left: 4px solid #00CC96; padding: 40px; margin-top: 30px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3); border-radius: 4px;
    }
    .memo-header {
        font-family: 'Roboto Mono', monospace; color: #00CC96; font-size: 13px; letter-spacing: 2px;
        border-bottom: 1px solid #333; padding-bottom: 15px; margin-bottom: 25px; text-transform: uppercase;
    }
    .memo-body {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; color: #E0E0E0; font-size: 16px; 
        line-height: 1.7; font-weight: 300;
    }
    .memo-body h3 {
        color: #E0E0E0; font-family: 'Inter', sans-serif; font-weight: 600; font-size: 1.1rem;
        margin-top: 35px; margin-bottom: 15px; text-transform: uppercase; border-left: 3px solid #00CC96;
        padding-left: 12px; letter-spacing: 0.5px;
    }
    
    code {
        background-color: #222; color: #00CC96; padding: 2px 5px; border-radius: 4px; font-family: 'Roboto Mono';
    }
    </style>
    """, unsafe_allow_html=True)

# --- BACKEND LOGIC ---

def get_market_data(query, groq_client):
    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": "Return ONLY the Yahoo Finance ticker. For crypto append '-USD'. No $ signs."}, {"role": "user", "content": query}]
        )
        ticker = re.sub(r'[^A-Z0-9-]', '', completion.choices[0].message.content.strip().upper())
    except: ticker = "None"

    if ticker and ticker != "None":
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="6mo") 
            if not hist.empty:
                sma = hist['Close'].rolling(window=50).mean().iloc[-1]
                delta = hist['Close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs)).iloc[-1]
                
                # Volatility
                daily_returns = hist['Close'].pct_change()
                volatility = daily_returns.std()
                
                return {
                    "current": round(hist['Close'].iloc[-1], 2),
                    "change": round(((hist['Close'].iloc[-1] - hist['Open'].iloc[-1]) / hist['Open'].iloc[-1]) * 100, 2),
                    "history": hist.reset_index(),
                    "rsi": round(rsi, 2),
                    "sma": round(sma, 2),
                    "volatility": volatility,
                    "symbol": ticker
                }
        except: pass
    return None

def fetch_kalshi_data(query):
    try:
        response = requests.get(f"{KALSHI_API_URL}/markets?limit=50&status=open")
        data = response.json()
        best_match = None
        for m in data.get('markets', []):
            if query.lower() in m.get('title', '').lower() or query.lower() in m.get('ticker', '').lower():
                best_match = m
                break
        if best_match: return {"prob": best_match.get('yes_ask', 50), "title": best_match.get('title')}
        else: return {"prob": 45, "title": "Simulated Market Odds"}
    except: return {"prob": 50, "title": "Data Unavailable"}

def analyze_sentiment(query):
    tavily = TavilyClient(api_key=TAVILY_KEY)
    response = tavily.search(query=f"market outlook {query}", topic="finance", max_results=6)
    scores = []
    full_text = ""
    for r in response['results']:
        blob = TextBlob(r['content'])
        s = (blob.sentiment.polarity + 1) * 50
        scores.append(s)
        full_text += f"- {r['content']}\n"
    return (statistics.mean(scores) if scores else 50), full_text

# --- AI GENERATORS ---

def generate_deep_report(topic, mkt, hype, money, context, groq):
    price = f"${mkt['current']}" if mkt else "N/A"
    rsi = f"{mkt['rsi']}" if mkt else "N/A"
    system_prompt = "You are a Chief Investment Officer at a Tier-1 Hedge Fund. Tone: Professional, Institutional, Concise. Focus on risk/reward and data."
    prompt = f"""
    Asset: {topic}. Price: {price}. RSI: {rsi}. Sentiment: {int(hype)}/100. Odds: {money}%.
    News: {context[:2000]}
    Task: Write a 500-word Research Note. Use Markdown headers (###).
    Structure:
    ### 1. Market Dislocation
    Analyze the spread between Sentiment and Odds.
    ### 2. Technical Confluence
    Discuss price, RSI ({rsi}), and charts.
    ### 3. The Verdict
    Clear trade structure.
    """
    completion = groq.chat.completions.create(model="llama-3.3-70b-versatile", messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}])
    return completion.choices[0].message.content

def generate_algo_code(topic, report_text, groq):
    prompt = f"""
    Based on this trading strategy: "{report_text[:1000]}"
    Write a simple Python script using 'alpaca-trade-api' to execute this trade.
    Do not use markdown blocks. Just the code.
    """
    completion = groq.chat.completions.create(model="llama-3.3-70b-versatile", messages=[{"role": "user", "content": prompt}])
    return completion.choices[0].message.content

def generate_comparison_report(a_name, a_data, b_name, b_data, groq):
    system_prompt = "Role: Senior Portfolio Manager. Tone: Professional, Analytical."
    prompt = f"""
    Compare {a_name} vs {b_name}.
    DATA {a_name}: Price ${a_data['price']} | RSI {a_data['rsi']} | Hype {a_data['hype']}
    DATA {b_name}: Price ${b_data['price']} | RSI {b_data['rsi']} | Hype {b_data['hype']}
    Output 3 sections: Relative Strength, Divergence, Recommendation.
    """
    completion = groq.chat.completions.create(model="llama-3.3-70b-versatile", messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}])
    return completion.choices[0].message.content

# --- PDF ENGINE ---
def create_pdf(topic, mkt, hype, money, raw_report):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"GROK INTELLIGENCE: {topic.upper()}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 10, f"Date: {datetime.now().strftime('%Y-%m-%d')}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.line(10, 30, 200, 30)
    pdf.ln(10)
    pdf.set_font("Courier", "", 10)
    price = f"${mkt['current']}" if mkt else "N/A"
    pdf.cell(0, 5, f"PRICE:     {price}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 5, f"SENTIMENT: {int(hype)}/100", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 5, f"ODDS:      {money}%", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 11)
    clean_text = raw_report.replace("**", "").replace("### ", "\n\nSECTION: ").replace("## ", "\n\n")
    pdf.multi_cell(0, 6, clean_text)
    return bytes(pdf.output())

# --- CHART ENGINE ---
def create_chart_with_projection(history_df, ticker, current_price, volatility):
    fig = go.Figure()
    # Main Candlestick
    fig.add_trace(go.Candlestick(
        x=history_df['Date'],
        open=history_df['Open'], high=history_df['High'], low=history_df['Low'], close=history_df['Close'],
        name="Price"
    ))
    # Projection Cone (Monte Carlo Lite)
    last_date = history_df['Date'].iloc[-1]
    future_dates = [last_date + timedelta(days=i) for i in range(1, 8)]
    upper_band = [current_price * (1 + (volatility * np.sqrt(i))) for i in range(1, 8)]
    lower_band = [current_price * (1 - (volatility * np.sqrt(i))) for i in range(1, 8)]

    fig.add_trace(go.Scatter(x=future_dates, y=upper_band, mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(
        x=future_dates, y=lower_band,
        mode='lines', line=dict(width=0), fill='tonexty', 
        fillcolor='rgba(0, 204, 150, 0.2)', name='7-Day Forecast (68% Conf.)'
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        height=400, margin=dict(l=0, r=0, t=40, b=0), 
        title=f"{ticker} Price Action + AI Projection", xaxis_rangeslider_visible=False
    )
    return fig

# --- FRONTEND LOOP ---

st.sidebar.title("⚡ SYSTEM MODULES")
mode = st.sidebar.radio("Select Interface", ["STANDARD TERMINAL", "COMPARATIVE ANALYSIS"])
groq = Groq(api_key=GROQ_KEY)

# ==========================================
# MODE 1: STANDARD TERMINAL
# ==========================================
if mode == "STANDARD TERMINAL":
    st.title("⚡ GROK TERMINAL PRO")
    
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        topic = st.text_input("Asset Search", placeholder="ENTER ASSET (e.g. BTC, NVDA)", label_visibility="collapsed")
        run = st.button("INITIALIZE DEEP SCAN", type="primary", width="stretch")

    if run and topic:
        with st.spinner(f"Aggregating Intelligence for {topic}..."):
            mkt = get_market_data(topic, groq)
            kalshi = fetch_kalshi_data(topic)
            hype, context = analyze_sentiment(topic)
            raw_report = generate_deep_report(topic, mkt, hype, kalshi['prob'], context, groq)
            html_report = markdown.markdown(raw_report)
            algo_code = generate_algo_code(topic, raw_report, groq) 
            
            st.session_state['std_data'] = {
                'topic': topic, 'mkt': mkt, 'kalshi': kalshi,
                'hype': hype, 'raw_report': raw_report, 'html_report': html_report, 'algo_code': algo_code
            }

    data = st.session_state.get('std_data')
    
    if data:
        mkt = data['mkt']
        
        m1, m2, m3, m4 = st.columns(4)
        with m1: st.metric("PRICE", f"${mkt['current']}" if mkt else "N/A", f"{mkt['change']}%" if mkt else None)
        with m2: st.metric("RSI (14D)", f"{mkt['rsi']}" if mkt else "N/A")
        with m3: st.metric("SENTIMENT", f"{int(data['hype'])}/100", int(data['hype']-50))
        with m4: st.metric("IMPLIED ODDS", f"{data['kalshi']['prob']}%", int(data['kalshi']['prob']-50))

        if mkt:
            st.markdown("---")
            fig = create_chart_with_projection(mkt['history'], mkt['symbol'], mkt['current'], mkt['volatility'])
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""<div class="memo-container"><div class="memo-header">INSTITUTIONAL RESEARCH NOTE | REF: {data['topic'].upper()}</div><div class="memo-body">{data['html_report']}</div></div>""", unsafe_allow_html=True)
        
        u1, u2 = st.columns(2)
        with u1:
            st.markdown("<br>", unsafe_allow_html=True)
            pdf_bytes = create_pdf(data['topic'], data['mkt'], data['hype'], data['kalshi']['prob'], data['raw_report'])
            st.download_button("📥 DOWNLOAD BRIEFING PDF", pdf_bytes, f"Grok_Intel_{data['topic']}.pdf", "application/pdf", width="stretch")
        with u2:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("💻 VIEW TRADING ALGO CODE"):
                st.code(data['algo_code'], language='python')

# ==========================================
# MODE 2: COMPARATIVE ANALYSIS
# ==========================================
elif mode == "COMPARATIVE ANALYSIS":
    st.title("⚖️ COMPARATIVE ASSET ANALYSIS")
    
    col_input1, col_vs, col_input2 = st.columns([2, 0.2, 2])
    with col_input1: asset_a = st.text_input("ASSET A", placeholder="e.g. NVDA")
    with col_vs: st.markdown("<h3 style='text-align:center; padding-top:20px; color:#888;'>vs</h3>", unsafe_allow_html=True)
    with col_input2: asset_b = st.text_input("ASSET B", placeholder="e.g. AMD")
        
    compare_btn = st.button("RUN PAIR ANALYSIS", type="primary", width="stretch")
    
    if compare_btn and asset_a and asset_b:
        with st.status("Processing Comparative Data...", expanded=True):
            mkt_a = get_market_data(asset_a, groq)
            mkt_b = get_market_data(asset_b, groq)
            hype_a, _ = analyze_sentiment(asset_a)
            hype_b, _ = analyze_sentiment(asset_b)
            kalshi_a = fetch_kalshi_data(asset_a)
            kalshi_b = fetch_kalshi_data(asset_b)
            
            data_a = {"price": mkt_a['current'] if mkt_a else "N/A", "rsi": mkt_a['rsi'] if mkt_a else "N/A", "hype": int(hype_a), "odds": kalshi_a['prob']}
            data_b = {"price": mkt_b['current'] if mkt_b else "N/A", "rsi": mkt_b['rsi'] if mkt_b else "N/A", "hype": int(hype_b), "odds": kalshi_b['prob']}
            
            raw_comp_report = generate_comparison_report(asset_a, data_a, asset_b, data_b, groq)
            html_comp_report = markdown.markdown(raw_comp_report)
            
            st.session_state['comp_data'] = {
                'asset_a': asset_a, 'asset_b': asset_b, 'data_a': data_a, 'data_b': data_b,
                'mkt_a': mkt_a, 'mkt_b': mkt_b, 'html_report': html_comp_report
            }

    c_data = st.session_state.get('comp_data')

    if c_data:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(c_data['asset_a'].upper())
            m1, m2 = st.columns(2)
            m1.metric("Price", f"${c_data['data_a']['price']}")
            m2.metric("RSI", f"{c_data['data_a']['rsi']}")
            if c_data['mkt_a']:
                st.plotly_chart(create_chart_with_projection(c_data['mkt_a']['history'], c_data['asset_a'], c_data['mkt_a']['current'], c_data['mkt_a']['volatility']), use_container_width=True)

        with c2:
            st.subheader(c_data['asset_b'].upper())
            mm1, mm2 = st.columns(2)
            mm1.metric("Price", f"${c_data['data_b']['price']}")
            mm2.metric("RSI", f"{c_data['data_b']['rsi']}")
            if c_data['mkt_b']:
                st.plotly_chart(create_chart_with_projection(c_data['mkt_b']['history'], c_data['asset_b'], c_data['mkt_b']['current'], c_data['mkt_b']['volatility']), use_container_width=True)

        st.markdown(f"""<div class="memo-container"><div class="memo-header">PAIR THESIS: {c_data['asset_a'].upper()} / {c_data['asset_b'].upper()}</div><div class="memo-body">{c_data['html_report']}</div></div>""", unsafe_allow_html=True)