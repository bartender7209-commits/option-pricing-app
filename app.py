import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm
import plotly.express as px

st.set_page_config(page_title="옵션 가격결정 시뮬레이터", layout="wide")

st.title("옵션 가격결정 시뮬레이션 앱")
st.caption("Black-Scholes 모형 기반으로 옵션 가격, Greeks, 손익구조, 변동성 시나리오를 확인할 수 있어.")

def black_scholes(S, K, T, r, sigma, option_type="call", q=0.0):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return None

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    if option_type == "call":
        price = call_price
        intrinsic = max(S - K, 0)
        delta = np.exp(-q * T) * norm.cdf(d1)
        rho = K * T * np.exp(-r * T) * norm.cdf(d2)
        theta = (
            -S * norm.pdf(d1) * sigma * np.exp(-q * T) / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
            + q * S * np.exp(-q * T) * norm.cdf(d1)
        )
    else:
        price = put_price
        intrinsic = max(K - S, 0)
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1)
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)
        theta = (
            -S * norm.pdf(d1) * sigma * np.exp(-q * T) / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
            - q * S * np.exp(-q * T) * norm.cdf(-d1)
        )

    gamma = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)
    time_value = max(price - intrinsic, 0)
    breakeven = K + price if option_type == "call" else K - price
    parity_gap = call_price - put_price - (S * np.exp(-q * T) - K * np.exp(-r * T))

    return {
        "price": price,
        "call_price": call_price,
        "put_price": put_price,
        "d1": d1,
        "d2": d2,
        "Nd1": norm.cdf(d1),
        "Nd2": norm.cdf(d2),
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "intrinsic": intrinsic,
        "time_value": time_value,
        "breakeven": breakeven,
        "parity_gap": parity_gap
    }

with st.sidebar:
    st.header("파라미터 설정")

    option_type = st.radio("옵션 종류", ["call", "put"], horizontal=True)
    S = st.slider("현재 주가 (S)", 10, 300, 100)
    K = st.slider("행사가 (K)", 10, 300, 100)
    T = st.slider("만기 (T, 년)", 0.05, 3.0, 1.0, 0.05)
    r = st.slider("무위험금리 (r)", 0.0, 0.15, 0.05, 0.005)
    sigma = st.slider("변동성 (σ)", 0.05, 1.0, 0.2, 0.01)
    q = st.slider("배당수익률 (q)", 0.0, 0.1, 0.0, 0.005)

result = black_scholes(S, K, T, r, sigma, option_type, q)

if result is None:
    st.error("입력값을 다시 확인해.")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("옵션 가격", f"{result['price']:.4f}")
    c2.metric("내재가치", f"{result['intrinsic']:.4f}")
    c3.metric("시간가치", f"{result['time_value']:.4f}")
    c4.metric("손익분기점", f"{result['breakeven']:.4f}")

    tab1, tab2, tab3, tab4 = st.tabs(["가격 계산", "Greeks", "손익 분석", "변동성 시나리오", "이론 설명"])

    with tab1:
        st.subheader("기본 계산 결과")

        left, right = st.columns(2)
        with left:
            st.write(f"d1: {result['d1']:.4f}")
            st.write(f"d2: {result['d2']:.4f}")
            st.write(f"N(d1): {result['Nd1']:.4f}")
            st.write(f"N(d2): {result['Nd2']:.4f}")

        with right:
            st.write(f"Call Price: {result['call_price']:.4f}")
            st.write(f"Put Price: {result['put_price']:.4f}")
            st.write(f"Put-Call Parity Gap: {result['parity_gap']:.8f}")

        stock_range = np.arange(50, 201, 5)
        price_rows = []

        for s in stock_range:
            temp_call = black_scholes(s, K, T, r, sigma, "call", q)
            temp_put = black_scholes(s, K, T, r, sigma, "put", q)

            price_rows.append({
                "주가": s,
                "콜옵션": temp_call["price"],
                "풋옵션": temp_put["price"]
            })

        df_price = pd.DataFrame(price_rows)
        fig_price = px.line(
            df_price,
            x="주가",
            y=["콜옵션", "풋옵션"],
            title="주가에 따른 콜/풋 옵션 가격 변화"
        )
        st.plotly_chart(fig_price, use_container_width=True)

    with tab2:
        st.subheader("Greeks")

        greek_df = pd.DataFrame({
            "Greek": ["Delta", "Gamma", "Theta", "Vega", "Rho"],
            "Value": [
                result["delta"],
                result["gamma"],
                result["theta"],
                result["vega"],
                result["rho"]
            ]
        })
        st.dataframe(greek_df, use_container_width=True)

        vol_range = np.arange(0.1, 0.61, 0.05)
        greek_chart_rows = []

        for vol in vol_range:
            temp = black_scholes(S, K, T, r, vol, option_type, q)
            greek_chart_rows.append({
                "변동성": vol,
                "Delta": temp["delta"],
                "Gamma": temp["gamma"],
                "Vega": temp["vega"]
            })

        df_greek = pd.DataFrame(greek_chart_rows)
        fig_greek = px.line(
            df_greek,
            x="변동성",
            y=["Delta", "Gamma", "Vega"],
            title="변동성 변화에 따른 Greeks"
        )
        st.plotly_chart(fig_greek, use_container_width=True)

    with tab3:
        st.subheader("만기 손익 분석")

        premium = result["price"]
        pnl_rows = []

        for s in stock_range:
            if option_type == "call":
                payoff = max(s - K, 0)
            else:
                payoff = max(K - s, 0)

            pnl_rows.append({
                "주가": s,
                "손익": payoff - premium
            })

        df_pnl = pd.DataFrame(pnl_rows)
        fig_pnl = px.line(
            df_pnl,
            x="주가",
            y="손익",
            title="만기 시점 손익 구조"
        )
        st.plotly_chart(fig_pnl, use_container_width=True)

        st.info(f"현재 선택 기준 손익분기점은 {result['breakeven']:.4f} 야.")

    with tab4:
        st.subheader("변동성/만기 시나리오")

        scenario_rows = []
        maturities = np.arange(0.25, 2.25, 0.25)
        vol_list = [0.15, 0.25, 0.35]

        for maturity in maturities:
            row = {"만기": maturity}
            for vol in vol_list:
                temp = black_scholes(S, K, maturity, r, vol, option_type, q)
                row[f"σ={int(vol*100)}%"] = temp["price"]
            scenario_rows.append(row)

        df_scenario = pd.DataFrame(scenario_rows)
        fig_scenario = px.line(
            df_scenario,
            x="만기",
            y=[f"σ={int(vol*100)}%" for vol in vol_list],
            title="만기와 변동성에 따른 옵션 가격 변화"
        )
        st.plotly_chart(fig_scenario, use_container_width=True)
    with tab5:
        st.subheader("Black-Scholes 모형 설명")

        st.markdown("""
        Black-Scholes 모형은 유럽형 옵션의 이론가격을 계산하는 대표적인 옵션 가격결정 모형이다.

        ### 주요 입력 변수
        - S: 현재 주가
        - K: 행사가격
        - T: 만기까지 남은 기간
        - r: 무위험이자율
        - σ: 기초자산의 변동성
        - q: 배당수익률

        ### Greeks 해석
        - Delta: 기초자산 가격이 1만큼 변할 때 옵션가격이 얼마나 변하는지 나타낸다.
        - Gamma: Delta가 얼마나 빠르게 변하는지 나타낸다.
        - Vega: 변동성이 변할 때 옵션가격이 얼마나 민감하게 반응하는지 나타낸다.
        - Theta: 시간이 지날수록 옵션가치가 얼마나 감소하는지 나타낸다.
        - Rho: 금리 변화에 따른 옵션가격의 민감도를 나타낸다.

        ### 해석 포인트
        옵션 가격은 단순히 현재 주가와 행사가격만으로 결정되지 않는다.  
        만기, 금리, 변동성, 배당수익률이 함께 작용하며, 특히 변동성은 옵션의 시간가치에 큰 영향을 준다.
        """)
