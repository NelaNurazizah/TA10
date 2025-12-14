import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="TA-10: Simulasi RK4",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Simulasi Sistem Dinamis: CPI Data (1913-2021)")
st.markdown("""
Aplikasi ini mengimplementasikan metode numerik **Runge-Kutta Orde 4 (RK4)** untuk mensimulasikan pertumbuhan 
Indeks Harga Konsumen (CPI) berdasarkan model Logistik/Eksponensial.
""")

# ==========================================
# 2. FUNGSI LOGIKA (BACKEND)
# ==========================================

# Cache data agar tidak perlu load berulang kali setiap interaksi
@st.cache_data
def load_data():
    df = pd.read_csv('cpiai.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    start_date = df['Date'].iloc[0]
    # Normalisasi waktu ke tahun
    df['Time_Years'] = (df['Date'] - start_date).dt.days / 365.25
    return df

# Model Logistik
def model_logistic(t, y, r, K):
    # Mencegah pembagian nol atau overflow jika K terlalu kecil
    if K == 0: return 0
    return r * y * (1 - y/K)

# RK4 Solver Manual
def rk4_step(func, t, y, h, r, K):
    k1 = h * func(t, y, r, K)
    k2 = h * func(t + 0.5*h, y + 0.5*k1, r, K)
    k3 = h * func(t + 0.5*h, y + 0.5*k2, r, K)
    k4 = h * func(t + h, y + k3, r, K)
    return y + (k1 + 2*k2 + 2*k3 + k4) / 6.0

def solve_ode_manual(t_points, y0, r, K):
    n = len(t_points)
    y_sol = np.zeros(n)
    y_sol[0] = y0
    for i in range(1, n):
        h = t_points[i] - t_points[i-1]
        y_sol[i] = rk4_step(model_logistic, t_points[i-1], y_sol[i-1], h, r, K)
    return y_sol

# Fungsi RMSE
def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

# ==========================================
# 3. INTERFACE & VISUALISASI (FRONTEND)
# ==========================================

# Load Data
try:
    df = load_data()
    t_data = df['Time_Years'].values
    y_data = df['Index'].values
    y0 = y_data[0]
except FileNotFoundError:
    st.error("File 'cpiai.csv' tidak ditemukan. Pastikan file ada di folder yang sama.")
    st.stop()

# --- SIDEBAR (Kontrol Parameter) ---
st.sidebar.header("⚙️ Parameter Tuning")

# Mode Tuning
tuning_mode = st.sidebar.radio("Metode Tuning:", ["Manual", "Otomatis (Optimizer)"])

if tuning_mode == "Manual":
    st.sidebar.info("Geser slider untuk mencocokkan kurva merah dengan titik biru.")
    r_input = st.sidebar.slider("Laju Pertumbuhan (r)", 0.0, 0.1, 0.03, step=0.001, format="%.4f")
    # Menggunakan log scale untuk K karena nilainya bisa sangat besar
    K_exponent = st.sidebar.slider("Kapasitas (K) - Skala Log", 2.0, 15.0, 14.0)
    K_input = 10**K_exponent
    
    st.sidebar.write(f"Nilai K Efektif: {K_input:.2e}")

else: # Mode Otomatis
    st.sidebar.info("Klik tombol di bawah untuk mencari parameter optimal secara otomatis.")
    if st.sidebar.button("Jalankan Optimasi"):
        with st.spinner('Sedang mencari parameter terbaik...'):
            def objective(params):
                r_try, K_try = params
                if r_try <= 0 or K_try <= y0: return 1e9
                y_sim = solve_ode_manual(t_data, y0, r_try, K_try)
                return calculate_rmse(y_data, y_sim)

            res = minimize(objective, [0.03, 1000], method='Nelder-Mead')
            r_input, K_input = res.x
            st.sidebar.success("Optimasi Selesai!")
    else:
        # Nilai default sebelum tombol ditekan
        r_input = 0.03
        K_input = 1e14

# --- MAIN CONTENT ---

# Jalankan Simulasi
y_sim = solve_ode_manual(t_data, y0, r_input, K_input)
rmse = calculate_rmse(y_data, y_sim)

# Tampilkan Metrik
col1, col2, col3 = st.columns(3)
col1.metric("Root Mean Square Error (RMSE)", f"{rmse:.4f}")
col2.metric("Growth Rate (r)", f"{r_input:.5f}")
col3.metric("Carrying Capacity (K)", f"{K_input:.2e}")

# Buat Plot Interaktif dengan Plotly
fig = go.Figure()

# Plot Data Asli
fig.add_trace(go.Scatter(
    x=df['Date'], 
    y=df['Index'], 
    mode='markers',
    name='Data Aktual (CPI)',
    marker=dict(color='blue', size=4, opacity=0.5)
))

# Plot Hasil Simulasi
fig.add_trace(go.Scatter(
    x=df['Date'], 
    y=y_sim, 
    mode='lines',
    name='Simulasi RK4',
    line=dict(color='red', width=3)
))

fig.update_layout(
    title='Perbandingan Data Aktual vs Model Simulasi',
    xaxis_title='Tahun',
    yaxis_title='CPI Index',
    template='plotly_white',
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)

# Penjelasan Tambahan
with st.expander("Lihat Detail Persamaan"):
    st.latex(r"\frac{dy}{dt} = r \cdot y \left(1 - \frac{y}{K}\right)")
    st.markdown(r"""
    - **Metode:** Runge-Kutta Order 4 (Manual Implementation).
    - **r (Growth Rate):** Seberapa cepat inflasi naik per tahun.
    - **K (Carrying Capacity):** Batas atas indeks. Jika $K$ sangat besar, model menjadi eksponensial murni.
    """)

# Tampilkan Data Tabel
st.subheader("Data Sumber")
st.dataframe(df.head())