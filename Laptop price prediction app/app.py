import streamlit as st
import pandas as pd
import pickle

# Load models
model_lr = pickle.load(open('model_lr.pkl', 'rb'))
model_rf = pickle.load(open('model_rf_tuned.pkl', 'rb'))  # Menggunakan model tuned

# Load dataset untuk pilihan dropdown & rekomendasi
df = pd.read_csv('laptop_price.csv', sep=";", encoding='latin-1')

st.title("Prediksi & Perbandingan Harga Laptop")
st.write("Aplikasi AI Perbandingan Metode Linear Regression vs Random Forest")

st.sidebar.header("Input Spesifikasi Laptop")

def user_input_features():
    company = st.sidebar.selectbox('Company (Brand)', sorted(df['Company'].unique()))
    typename = st.sidebar.selectbox('Type Name', sorted(df['TypeName'].unique()))
    inches = st.sidebar.slider('Inches (Layar)', float(df['Inches'].min()), float(df['Inches'].max()), 15.6)
    cpu = st.sidebar.selectbox('CPU', sorted(df['Cpu'].unique()))
    ram = st.sidebar.selectbox('RAM (GB)', sorted([4, 6, 8, 12, 16, 24, 32, 64]))
    gpu = st.sidebar.selectbox('GPU', sorted(df['Gpu'].unique()))
    opsys = st.sidebar.selectbox('OpSys', sorted(df['OpSys'].unique()))
    weight = st.sidebar.slider(
        'Weight (kg)',
        float(df['Weight'].str.replace('kg', '').astype(float).min()),
        float(df['Weight'].str.replace('kg', '').astype(float).max()),
        2.0
    )

    data = {
        'Company': company,
        'TypeName': typename,
        'Inches': inches,
        'Cpu': cpu,
        'Ram': ram,
        'Gpu': gpu,
        'OpSys': opsys,
        'Weight': weight
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

st.subheader("Spesifikasi Pilihan Anda:")
st.write(input_df)

if st.button('Prediksi Harga'):
    pred_lr = model_lr.predict(input_df)[0]
    pred_rf = model_rf.predict(input_df)[0]

    # Kurs estimasi Euro ke IDR (misal 1 EUR = 17,000 IDR)
    kurs_eur_to_idr = 17000
    pred_lr_idr = pred_lr * kurs_eur_to_idr
    pred_rf_idr = pred_rf * kurs_eur_to_idr

    # Hitung selisih RF - LR
    selisih_eur = pred_rf - pred_lr
    selisih_persen = (selisih_eur / pred_lr * 100) if pred_lr != 0 else 0

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Linear Regression (EUR)", value=f"€ {pred_lr:.2f}")
        st.metric(label="Linear Regression (IDR)", value=f"Rp {pred_lr_idr:,.0f}".replace(",", "."))
    with col2:
        st.metric(label="Random Forest (EUR)", value=f"€ {pred_rf:.2f}")
        st.metric(label="Random Forest (IDR)", value=f"Rp {pred_rf_idr:,.0f}".replace(",", "."))
    with col3:
        st.metric(
            label="Selisih (RF - LR)",
            value=f"€ {selisih_eur:.2f}",
            delta=f"{selisih_persen:.1f}%"
        )

    # Grafik Perbandingan Harga
    st.subheader("Grafik Perbandingan Harga")
    chart_data = pd.DataFrame({
        'Metode': ['Linear Regression', 'Random Forest'],
        'Harga (EUR)': [pred_lr, pred_rf]
    }).set_index('Metode')
    st.bar_chart(chart_data)

    # Rekomendasi Laptop yang paling mendekati / pas harga LR dan RF
    st.subheader("Rekomendasi Laptop Mendekati Harga Diatas:")

    df_rekom = df.copy()
    df_rekom['Price_euros'] = df_rekom['Price_euros'].astype(str).str.replace(',', '.').astype(float)
    kolom_tampil = [c for c in ['Company', 'Product', 'TypeName', 'Inches', 'Cpu', 'Ram', 'Gpu', 'Price_euros'] if c in df_rekom.columns]

    col_lr, col_rf = st.columns(2)

    with col_lr:
        st.caption(f"Target Linear Regression: € {pred_lr:,.2f}")
        rekom_lr = df_rekom.copy()
        rekom_lr['Selisih_EUR'] = (rekom_lr['Price_euros'] - pred_lr).abs()
        rekom_lr = rekom_lr.sort_values('Selisih_EUR').head(3)
        rekom_lr['Estimasi IDR'] = rekom_lr['Price_euros'].apply(
            lambda x: f"Rp {x * kurs_eur_to_idr:,.0f}".replace(",", ".")
        )
        st.dataframe(rekom_lr[kolom_tampil + ['Estimasi IDR']], use_container_width=True, hide_index=True)

    with col_rf:
        st.caption(f"Target Random Forest: € {pred_rf:,.2f}")
        rekom_rf = df_rekom.copy()
        rekom_rf['Selisih_EUR'] = (rekom_rf['Price_euros'] - pred_rf).abs()
        rekom_rf = rekom_rf.sort_values('Selisih_EUR').head(3)
        rekom_rf['Estimasi IDR'] = rekom_rf['Price_euros'].apply(
            lambda x: f"Rp {x * kurs_eur_to_idr:,.0f}".replace(",", ".")
        )
        st.dataframe(rekom_rf[kolom_tampil + ['Estimasi IDR']], use_container_width=True, hide_index=True)
