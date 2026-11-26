import os
import joblib
import pandas as pd
import streamlit as st

from utils import CATEGORY_OPTIONS, REQUIRED_COLS, predict

st.set_page_config(page_title="Prediksi Churn E-Commerce", page_icon="🛒", layout="wide")

MODEL_FILES = ["churn_model.pkl", "churn_model.pth"]


@st.cache_resource
def load_bundle():
    base = os.path.dirname(os.path.abspath(__file__))
    for name in MODEL_FILES:
        path = os.path.join(base, name)
        if not os.path.exists(path):
            continue
        if name.endswith(".pth"):
            import torch  # hanya dibutuhkan jika memakai file .pth
            return torch.load(path, map_location="cpu", weights_only=False)
        return joblib.load(path)
    return None


bundle = load_bundle()

st.title("🛒 Prediksi Customer Churn E-Commerce")
st.caption("Model: XGBoost (threshold dioptimasi) — memprediksi apakah pelanggan berpotensi berhenti berbelanja.")

if bundle is None:
    st.error("File model tidak ditemukan. Letakkan `churn_model.pkl` (atau `churn_model.pth`) "
             "di folder yang sama dengan `app.py`.")
    st.stop()

st.sidebar.header("Info Model")
st.sidebar.metric("Threshold churn", f"{bundle['threshold']:.2f}")
st.sidebar.write(f"Jumlah fitur: **{len(bundle['feature_columns'])}**")
st.sidebar.info("Pelanggan diprediksi **Churn** jika probabilitas ≥ threshold.")

tab1, tab2 = st.tabs(["Prediksi Satu Pelanggan", "Prediksi Banyak Pelanggan (Upload)"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    with st.form("form_single"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Tenure (bulan)", 0, 100, 9)
            city = st.selectbox("City Tier", [1, 2, 3])
            wh = st.number_input("Jarak Gudang ke Rumah", 1, 200, 14)
            hours = st.number_input("Jam di Aplikasi", 0.0, 24.0, 3.0, step=0.5)
            devices = st.number_input("Jumlah Perangkat Terdaftar", 1, 10, 4)
        with c2:
            sat = st.slider("Satisfaction Score", 1, 5, 3)
            addr = st.number_input("Jumlah Alamat", 1, 30, 3)
            complain = st.selectbox("Pernah Komplain?", [0, 1],
                                    format_func=lambda x: "Ya" if x else "Tidak")
            hike = st.number_input("Kenaikan Nilai Order dari Tahun Lalu (%)", 0, 100, 15)
            coupon = st.number_input("Kupon Digunakan", 0, 30, 1)
        with c3:
            orders = st.number_input("Jumlah Order", 1, 50, 2)
            days = st.number_input("Hari Sejak Order Terakhir", 0, 100, 3)
            cashback = st.number_input("Cashback Amount", 0.0, 1000.0, 163.28)
            login = st.selectbox("Perangkat Login Favorit", CATEGORY_OPTIONS["PreferredLoginDevice"])
            pay = st.selectbox("Metode Pembayaran Favorit", CATEGORY_OPTIONS["PreferredPaymentMode"])

        d1, d2, d3 = st.columns(3)
        gender = d1.selectbox("Gender", CATEGORY_OPTIONS["Gender"])
        cat = d2.selectbox("Kategori Order Favorit", CATEGORY_OPTIONS["PreferedOrderCat"])
        marital = d3.selectbox("Status Pernikahan", CATEGORY_OPTIONS["MaritalStatus"])

        submitted = st.form_submit_button("🔍 Prediksi", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "Tenure": tenure, "CityTier": city, "WarehouseToHome": wh,
            "HourSpendOnApp": hours, "NumberOfDeviceRegistered": devices,
            "SatisfactionScore": sat, "NumberOfAddress": addr, "Complain": complain,
            "OrderAmountHikeFromlastYear": hike, "CouponUsed": coupon,
            "OrderCount": orders, "DaySinceLastOrder": days, "CashbackAmount": cashback,
            "PreferredLoginDevice": login, "PreferredPaymentMode": pay, "Gender": gender,
            "PreferedOrderCat": cat, "MaritalStatus": marital,
        }])
        probs, labels = predict(bundle, row)
        prob, label = float(probs[0]), int(labels[0])

        m1, m2 = st.columns(2)
        m1.metric("Probabilitas Churn", f"{prob:.1%}")
        if label == 1:
            m2.error("⚠️ Prediksi: **CHURN** — pelanggan berisiko berhenti. Pertimbangkan promo/retensi.")
        else:
            m2.success("✅ Prediksi: **TIDAK CHURN** — pelanggan diperkirakan bertahan.")
        st.progress(min(max(prob, 0.0), 1.0))

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.write("Upload file **CSV / Excel** berisi data pelanggan. Kolom yang dibutuhkan:")
    st.code(", ".join(REQUIRED_COLS), language="text")

    file = st.file_uploader("Pilih file", type=["csv", "xlsx"])
    if file is not None:
        try:
            if file.name.endswith(".csv"):
                df_in = pd.read_csv(file)
            else:
                xl = pd.ExcelFile(file)
                sheet = "E Comm" if "E Comm" in xl.sheet_names else xl.sheet_names[0]
                df_in = pd.read_excel(xl, sheet_name=sheet)
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
            st.stop()

        missing = [c for c in REQUIRED_COLS if c not in df_in.columns]
        if missing:
            st.error(f"Kolom berikut tidak ditemukan: {', '.join(missing)}")
        else:
            probs, labels = predict(bundle, df_in)
            out = df_in.copy()
            out["Probabilitas_Churn"] = probs.round(4)
            out["Prediksi"] = ["Churn" if l == 1 else "Tidak Churn" for l in labels]

            k1, k2, k3 = st.columns(3)
            k1.metric("Total pelanggan", len(out))
            k2.metric("Diprediksi churn", int(labels.sum()))
            k3.metric("Persentase churn", f"{labels.mean():.1%}")

            st.dataframe(out, use_container_width=True)
            st.download_button("⬇️ Download hasil (CSV)",
                               out.to_csv(index=False).encode("utf-8"),
                               "hasil_prediksi_churn.csv", "text/csv")
