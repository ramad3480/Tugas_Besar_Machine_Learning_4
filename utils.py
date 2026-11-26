"""Preprocessing untuk prediksi churn.

Logikanya SAMA dengan notebook training (Colab):
  1. Perbaikan nama kategori
  2. Feature engineering (CashbackPerOrder, RecencyScore)
  3. One-hot encoding (drop_first) -> disamakan ke urutan kolom saat training
  4. Standardisasi memakai scaler hasil training
"""
import numpy as np
import pandas as pd

# ---- Pilihan kategori (setelah perbaikan nama di notebook) ----
CATEGORY_OPTIONS = {
    "PreferredLoginDevice": ["Mobile Phone", "Computer"],
    "PreferredPaymentMode": ["Debit Card", "UPI", "Credit Card", "Cash on Delivery", "E wallet"],
    "Gender": ["Female", "Male"],
    "PreferedOrderCat": ["Laptop & Accessory", "Mobile", "Mobile Phone", "Others", "Fashion", "Grocery"],
    "MaritalStatus": ["Single", "Divorced", "Married"],
}
CAT_COLS = list(CATEGORY_OPTIONS.keys())

# Kolom numerik mentah (tanpa CustomerID & Churn)
NUM_COLS = [
    "Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
    "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
    "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
    "DaySinceLastOrder", "CashbackAmount",
]

# Nilai pengisi jika ada data kosong (dipakai untuk upload batch)
DEFAULT_NUM = {
    "Tenure": 9, "CityTier": 1, "WarehouseToHome": 14, "HourSpendOnApp": 3,
    "NumberOfDeviceRegistered": 4, "SatisfactionScore": 3, "NumberOfAddress": 3,
    "Complain": 0, "OrderAmountHikeFromlastYear": 15, "CouponUsed": 1,
    "OrderCount": 2, "DaySinceLastOrder": 3, "CashbackAmount": 163.28,
}
DEFAULT_CAT = {
    "PreferredLoginDevice": "Mobile Phone", "PreferredPaymentMode": "Debit Card",
    "Gender": "Male", "PreferedOrderCat": "Laptop & Accessory", "MaritalStatus": "Married",
}

REQUIRED_COLS = NUM_COLS + CAT_COLS


def build_features(df_raw, feature_columns, num_defaults=None):
    """Ubah DataFrame mentah -> DataFrame fitur sesuai urutan kolom training."""
    num_defaults = {**DEFAULT_NUM, **(num_defaults or {})}
    df = df_raw.copy()

    # Perbaikan konsistensi nama kategori (sama seperti notebook)
    df["PreferredLoginDevice"] = df["PreferredLoginDevice"].replace({"Phone": "Mobile Phone"})
    df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace(
        {"CC": "Credit Card", "COD": "Cash on Delivery"}
    )

    # Isi data kosong
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(num_defaults[c])
    for c in CAT_COLS:
        df[c] = df[c].fillna(DEFAULT_CAT[c])

    # Feature engineering
    df["CashbackPerOrder"] = df["CashbackAmount"] / (df["OrderCount"] + 1)
    df["RecencyScore"] = 1 / (df["DaySinceLastOrder"] + 1)

    # One-hot encoding lalu samakan dengan kolom training
    # (kategori 'baseline' hasil drop_first otomatis bernilai 0 semua)
    df = pd.get_dummies(df[NUM_COLS + ["CashbackPerOrder", "RecencyScore"] + CAT_COLS],
                        columns=CAT_COLS)
    return df.reindex(columns=feature_columns, fill_value=0).astype(float)


def predict(bundle, df_raw):
    """Return (probabilitas churn, label 0/1)."""
    X = build_features(df_raw, bundle["feature_columns"], bundle.get("num_defaults"))
    Xs = bundle["scaler"].transform(X)
    probs = bundle["model"].predict_proba(Xs)[:, 1]
    labels = (probs >= bundle["threshold"]).astype(int)
    return probs, labels
