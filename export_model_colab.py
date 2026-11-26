# ==== TEMPEL SEBAGAI CELL BARU DI PALING BAWAH NOTEBOOK COLAB ====
# Jalankan SETELAH semua cell sebelumnya (variabel xgb, scaler, X, X_train,
# optimal_threshold harus sudah ada).
import joblib
from google.colab import files

raw_num = ["Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
           "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
           "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
           "DaySinceLastOrder", "CashbackAmount"]

bundle = {
    "model": xgb,                                   # XGBClassifier terlatih
    "scaler": scaler,                               # StandardScaler (fit di train)
    "feature_columns": X.columns.tolist(),          # urutan kolom saat training
    "threshold": float(optimal_threshold),          # threshold optimal
    "num_defaults": X_train[raw_num].median().to_dict(),
}

# 1) Format utama (disarankan untuk XGBoost/sklearn)
joblib.dump(bundle, "churn_model.pkl")
files.download("churn_model.pkl")

# 2) Format .pth (jika tugas mewajibkan ekstensi .pth)
#    torch.save memakai pickle, jadi bisa menyimpan objek XGBoost/sklearn.
import torch
torch.save(bundle, "churn_model.pth")
files.download("churn_model.pth")
print("Selesai. Fitur:", len(bundle["feature_columns"]), "| Threshold:", round(bundle["threshold"], 4))
