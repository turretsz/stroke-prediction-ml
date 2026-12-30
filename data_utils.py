"""
===============================================================================
MODULE TIỀN XỬ LÝ DỮ LIỆU (DATA UTILS)
Đề tài: Ứng dụng các thuật toán Học máy trong bài toán dự đoán nguy cơ đột quỵ
===============================================================================
Kiến thức áp dụng (Chương 1, 2.2, 8):
  - Đọc dữ liệu thực tế (5.110 mẫu, 11 đặc trưng + 1 nhãn stroke).
  - Xử lý dữ liệu khuyết thiếu (Missing values ở cột 'bmi' = 'N/A').
  - Mã hóa biến phân loại (One-Hot Encoding) & Chuẩn hóa biến số (StandardScaler).
  - Chia tập Train / Test (80/20) theo Chiến lược Lấy mẫu phân tầng
    (Stratified Sampling - Chương 8) để giữ nguyên tỷ lệ ~4.9% đột quỵ ở cả 2 tập.
===============================================================================
"""
import csv
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "stroke_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_COLS = ["age", "avg_glucose_level", "bmi"]
BIN_COLS = ["hypertension", "heart_disease"]
CAT_COLS = ["gender", "ever_married", "work_type", "residence_type", "smoking_status"]


def load_raw_stroke_data(csv_path=DATA_PATH):
    """Đọc file stroke_data.csv bằng thư viện csv chuẩn (không cần pandas)."""
    rows = []
    missing_bmi = 0
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["bmi"] in ("N/A", "", "NA", None):
                missing_bmi += 1
                row["bmi_val"] = np.nan
            else:
                row["bmi_val"] = float(row["bmi"])
            row["age_val"] = float(row["age"])
            row["glucose_val"] = float(row["avg_glucose_level"])
            row["hyper_val"] = int(row["hypertension"])
            row["heart_val"] = int(row["heart_disease"])
            row["stroke_val"] = int(row["stroke"])
            rows.append(row)

    print(f"Tong so mau du lieu       : {len(rows)}")
    print(f"So mau thieu gia tri BMI  : {missing_bmi} ({missing_bmi/len(rows)*100:.2f}%)")
    y = np.array([r["stroke_val"] for r in rows], dtype=int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    print(f"Phan bo nhan (Class 0/1)  : Khong dot quy = {n_neg} ({n_neg/len(y)*100:.2f}%) | "
          f"Dot quy = {n_pos} ({n_pos/len(y)*100:.2f}%)")
    return rows, y


def build_feature_matrix(rows):
    """Tạo ma trận đặc trưng thô (object array) gồm số + phân loại để đưa vào ColumnTransformer."""
    X_num = np.array(
        [[r["age_val"], r["glucose_val"], r["bmi_val"], r["hyper_val"], r["heart_val"]] for r in rows],
        dtype=float,
    )
    X_cat = np.array(
        [[r["gender"], r["ever_married"], r["work_type"], r["residence_type"], r["smoking_status"]] for r in rows],
        dtype=object,
    )
    return X_num, X_cat


def load_and_split_data(test_size=0.2, random_state=42):
    """
    Trả về X_train, X_test đã tiền xử lý sạch sẽ (không bị rò rỉ dữ liệu),
    cùng y_train, y_test và danh sách tên đặc trưng sau One-Hot Encoding.
    """
    rows, y = load_raw_stroke_data()
    X_num, X_cat = build_feature_matrix(rows)

    # Chia Train / Test theo Stratified Sampling (giữ tỷ lệ lớp ~4.9% ở cả 2 tập)
    idx = np.arange(len(y))
    idx_train, idx_test, y_train, y_test = train_test_split(
        idx, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 1. Xử lý biến số: Điền khuyết (median của tập Train) -> Chuẩn hóa StandardScaler
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # Chỉ fit trên tập Train để tránh Data Leakage!
    X_num_train = num_pipe.fit_transform(X_num[idx_train])
    X_num_test = num_pipe.transform(X_num[idx_test])

    # 2. Xử lý biến phân loại: One-Hot Encoding
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat_train = ohe.fit_transform(X_cat[idx_train])
    X_cat_test = ohe.transform(X_cat[idx_test])

    X_train = np.hstack([X_num_train, X_cat_train])
    X_test = np.hstack([X_num_test, X_cat_test])

    feature_names = (
        ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"]
        + list(ohe.get_feature_names_out(CAT_COLS))
    )
    print(f"So dac trung sau One-Hot  : {X_train.shape[1]}")
    print(f"Kich thuoc Train / Test   : {X_train.shape[0]} / {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, feature_names
