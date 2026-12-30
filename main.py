"""
===============================================================================
FILE CHẠY CHÍNH (MAIN)
Đề tài: Ứng dụng các thuật toán Học máy trong bài toán dự đoán nguy cơ đột quỵ
===============================================================================
Chạy toàn bộ pipeline:
  1. Tiền xử lý & Chia dữ liệu phân tầng (data_utils.py)
  2. Khám phá dữ liệu, K-means + Elbow & PCA (step1_eda_unsupervised.py)
  3. Huấn luyện, 5-Fold CV & Đánh giá 5 mô hình (step2_train_evaluate.py)
===============================================================================
"""
from data_utils import load_and_split_data
from step1_eda_unsupervised import run_unsupervised_analysis
from step2_train_evaluate import train_and_evaluate_models


def main():
    print("=================================================================")
    print("DE TAI: UNG DUNG HOC MAY TRONG DU DOAN NGUY CO DOT QUY")
    print("=================================================================")
    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    run_unsupervised_analysis(X_train, y_train)
    train_and_evaluate_models(X_train, X_test, y_train, y_test)
    print("\nHoan thanh! Toan bo bieu do da duoc luu trong thu muc 'outputs/'.")


if __name__ == "__main__":
    main()
