# Ứng dụng các thuật toán Học máy trong bài toán dự đoán nguy cơ đột quỵ

Đồ án / Tiểu luận môn **Học máy** — Trường Đại học Thủy Lợi (TLU).

## 1. Giới thiệu bài toán & Dữ liệu
- **Dữ liệu:** Stroke Prediction Dataset (`stroke_data.csv`, **5.110** mẫu, **11** đặc trưng đầu vào, **1** nhãn mục tiêu `stroke`).
- **Đặc điểm dữ liệu thực tế:**
  - Khuyết thiếu 201 giá trị `bmi` (3.93%) $\rightarrow$ xử lý bằng `SimpleImputer(strategy="median")` trên tập Train.
  - Kết hợp biến số (`age`, `avg_glucose_level`, `bmi`) và biến phân loại (`gender`, `ever_married`, `work_type`, `residence_type`, `smoking_status`) $\rightarrow$ `StandardScaler` + `OneHotEncoder` (**21 đặc trưng**).
  - **Mất cân bằng lớp nghiêm trọng:** 95.13% Không đột quỵ (`0`) vs 4.87% Đột quỵ (`1`) $\rightarrow$ chia Train/Test (80/20) bằng **Stratified Sampling** (`4088 / 1022`).

## 2. Quy trình thực hiện (Chuẩn giáo trình)
1. **Tiền xử lý & Chia dữ liệu (`data_utils.py`)**
2. **Học không giám sát (`step1_eda_unsupervised.py`)**:
   - Khám phá mất cân bằng lớp & phân cụm **K-means + Elbow Method**.
   - Giảm chiều dữ liệu **PCA**: **9/21** thành phần chính giữ được $\ge 90\%$ phương sai, **11/21** giữ được $\ge 95\%$ phương sai.
3. **Huấn luyện, Model Selection & Đánh giá (`step2_train_evaluate.py`)**:
   - Chọn siêu tham số bằng **5-Fold Stratified Cross-Validation** (tối ưu `F1-score`).
   - So sánh 5 mô hình: **Logistic Regression**, **Decision Tree (CART)**, **SVM (RBF Kernel)**, **Random Forest (Bagging + OOB)** và **Gradient Boosting**.
   - Đánh giá trên tập Test bằng **Accuracy, Precision, Recall, F1-score, Confusion Matrix, Learning Curve** và thời gian huấn luyện.

## 3. Kết quả thực nghiệm trên tập Test (50 ca đột quỵ)

| Mô hình | Best Params (5-Fold CV) | Accuracy | Precision | Recall | F1-score | Thời gian |
|---|---|---|---|---|---|---|
| **Logistic Regression** *(balanced)* | `C=0.01` | 0.7407 | 0.1356 | **0.8000** | **0.2319** | 1.41s |
| **Random Forest (Bagging)** *(balanced)* | `max_depth=8` (`OOB=0.7534`) | 0.7886 | 0.1391 | 0.6400 | 0.2286 | 1.34s |
| **SVM (RBF Kernel)** *(balanced)* | `C=1.0, gamma=0.05` (`SV=2053`) | 0.7202 | 0.1242 | 0.7800 | 0.2143 | 0.74s |
| **Decision Tree (CART)** *(balanced)* | `max_depth=10, min_samples_leaf=20` | 0.7710 | 0.1260 | 0.6200 | 0.2095 | **0.18s** |
| **Gradient Boosting** *(không cân bằng)* | `lr=0.1, max_depth=3` | **0.9501** | **0.4286** | **0.0600** | **0.1053** | 1.41s |

> **Nhận xét quan trọng:** Dù **Gradient Boosting** đạt `Accuracy = 95.01%`, nhưng **Recall chỉ đạt 6%** (bỏ sót 47/50 ca đột quỵ). Với bài toán sàng lọc y tế, **Logistic Regression** (`class_weight="balanced"`) đạt **Recall = 80%** (phát hiện 40/50 ca) và **F1-score = 0.2319** là lựa chọn hiệu quả và an toàn hơn.

## 4. Cách chạy chương trình
```bash
pip install numpy matplotlib scikit-learn
python3 main.py
```
Toàn bộ biểu đồ sẽ được tự động xuất vào thư mục `outputs/`.
