"""
===============================================================================
BƯỚC 2: HUẤN LUYỆN, CHỌN THAM SỐ & ĐÁNH GIÁ MÔ HÌNH
Thuộc Chương 2.2, 4.2, 5.1, 5.2, 7 & 8 (Evaluation - Thân Quang Khoát)
===============================================================================
QUY TRÌNH CHUẨN CHƯƠNG 8:
  1. Model Selection trên tập Train bằng 5-Fold Stratified Cross-Validation
     (chọn siêu tham số C cho Logistic/SVM, max_depth cho CART/RF...).
  2. Xử lý mất cân bằng lớp bằng class_weight='balanced' (phạt nặng hơn nếu
     bỏ sót ca đột quỵ).
  3. Huấn luyện lại mô hình tốt nhất trên toàn bộ tập Train và đo thời gian
     huấn luyện (Efficiency).
  4. Chấm điểm khách quan trên tập Test với đầy đủ các tiêu chí:
     Accuracy, Precision, Recall, F1-score, Confusion Matrix & Learning Curve.
===============================================================================
"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, GridSearchCV, learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from data_utils import load_and_split_data, OUTPUT_DIR


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Định nghĩa 5 mô hình chuẩn giáo trình TLU + không gian siêu tham số cần dò
    model_configs = [
        (
            "Logistic Regression",
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            {"C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "Decision Tree (CART)",
            DecisionTreeClassifier(criterion="gini", class_weight="balanced", random_state=42),
            {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [5, 10, 20]},
        ),
        (
            "SVM (RBF Kernel)",
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
            {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.05]},
        ),
        (
            "Random Forest (Bagging)",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                oob_score=True,
                random_state=42,
                n_jobs=-1,
            ),
            {"max_depth": [5, 8, 12]},
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(n_estimators=150, random_state=42),
            {"learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
        ),
    ]

    results = []
    best_estimators = {}

    print("\n=== [CHUONG 8] MODEL SELECTION (5-FOLD CV, TOI UU F1-SCORE) ===")
    for name, base_model, param_grid in model_configs:
        t0 = time.time()
        # Dùng F1-score làm tiêu chí chọn tham số vì dữ liệu mất cân bằng (~4.9% dương)
        grid = GridSearchCV(
            base_model,
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        train_time = time.time() - t0

        best_model = grid.best_estimator_
        best_estimators[name] = best_model
        y_pred = best_model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        extra_info = ""
        if name == "SVM (RBF Kernel)":
            extra_info = f" | Support Vectors = {best_model.n_support_.sum()}"
        elif name == "Random Forest (Bagging)":
            extra_info = f" | OOB Acc = {best_model.oob_score_:.4f}"

        print(f"\n[{name}]")
        print(f"  Best params   : {grid.best_params_} (CV F1 = {grid.best_score_:.4f}){extra_info}")
        print(f"  Test metrics  : Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | Time={train_time:.2f}s")
        print(f"  Confusion Mat : TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")

        results.append({
            "name": name,
            "acc": acc,
            "prec": prec,
            "rec": rec,
            "f1": f1,
            "time": train_time,
            "cm": cm,
        })

    # -----------------------------------------------------------------------
    # VẼ BIỂU ĐỒ 3: SO SÁNH METRICS CÁC MÔ HÌNH
    # -----------------------------------------------------------------------
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    w = 0.2

    plt.figure(figsize=(12, 5.5))
    plt.bar(x - 1.5 * w, [r["acc"] for r in results], width=w, label="Accuracy")
    plt.bar(x - 0.5 * w, [r["prec"] for r in results], width=w, label="Precision")
    plt.bar(x + 0.5 * w, [r["rec"] for r in results], width=w, label="Recall (Quan trong nhat)")
    plt.bar(x + 1.5 * w, [r["f1"] for r in results], width=w, label="F1-score")

    plt.xticks(x, names, rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Diem so (0 - 1)")
    plt.title("So sanh hieu nang cac mo hinh tren tap Test (Chuong 8)")
    plt.legend()
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    fig3_path = os.path.join(OUTPUT_DIR, "fig3_model_comparison.png")
    plt.savefig(fig3_path, dpi=120)
    plt.close()
    print(f"\nDa luu bieu do: {fig3_path}")

    # -----------------------------------------------------------------------
    # VẼ BIỂU ĐỒ 4: CONFUSION MATRIX CỦA CÁC MÔ HÌNH
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(results), figsize=(18, 3.8))
    for ax, r in zip(axes, results):
        disp = ConfusionMatrixDisplay(confusion_matrix=r["cm"], display_labels=["No Stroke", "Stroke"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{r['name']}\nF1={r['f1']:.2f}, Rec={r['rec']:.2f}")
    plt.tight_layout()
    fig4_path = os.path.join(OUTPUT_DIR, "fig4_confusion_matrices.png")
    plt.savefig(fig4_path, dpi=120)
    plt.close()
    print(f"Da luu bieu do: {fig4_path}")

    # -----------------------------------------------------------------------
    # VẼ BIỂU ĐỒ 5: LEARNING CURVE CỦA MÔ HÌNH TỐT NHẤT (THEO F1-SCORE)
    # -----------------------------------------------------------------------
    best_res = max(results, key=lambda r: r["f1"])
    best_name = best_res["name"]
    best_clf = best_estimators[best_name]

    train_sizes, train_scores, val_scores = learning_curve(
        best_clf, X_train, y_train, cv=cv, scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 6), n_jobs=-1
    )
    plt.figure(figsize=(8, 4.8))
    plt.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train F1-score")
    plt.plot(train_sizes, val_scores.mean(axis=1), "o-", label="Validation F1-score (5-fold CV)")
    plt.title(f"Learning Curve - {best_name}")
    plt.xlabel("So mau huan luyen (Training examples)")
    plt.ylabel("F1-score")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    fig5_path = os.path.join(OUTPUT_DIR, "fig5_learning_curve.png")
    plt.savefig(fig5_path, dpi=120)
    plt.close()
    print(f"Da luu bieu do: {fig5_path}")
    print(f"\n>>> MO HINH TOT NHAT THEO F1-SCORE: {best_name} (F1 = {best_res['f1']:.4f}, Recall = {best_res['rec']:.4f})")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    train_and_evaluate_models(X_train, X_test, y_train, y_test)
