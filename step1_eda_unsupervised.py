"""
===============================================================================
BƯỚC 1: KHÁM PHÁ DỮ LIỆU & HỌC KHÔNG GIÁM SÁT (K-MEANS & PCA)
Thuộc Chương 6.1 (Clustering), Chương 6.2 (PCA) & Chương 8 (Mất cân bằng lớp)
===============================================================================
MỤC TIÊU:
  1. Trực quan hóa sự mất cân bằng dữ liệu (~95% Không đột quỵ vs ~5% Đột quỵ)
     -> Giải thích vì sao KHÔNG ĐƯỢC chỉ nhìn Accuracy khi đánh giá mô hình.
  2. Chạy K-means + Elbow Method (Chương 6.1) để khám phá cấu trúc cụm tự nhiên.
  3. Chạy PCA (Chương 6.2) để:
       - Xem cần bao nhiêu thành phần chính để giữ >= 90% thông tin (phương sai).
       - Chiếu dữ liệu nhiều chiều xuống 2D (PC1, PC2) để quan sát phân bố 2 lớp.
===============================================================================
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from data_utils import load_and_split_data, OUTPUT_DIR


def run_unsupervised_analysis(X_train, y_train):
    # -----------------------------------------------------------------------
    # 1. K-MEANS & PHƯƠNG PHÁP KHUỶU TAY (ELBOW METHOD - CHƯƠNG 6.1)
    # -----------------------------------------------------------------------
    print("\n=== [CHUONG 6.1] K-MEANS & ELBOW METHOD ===")
    K_range = range(1, 9)
    inertias = []
    for k in K_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        km.fit(X_train)
        inertias.append(km.inertia_)
        print(f"  K = {k} | WCSS (Inertia) = {km.inertia_:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Biểu đồ trái: Mất cân bằng lớp
    counts = [int((y_train == 0).sum()), int((y_train == 1).sum())]
    bars = axes[0].bar(["Khong dot quy (0)", "Dot quy (1)"], counts, color=["steelblue", "tomato"])
    axes[0].set_title("Phan bo nhan tap Train (Mat can bang lop)")
    axes[0].set_ylabel("So luong benh nhan")
    for bar, c in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, c + 50, f"{c}\n({c/len(y_train)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=10)
    axes[0].set_ylim(0, max(counts) * 1.18)

    # Biểu đồ phải: Đường cong Elbow
    axes[1].plot(list(K_range), inertias, marker="o", linewidth=2, color="royalblue")
    axes[1].set_title("Phuong phap Elbow (K-means WCSS)")
    axes[1].set_xlabel("So cum K")
    axes[1].set_ylabel("WCSS (Inertia)")
    axes[1].set_xticks(list(K_range))
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig1_path = os.path.join(OUTPUT_DIR, "fig1_eda_kmeans_elbow.png")
    plt.savefig(fig1_path, dpi=120)
    plt.close()
    print(f"Da luu bieu do: {fig1_path}")

    # -----------------------------------------------------------------------
    # 2. PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA - CHƯƠNG 6.2)
    # -----------------------------------------------------------------------
    print("\n=== [CHUONG 6.2] PHAN TICH THANH PHAN CHINH (PCA) ===")
    pca_full = PCA(random_state=42)
    X_pca = pca_full.fit_transform(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    k_90 = int(np.argmax(cum_var >= 0.90) + 1)
    k_95 = int(np.argmax(cum_var >= 0.95) + 1)
    print(f"  So thanh phan chinh giu >= 90% phuong sai: {k_90}/{X_train.shape[1]}")
    print(f"  So thanh phan chinh giu >= 95% phuong sai: {k_95}/{X_train.shape[1]}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Biểu đồ trái: Phương sai tích lũy
    dims = np.arange(1, len(cum_var) + 1)
    axes[0].plot(dims, cum_var * 100, marker="o", markersize=4, color="darkgreen")
    axes[0].axhline(90, color="orange", linestyle="--", label=f"90% (K={k_90})")
    axes[0].axhline(95, color="red", linestyle="--", label=f"95% (K={k_95})")
    axes[0].set_title("Ty le phuong sai tich luy theo so chieu PCA")
    axes[0].set_xlabel("So thanh phan chinh (K)")
    axes[0].set_ylabel("Phuong sai giu lai (%)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    # Biểu đồ phải: Chiếu dữ liệu lên 2 trục chính đầu tiên (PC1, PC2)
    idx0 = y_train == 0
    idx1 = y_train == 1
    axes[1].scatter(X_pca[idx0, 0], X_pca[idx0, 1], c="steelblue", s=12, alpha=0.35, label="Khong dot quy (0)")
    axes[1].scatter(X_pca[idx1, 0], X_pca[idx1, 1], c="tomato", s=24, alpha=0.85, label="Dot quy (1)")
    axes[1].set_title("Truc quan hoa du lieu tren 2 chieu PCA (PC1 vs PC2)")
    axes[1].set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[1].legend()

    plt.tight_layout()
    fig2_path = os.path.join(OUTPUT_DIR, "fig2_pca_analysis.png")
    plt.savefig(fig2_path, dpi=120)
    plt.close()
    print(f"Da luu bieu do: {fig2_path}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    run_unsupervised_analysis(X_train, y_train)
