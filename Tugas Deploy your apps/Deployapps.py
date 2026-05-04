import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Konfigurasi Halaman
st.set_page_config(page_title="Dashboard K-Means Clustering", layout="wide")

st.title('Dashboard Segmentasi Pelanggan (K-Means)')
st.markdown("### Tugas Praktikum Data Mining - Clustering dengan K-Means")

# PART I: LOAD DATA
@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")
    return data

try:
    df = load_data()
    
    # Tampilkan info dataset di sidebar
    st.sidebar.header('Informasi Dataset')
    st.sidebar.write(f"Total data: {len(df)} pelanggan")
    st.sidebar.write(f"Fitur: {', '.join(df.columns)}")
    
    # SIDEBAR PENGATURAN
    st.sidebar.header('Pengaturan Cluster')
    n_clusters = st.sidebar.slider('Pilih Jumlah Cluster (K):', 2, 10, 5, 
                                    help="Gunakan Metode Elbow untuk menentukan K optimal")
    
    # OPSI STANDARDISASI
    use_scaling = st.sidebar.checkbox('Standardisasi Data (Z-Score)', value=True,
                                       help="Menyamakan skala fitur agar tidak bias")
    
    # TABEL DATA
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader('Preview Dataset Mall Customers')
        st.dataframe(df.head(10))
    with col2:
        st.subheader('Ringkasan Statistik')
        st.write(df.describe())

    st.divider()

    # PROSES K-MEANS
    # Mengambil fitur Annual Income (index 3) dan Spending Score (index 4)
    X_raw = df.iloc[:, [3, 4]].values
    feature_names = ['Annual Income (k$)', 'Spending Score (1-100)']
    
    # Standardisasi jika dipilih
    if use_scaling:
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)
        st.sidebar.info("Data telah distandardisasi (mean=0, std=1)")
    else:
        X = X_raw
        st.sidebar.warning("Data tidak distandardisasi - skala fitur berbeda")
    
    # Menghitung WCSS untuk Elbow Method
    wcss = []
    for i in range(1, 11):
        kmeans_temp = KMeans(n_clusters=i, init='k-means++', random_state=14, n_init=10)
        kmeans_temp.fit(X)
        wcss.append(kmeans_temp.inertia_)

    # VISUALISASI
    st.header('Visualisasi Hasil Clustering')
    
    tab1, tab2, tab3 = st.tabs(["Metode Elbow", "Hasil Cluster", "Analisis Cluster"])
    
    with tab1:
        st.write("### Metode Elbow untuk Menentukan K Optimal")
        st.write("Cari titik 'elbow' (lengkungan) dimana penurunan WCSS mulai melambat.")
        
        fig_elbow, ax_elbow = plt.subplots(figsize=(10, 5))
        ax_elbow.plot(range(1, 11), wcss, marker='o', linewidth=2, markersize=8)
        ax_elbow.set_title('The Elbow Method', fontsize=14)
        ax_elbow.set_xlabel('Number of Clusters (K)', fontsize=12)
        ax_elbow.set_ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
        ax_elbow.grid(True, alpha=0.3)
        
        # Tandai nilai K yang dipilih
        ax_elbow.axvline(x=n_clusters, color='red', linestyle='--', alpha=0.7, 
                         label=f'K terpilih = {n_clusters}')
        ax_elbow.legend()
        
        st.pyplot(fig_elbow)
    
    with tab2:
        # Menjalankan KMeans
        kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=14, n_init=10)
        y_kmeans = kmeans.fit_predict(X)
        df['Cluster'] = y_kmeans
        
        st.write(f"### Hasil Segmentasi dengan {n_clusters} Cluster")
        
        # Untuk plotting, gunakan data asli agar lebih mudah dibaca
        if use_scaling:
            # Inverse transform centroid untuk plotting di skala asli
            centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
            X_plot = X_raw
        else:
            centers_original = kmeans.cluster_centers_
            X_plot = X_raw
        
        fig_cluster, ax_cluster = plt.subplots(figsize=(10, 6))
        
        # Scatter plot dengan warna per cluster
        scatter = sns.scatterplot(x=X_plot[:, 0], y=X_plot[:, 1], 
                                  hue=df['Cluster'], 
                                  palette='viridis', 
                                  s=100, 
                                  alpha=0.7,
                                  ax=ax_cluster)
        
        # Plot Centroids
        ax_cluster.scatter(centers_original[:, 0], centers_original[:, 1], 
                          c='red', s=300, marker='X', 
                          edgecolors='black', linewidths=2,
                          label='Centroids', zorder=5)
        
        ax_cluster.set_title(f'Customer Segments (K={n_clusters})', fontsize=14)
        ax_cluster.set_xlabel('Annual Income (k$)', fontsize=12)
        ax_cluster.set_ylabel('Spending Score (1-100)', fontsize=12)
        ax_cluster.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax_cluster.grid(True, alpha=0.3)
        
        st.pyplot(fig_cluster)
        
        # Tampilkan karakteristik setiap cluster
        st.write("### Karakteristik Rata-rata per Cluster")
        cluster_summary = df.groupby('Cluster').agg({
            'Annual Income (k$)': 'mean',
            'Spending Score (1-100)': 'mean',
            'CustomerID': 'count'
        }).round(2)
        cluster_summary.columns = ['Rata-rata Income', 'Rata-rata Spending Score', 'Jumlah Pelanggan']
        st.dataframe(cluster_summary)
    
    with tab3:
        st.write("### Analisis Setiap Cluster")
        
        # Interpretasi cluster berdasarkan posisi
        for cluster_id in sorted(df['Cluster'].unique()):
            cluster_data = df[df['Cluster'] == cluster_id]
            avg_income = cluster_data['Annual Income (k$)'].mean()
            avg_spending = cluster_data['Spending Score (1-100)'].mean()
            count = len(cluster_data)
            
            # Klasifikasi tipe pelanggan
            if avg_income > 60 and avg_spending > 60:
                tipe = "Premium Loyal (Income Tinggi, Spending Tinggi)"
                rekomendasi = "Program loyalitas premium, produk eksklusif"
            elif avg_income > 60 and avg_spending <= 40:
                tipe = "Pemilih (Income Tinggi, Spending Rendah)"
                rekomendasi = "Promosi terarah, bundling produk"
            elif avg_income <= 40 and avg_spending > 60:
                tipe = "Potensial (Income Rendah, Spending Tinggi)"
                rekomendasi = "Program cicilan, diskon membership"
            elif avg_income <= 40 and avg_spending <= 40:
                tipe = "Hemat (Income Rendah, Spending Rendah)"
                rekomendasi = "Promosi basic, flash sale"
            else:
                tipe = "Menengah"
                rekomendasi = "Strategi umum, retensi"
            
            with st.expander(f"Cluster {cluster_id} - {tipe} ({count} pelanggan)"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Rata-rata Income", f"{avg_income:.0f} k$")
                    st.metric("Rata-rata Spending", f"{avg_spending:.0f}")
                with col_b:
                    st.metric("Persentase", f"{(count/len(df))*100:.1f}%")
                    st.info(f"Rekomendasi: {rekomendasi}")

    st.divider()

    # INTERACTIVE WIDGETS
    st.header('Filter dan Analisis Interaktif')
    
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        pilih_cluster = st.selectbox('Lihat data pelanggan di Cluster:', 
                                      sorted(df['Cluster'].unique()))
    with col_f2:
        show_columns = st.multiselect('Pilih kolom yang ditampilkan:', 
                                       df.columns.tolist(),
                                       default=['CustomerID', 'Gender', 'Age', 
                                                'Annual Income (k$)', 'Spending Score (1-100)', 'Cluster'])
    
    df_filtered = df[df['Cluster'] == pilih_cluster]
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Anggota", len(df_filtered))
    c2.metric("Rata-rata Income", f"{round(df_filtered['Annual Income (k$)'].mean(), 2)} k$")
    c3.metric("Rata-rata Spending Score", f"{round(df_filtered['Spending Score (1-100)'].mean(), 2)}")
    
    # Distribusi Gender
    st.write("#### Distribusi Gender dalam Cluster")
    gender_dist = df_filtered['Gender'].value_counts()
    st.bar_chart(gender_dist)
    
    st.write(f"#### Daftar Pelanggan di Cluster {pilih_cluster}")
    st.dataframe(df_filtered[show_columns] if show_columns else df_filtered)

    # DOWNLOAD
    st.divider()
    st.header('Download Hasil')
    
    csv = df.to_csv(index=False).encode('utf-8')
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            label="Download Hasil Clustering (CSV)",
            data=csv,
            file_name=f"hasil_clustering_K{n_clusters}.csv",
            mime="text/csv"
        )
    with col_d2:
        st.info(f"Total {len(df)} data pelanggan dengan {n_clusters} cluster")

except FileNotFoundError:
    st.error("File 'Mall_Customers.csv' tidak ditemukan")
    st.markdown("""
    Cara mengatasi:
    1. Pastikan file Mall_Customers.csv ada di folder yang sama dengan script
    2. Atau upload file melalui form di bawah:
    """)
    
    uploaded_file = st.file_uploader("Upload file CSV", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("File berhasil diupload")
        st.rerun()

except Exception as e:
    st.error(f"Terjadi kesalahan: {e}")
    st.markdown("Pastikan dataset memiliki kolom: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)")