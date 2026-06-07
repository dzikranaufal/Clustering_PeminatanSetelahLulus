import pandas as pd
import math
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def euclidean(data, centroid):
    total = 0
    for i in range(len(data)):
        total += (data[i] - centroid[i]) ** 2
    return math.sqrt(total)


def input_centroid(K, jumlah_atribut):
    centroid = []

    for i in range(K):
        print(f"Centroid {i + 1}")
        titik = []
        for j in range(jumlah_atribut):
            nilai = float(input(f"Atribut {j + 1}: "))
            nilai = (nilai - 1) / (5 - 1)
            titik.append(nilai)
        centroid.append(titik)
        print()

    return centroid


def hitung_cluster(df, centroid): 
    cluster_data = [[] for _ in range(len(centroid))]
    label_cluster = []

    for index, row in df.iterrows():
        nama = row["Nama"]
        data = row.iloc[1:].tolist()
        # print(f"{nama} = {data}")
        semua_jarak = []

        for i in range(len(centroid)):
            jarak = euclidean(data, centroid[i])
            semua_jarak.append(jarak)
            # print(f"Jarak ke C{i+1} = {jarak:.3f}")
        cluster = semua_jarak.index(min(semua_jarak))
        cluster_data[cluster].append(data)
        label_cluster.append(cluster)
        # print(f"{nama} Masuk Cluster {cluster + 1}")
        # print()

    return cluster_data, label_cluster


def hitung_centroid_baru(cluster_data):
    centroid_baru = []

    for cluster in cluster_data:
        jumlah_data = len(cluster)
        jumlah_atribut = len(cluster[0])
        centroid = []
        for i in range(jumlah_atribut):
            total = 0
            for data in cluster:
                total += data[i]
            rata_rata = total / jumlah_data
            centroid.append(rata_rata)
        centroid_baru.append(centroid)

    return centroid_baru


def cek_konvergen(centroid_lama, centroid_baru, tolerance=0.0001):
    for i in range(len(centroid_lama)):
        for j in range(len(centroid_lama[i])):
            selisih = abs(centroid_lama[i][j] - centroid_baru[i][j])
            if selisih > tolerance:
                return False
    return True


def silhouette_score_manual(df, label_cluster):
    X = df.iloc[:, 1:].values.tolist()
    semua_s = []
    cluster_s = {}
    for c in set(label_cluster):
        cluster_s[c] = []
    for i in range(len(X)):
        data_i = X[i]
        cluster_i = label_cluster[i]
        
        #buat a(i)
        dalam_cluster = []
        for j in range(len(X)):
            if i != j and label_cluster[j] == cluster_i:
                dalam_cluster.append(euclidean(data_i, X[j]))
        if len(dalam_cluster) > 0:
            a = sum(dalam_cluster) / len(dalam_cluster)
        else:
            a = 0

        #buat b(i)
        rata_cluster_lain = []
        for c in set(label_cluster):
            if c != cluster_i:
                jarak_cluster = []
                for j in range(len(X)):
                    if label_cluster[j] == c:
                        jarak_cluster.append(euclidean(data_i, X[j]))
                rata_cluster = (sum(jarak_cluster) /len(jarak_cluster))
                rata_cluster_lain.append(rata_cluster)

        b = min(rata_cluster_lain)
        s = (b - a) / max(a, b)

        semua_s.append(s)
        cluster_s[cluster_i].append(s)

        # print(
        #     f"Data {i+1}: "
        #     f"a={a:.3f}, "
        #     f"b={b:.3f}, "
        #     f"s={s:.3f}"
        # )

    print("\nSilhouette Per Cluster")

    for c in sorted(cluster_s.keys()):
        rata_cluster = (sum(cluster_s[c]) / len(cluster_s[c]))

        print(
            f"Cluster {c+1}: "
            f"{rata_cluster:.4f}"
        )

    overall = (sum(semua_s) / len(semua_s))

    return overall

def main():
    df = pd.read_csv("data_siswa.csv", sep=";")

    df["A1_bingung"] = 6 - df["A1"]
    df["Kerja"] = df[["A2", "B2", "C5", "D1"]].mean(axis=1)
    df["Kuliah"] = df[["A3", "B1", "C4", "D2", "C2"]].mean(axis=1)
    df["Bingung"] = df[["D4", "A1_bingung"]].mean(axis=1)

    df["Kerja"] = (df["Kerja"] - 1) / 4
    df["Kuliah"] = (df["Kuliah"] - 1) / 4
    df["Bingung"] = (df["Bingung"] - 1) / 4

    df_cluster = df[["Nama", "Kerja", "Kuliah", "Bingung"]]

    K = 3

    jumlah_atribut = len(df_cluster.columns) - 1
    centroid = input_centroid(K, jumlah_atribut)
    iterasi = 1

    while True:
        print(f"\n===== ITERASI {iterasi} =====")

        cluster_data, label_cluster = hitung_cluster(df_cluster, centroid)
        centroid_baru = hitung_centroid_baru(cluster_data)

        print("Centroid Baru")
        for i in range(len(centroid_baru)):
            print(f"C{i+1} = {[round(x, 2) for x in centroid_baru[i]]}")
        if cek_konvergen(centroid, centroid_baru):
            print(f"\nKonvergen pada iterasi ke-{iterasi}")
            break
        centroid = centroid_baru
        iterasi += 1

    score = silhouette_score_manual(df_cluster, label_cluster)
    print()
    print(f"Silhouette Score = {score:.4f}")
    print("\nIsi Cluster Akhir")

    for i in range(len(cluster_data)):
        print(f"Cluster {i+1}")
        for j in range(len(label_cluster)):
            if label_cluster[j] == i:
                nama = df_cluster.iloc[j]["Nama"]
                data = df_cluster.iloc[j, 1:].tolist()
                print(f"{nama} = {data}")
        print()

    for i in range(K):
        jumlah = label_cluster.count(i)
        print(f"Cluster {i+1} = {jumlah} siswa")

    X = df_cluster.iloc[:, 1:].values

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    plt.figure()

    for i in range(K):
        x = []
        y = []
        for j in range(len(label_cluster)):
            if label_cluster[j] == i:
                x.append(X_pca[j][0])
                y.append(X_pca[j][1])
        plt.scatter(x, y, label=f"Cluster {i+1}")

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.show()
    
main()

