# 1. Import required libs
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

from utils import pretty_log as pl, log_title as lt, line

universities_file = 'resources/universities.csv'

def main():
    print("Hello K-Means Clustering")

    # 2. Import Data
    universities_data = pd.read_csv(universities_file)
    pl(f'Data Imported : {universities_file}', universities_data)

    # 3. Data Understanding
    lt('Understanding Data')
    lt(f'Shape: {universities_data.shape}', sep='-')
    lt('Null Entries', sep='-')
    print(universities_data.isnull().sum())
    lt('Data Types', sep='-')
    print(universities_data.dtypes)
    line('-')

    # 3a. Describe
    desc_t = universities_data.describe().transpose()
    pl('Describe the data', desc_t[['mean', 'std', 'min', 'max']])

    # 4. Data Preparation
    # Nothing to clean, however needs to standardize scaling for columns
    uni_data = universities_data.iloc[:,1:]
    scaler = StandardScaler()
    scaled_uni_data = scaler.fit_transform(uni_data)
    pl(f'Scaled Uni Data : {scaled_uni_data.shape}', scaled_uni_data)

    # 5. Model Building
    k_means_model = KMeans(n_clusters = 3)
    c_pred = k_means_model.fit(scaled_uni_data)

    # 6. Model training
    lt(' k-Means Clustering Model training is complete')
    print(c_pred.cluster_centers_)
    line('.')
    labels = c_pred.labels_
    print(labels)
    universities_data['cluster_group_id'] = labels

    # 7. Model Validation
    pl('Grouped data', universities_data)

    scaled_df = pd.DataFrame(scaled_uni_data)
    plt.figure(figsize=(8, 6))
    plt.scatter(scaled_df.iloc[:, 0], scaled_df.iloc[:, 1], c=labels, cmap="tab10", s=60, edgecolor="k")
    plt.scatter(k_means_model.cluster_centers_[:, 0], k_means_model.cluster_centers_[:, 1],
                c="black", marker="X", s=200, label="Centroids")
    plt.xlabel(scaled_df.columns[0])
    plt.ylabel(scaled_df.columns[1])
    plt.title("K-Means Clusters")
    plt.legend()
    plt.show()