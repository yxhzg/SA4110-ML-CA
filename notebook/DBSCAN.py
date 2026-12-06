import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

df = pd.read_csv(
    r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\data\binning_version.csv"
)
sample_df = df.sample(n=2000, random_state=42)



score = {}
eps_values = [0.5, 0.8, 1.0, 1.2]  # if the value over 1.5 it would only leave 1 cluster
cluster_counts = []

for i in eps_values:
     
    dbscan = DBSCAN(eps=i, min_samples=5)
    cluster_labels = dbscan.fit_predict(sample_df)
    print(cluster_labels[0:10])
    print(pd.Series(cluster_labels).value_counts())    
    score[i] = silhouette_score(sample_df, cluster_labels)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    cluster_counts.append(n_clusters)
       
print(score)

# testing for different epi and min_samples
'''
for i in eps_values:

    for j in [5, 10, 15]:
    
        if i in (1.0, 1.2):
            dbscan = DBSCAN(eps=i, min_samples=5)
            cluster_labels = dbscan.fit_predict(sample_df)
            print(cluster_labels[0:10])
            print(pd.Series(cluster_labels).value_counts())
            
            if i in (1.0, 1.2):
                score[i] = silhouette_score(sample_df, cluster_labels)
        else:
            continue

print(score)
'''
# AI improve my code to generate easy-reading outcome below
'''
score = {}
eps_values = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]

for i in eps_values:
    for j in [5, 6, 8]:
        if i in (1.0, 1.2):
            dbscan = DBSCAN(eps=i, min_samples=j)
            cluster_labels = dbscan.fit_predict(sample_df)

            print(f"\n===== eps={i}, min_samples={j} =====")
            print("Cluster distribution:")
            print(pd.Series(cluster_labels).value_counts().sort_index())

            # Exclude noise
            mask = cluster_labels != -1
            n_clusters = len(set(cluster_labels[mask]))
            n_noise = sum(cluster_labels == -1)

            if 2 <= n_clusters < mask.sum():
                score[(i, j)] = silhouette_score(
                    sample_df[mask],
                    cluster_labels[mask]
                )
            else:
                score[(i, j)] = None

            print("Number of clusters:", n_clusters)
            print("Noise points:", n_noise)
            print("Silhouette Score:", score[(i, j)])

        else:
            continue

print("\n===== Final Comparison =====")

for (eps, min_samples), result in score.items():
    print(f"eps={eps}, min_samples={min_samples}, Silhouette={result}")
'''
plt.figure(figsize=(9, 5))

plt.plot(
    eps_values,
    cluster_counts,
    marker='o'
)

plt.xlabel("eps")
plt.ylabel("Number of Clusters")
plt.title("DBSCAN: Number of Clusters vs eps")

plt.xticks(eps_values)
plt.grid(True, alpha=0.3)

plt.show()

# plot the samples
for i in np.unique(cluster_labels):
    plt.scatter(
        sample_df.iloc[cluster_labels == i, 0],
        sample_df.iloc[cluster_labels == i, 1],
         label="Noise" if i == -1 else "Cluster " + str(i + 1)
    )

plt.title("DBSCAN Results")
plt.xlabel(sample_df.columns[0])
plt.ylabel(sample_df.columns[1])
plt.legend()

plt.show()