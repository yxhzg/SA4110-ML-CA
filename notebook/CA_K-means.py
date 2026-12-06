import pandas as pd
from sklearn.cluster import KMeans
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score


df = pd.read_csv(r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\data\scaler_version.csv")
print(df.head(5))
print(df.shape)
print(df.isna().sum())
'''
model = KMeans(
    n_clusters=3,
    random_state=42
)

cluster_labels = model.fit_predict(df)
print(pd.Series(cluster_labels).value_counts())

df['Cluster'] = cluster_labels
cluster_summary = df.groupby('Cluster')[
    ['Age', 'Rating']
].mean()

print(cluster_summary)

sns.scatterplot(
    data=df,
    x='Age',
    y='Rating',
    hue='Cluster',
    palette='Set1',
    alpha=0.4
)

plt.title('K-Means Clustering (K=3)')
plt.show()
'''

k_values = range(2, 11)
wcss = []
silhouette_scores = []
models = {}

for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
    )
    labels = model.fit_predict(df)

    models[k] = model

    wcss.append(model.inertia_)

    score = silhouette_score(
        df,
        labels,
        sample_size=2000,
        random_state=42
    )

    silhouette_scores.append(score)

    print(f"K={k}, WCSS={model.inertia_:.2f}, Silhouette={score:.3f}")

#base on the final outcome we pick the k = 3, it has the highest silhouette and its wcss improve the most value
best_k = 4
best_model = models[best_k]
best_cluster_labels = best_model.labels_

final_df = df.copy()
print(pd.Series(best_cluster_labels).value_counts)
final_df['prediction'] = best_cluster_labels

original_df = pd.read_csv(
    r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\data\original_cleaned.csv"
)

original_df["Cluster"] = best_cluster_labels


assert len(original_df) == len(best_cluster_labels)

# Add cluster labels to original dataset
original_df["Cluster"] = best_cluster_labels

# Count total records in each cluster
total_reviews = original_df.groupby("Cluster").size()

# Count reviews with non-empty text
valid_reviews = original_df[
    original_df["Review Text"].notna() &
    original_df["Review Text"].str.strip().ne("")
].groupby("Cluster").size()

# Combine results
review_summary = pd.DataFrame({
    "Total_Records": total_reviews,
    "Reviews_With_Text": valid_reviews
}).fillna(0).astype(int)

print(review_summary)


# Analyze each cluster
cluster_summary = original_df.groupby("Cluster").agg(
    Number_of_Reviews=("Age", "count"),
    Average_Age=("Age", "mean"),
    Average_Rating=("Rating", "mean"),
    Recommendation_Rate=("Recommended IND", "mean"),
    Average_Feedback=("Positive Feedback Count", "mean")
)

print(cluster_summary.round(2))

# Department distribution within each cluster
department_distribution = pd.crosstab(
    original_df["Cluster"],
    original_df["Department Name"],
    normalize="index"
) * 100

print(department_distribution.round(2))


sns.scatterplot(
    data=original_df,
    x="Age",
    y="Rating",
    hue="Cluster",
    palette="Set1",
    alpha=0.4,
    s=30
)

plt.title("K-Means Clustering (K=4) - Original Age vs Rating")
plt.xlabel("Age (Years)")
plt.ylabel("Rating (1-5)")
plt.yticks([1, 2, 3, 4, 5])
plt.legend(title="Cluster")
plt.grid(alpha=0.2)

plt.show()