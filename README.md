import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv('data.csv')

print("\nПоиск оптимального K...")
silhouette_scores = []
k_values = range(2, 9)

for k in k_values:
    print(f"Обработка K={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=5)
    labels = kmeans.fit_predict(df)  # используем df, а не X_scaled
    score = silhouette_score(df, labels)
    silhouette_scores.append(score)
    print(f"  Silhouette score: {score:.4f}")

optimal_k = k_values[np.argmax(silhouette_scores)]
print(f"\nОптимальное количество кластеров: {optimal_k}")

print("\nФинальная кластеризация...")
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(df)

plt.figure(figsize=(10, 6))
plt.plot(k_values, silhouette_scores, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Количество кластеров (K)', fontsize=12)
plt.ylabel('Silhouette Score', fontsize=12)
plt.title('Выбор оптимального количества кластеров', fontsize=14)
plt.grid(True, alpha=0.3)
plt.axvline(x=optimal_k, color='r', linestyle='--', 
            label=f'Оптимальное K={optimal_k} (score={max(silhouette_scores):.3f})')
plt.legend()
plt.show()

print("\nРаспределение по кластерам:")
print(df['Cluster'].value_counts().sort_index())

