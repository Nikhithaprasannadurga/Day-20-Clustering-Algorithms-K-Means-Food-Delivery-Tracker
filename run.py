from src.clustering import run
if __name__=="__main__":
 r=run()
 print("Food Delivery Tracker - K-Means")
 print(f"Customers: {r['records']:,} | Selected k: {r['best_k']} | Silhouette: {r['best_silhouette']:.4f}")
 print(f"Median generation: {r['median_generation_seconds']:.4f}s")
 print(f"Median clustering + silhouette: {r['median_clustering_and_silhouette_seconds']:.4f}s")
 print(f"Median total: {r['median_total_seconds']:.4f}s")
 print("Outputs saved in outputs/")
