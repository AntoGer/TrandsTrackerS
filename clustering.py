import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class DailyClusterer:
    def __init__(self, semantic_weight=0.60, entity_weight=0.40, merge_threshold=0.60):
        self.semantic_weight = semantic_weight
        self.entity_weight = entity_weight
        self.distance_threshold = 1.0 - merge_threshold

    def _compute_jaccard_matrix(self, entity_lists):
        n = len(entity_lists)
        jaccard_matrix = np.zeros((n, n))
        sets = [set(e) for e in entity_lists]
        
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    jaccard_matrix[i, j] = 1.0
                    continue
                
                set_i = sets[i]
                set_j = sets[j]
                
                intersection = len(set_i.intersection(set_j))
                union = len(set_i.union(set_j))
                
                if union == 0:
                    sim = 0.0 
                else:
                    sim = intersection / union
                
                jaccard_matrix[i, j] = sim
                jaccard_matrix[j, i] = sim
                
        return jaccard_matrix

    def _extract_keywords(self, texts):
        if not texts: return []
        try:
            vectorizer = TfidfVectorizer(stop_words='english', max_features=50)
            tfidf = vectorizer.fit_transform(texts)
            words = np.array(vectorizer.get_feature_names_out())
            scores = np.asarray(tfidf.sum(axis=0)).flatten()
            top_indices = scores.argsort()[::-1][:5]
            return words[top_indices].tolist()
        except:
            return []

    def cluster_day(self, df_day, embeddings_day, day_str):
        if len(df_day) < 2:
            return []

        # 1. Compute Semantic Similarity
        semantic_sim = cosine_similarity(embeddings_day)
        
        # 2. Compute Entity Similarity
        entity_lists = df_day['entities'].tolist()
        entity_sim = self._compute_jaccard_matrix(entity_lists)
        
        # 3. Weighted Combination
        hybrid_sim = (semantic_sim * self.semantic_weight) + (entity_sim * self.entity_weight)
        
        # --- NEW: Semantic Override ---
        # If the semantic similarity is extremely high, we trust it 
        # even if entities don't match (e.g., "Shutdown Layoffs" vs "Shutdown Bill").
        override_mask = semantic_sim > 0.85
        # Set those pairs to a high score (0.80) to ensure they merge
        hybrid_sim[override_mask] = np.maximum(hybrid_sim[override_mask], 0.80)
        # ------------------------------
        
        # 4. Convert to Distance
        distance_matrix = 1 - hybrid_sim
        distance_matrix[distance_matrix < 0] = 0

        # 5. Cluster
        model = AgglomerativeClustering(
            n_clusters=None,
            metric='precomputed',
            linkage='average',
            distance_threshold=self.distance_threshold
        )
        
        labels = model.fit_predict(distance_matrix)
        unique_labels = set(labels)
        
        clusters = []
        
        for label in unique_labels:
            if label == -1: continue 
            
            mask = labels == label
            cluster_docs = df_day[mask]
            
            centroid = np.mean(embeddings_day[mask], axis=0)
            centroid = centroid / np.linalg.norm(centroid)
            keywords = self._extract_keywords(cluster_docs['title'].tolist())
            
            articles_metadata = []
            for _, row in cluster_docs.iterrows():
                articles_metadata.append({
                    'date': row['date'],
                    'title': row['title'],
                    'source': row['source'],
                    'link': row.get('link', ''),
                    'description': row.get('description', ''),
                    'entities': row['entities']
                })

            clusters.append({
                'day': day_str,
                'cluster_id': f"{day_str}_{label}",
                'size': int(np.sum(mask)),
                'titles': cluster_docs['title'].tolist(),
                'centroid': centroid,
                'keywords': keywords,
                'representative_doc': cluster_docs.iloc[0]['title'],
                'articles': articles_metadata
            })
            
        return clusters