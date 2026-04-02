import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class Deduplicator:
    def __init__(self, similarity_threshold=0.92):
        """
        threshold: Articles with cosine sim > 0.92 are considered the same story.
        """
        self.threshold = similarity_threshold

    def deduplicate(self, df, embeddings):
        """
        Greedy deduplication.
        1. Iterate through articles.
        2. If an article is distinct from the 'kept' set, keep it.
        3. If it's too similar to an existing one, mark as duplicate and map it.
        """
        print("Starting deduplication...")
        n = len(df)
        keep_indices = []
        drop_mapping = {} # Map dropped_index -> kept_index
        
        # Simple greedy approach (O(N^2) worst case, but workable for 4300 docs)
        # For larger datasets, use FAISS or LSH here.
        
        # We process in chunks or just globally since 4300 is small for matrix ops
        # Let's do a global similarity check to be precise
        
        sim_matrix = cosine_similarity(embeddings)
        
        is_kept = np.ones(n, dtype=bool)
        
        # Iterate through the matrix
        # We rely on the fact that df is sorted by date. 
        # We keep the EARLIEST version of a story (or the one that appears first).
        
        for i in range(n):
            if not is_kept[i]:
                continue
            
            keep_indices.append(i)
            
            # Find all future articles that are duplicates of this one
            # We look at i+1 onwards
            similar_mask = sim_matrix[i, i+1:] > self.threshold
            
            # Indices relative to the slice
            dupe_relative_indices = np.where(similar_mask)[0]
            
            # Convert to absolute indices
            dupe_absolute_indices = dupe_relative_indices + (i + 1)
            
            # Mark them as removed
            is_kept[dupe_absolute_indices] = False
            
            # Record mapping (optional, if you want to count 'mentions')
            for dupe_idx in dupe_absolute_indices:
                drop_mapping[dupe_idx] = i

        print(f"Deduplication complete. Reduced {n} -> {len(keep_indices)} articles.")
        
        # Return the subset dataframe and embeddings
        clean_df = df.iloc[keep_indices].copy().reset_index(drop=True)
        clean_embeddings = embeddings[keep_indices]
        
        return clean_df, clean_embeddings