import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

class TrendMerger:
    def __init__(self, sim_threshold=0.85):
        self.sim_threshold = sim_threshold

    def merge_trends(self, trends_list):
        """
        Takes the list of trend objects and merges 'siblings'.
        Example: 'Shutdown Votes' (Trend A) and 'Shutdown Health Fight' (Trend B).
        """
        print(f"Optimizing {len(trends_list)} trends...")
        
        # 1. Extract signatures (Keywords as text)
        trend_texts = []
        for t in trends_list:
            # Combine top keywords into a signature string
            signature = " ".join(t['top_keywords'])
            trend_texts.append(signature)
            
        # 2. Compute TF-IDF similarity between trends
        tfidf = TfidfVectorizer().fit_transform(trend_texts)
        sim_matrix = (tfidf * tfidf.T).toarray()
        
        # 3. Grouping Logic
        merged = []
        seen_indices = set()
        
        # Sort trends by size (biggest swallows smallest)
        # We need to keep track of original indices after sorting
        indexed_trends = sorted(enumerate(trends_list), key=lambda x: x[1]['total_articles'], reverse=True)
        
        for i, trend in indexed_trends:
            if i in seen_indices:
                continue
            
            # Start a new Super Trend
            super_trend = trend.copy()
            super_trend['sub_trends'] = [trend['trend_id']]
            seen_indices.add(i)
            
            # Look for siblings
            for j, sibling in indexed_trends:
                if j in seen_indices:
                    continue
                
                # Check similarity
                sim = sim_matrix[i, j]
                
                # Check time overlap (Trends must coexist to be siblings)
                # Simple overlap check
                start_a, end_a = trend['start'], trend['end']
                start_b, end_b = sibling['start'], sibling['end']
                
                overlap = max(0, (min(end_a, end_b) - max(start_a, start_b)).days)
                
                if sim > self.sim_threshold and overlap > 0:
                    # MERGE
                    print(f"Merging Trend {sibling['trend_id']} into {trend['trend_id']} (Sim: {sim:.2f})")
                    
                    # Combine stats
                    super_trend['total_articles'] += sibling['total_articles']
                    super_trend['start'] = min(super_trend['start'], sibling['start'])
                    super_trend['end'] = max(super_trend['end'], sibling['end'])
                    super_trend['timeline'].extend(sibling['timeline'])
                    super_trend['sub_trends'].append(sibling['trend_id'])
                    
                    seen_indices.add(j)
            
            # Sort timeline by date after merge
            super_trend['timeline'] = sorted(super_trend['timeline'], key=lambda x: x['date'])
            merged.append(super_trend)
            
        return merged