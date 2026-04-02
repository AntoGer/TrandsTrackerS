import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import uuid

class TrendManager:
    def __init__(self, link_threshold=0.60, max_gap_days=3):
        """
        link_threshold: Lowered to 0.60 to allow evolving stories to stay connected.
        """
        self.link_threshold = link_threshold
        self.max_gap_days = max_gap_days
        
        # { trend_id: { 'clusters': [], 'last_active_day': date, 'start_date': date, 'running_centroid': np.array } }
        self.trends = {} 
        self.article_assignments = [] 

    def process_daily_clusters(self, daily_clusters, current_date):
        if not daily_clusters:
            return

        active_trend_ids = []
        trend_signatures = [] # We will use a smarter signature for matching
        
        # 1. Gather active trends
        for t_id, data in self.trends.items():
            days_diff = (current_date - data['last_active_day']).days
            
            if days_diff <= self.max_gap_days:
                active_trend_ids.append(t_id)
                
                # --- ROLLING WINDOW LOGIC ---
                # Instead of just the last cluster, we average the last 3 clusters.
                # This prevents a single "weird day" from breaking the trend chain.
                recent_clusters = data['clusters'][-3:] 
                recent_centroids = [c['centroid'] for c in recent_clusters]
                
                # Average them
                avg_centroid = np.mean(recent_centroids, axis=0)
                # Re-normalize
                avg_centroid = avg_centroid / np.linalg.norm(avg_centroid)
                
                trend_signatures.append(avg_centroid)

        # 2. Match today's clusters to active trends
        if active_trend_ids:
            # Shape: (Num_Trends, Embedding_Dim)
            trend_matrix = np.array(trend_signatures)
            
            for cluster in daily_clusters:
                cluster_centroid = cluster['centroid'].reshape(1, -1)
                
                # Calculate similarity against ALL active trends
                sims = cosine_similarity(cluster_centroid, trend_matrix)[0]
                
                # Find best match
                best_match_idx = np.argmax(sims)
                best_sim = sims[best_match_idx]
                
                # Debug print to see why things aren't linking
                # if best_sim > 0.5:
                #    print(f"Match strength for {cluster['titles'][0][:30]}... : {best_sim:.4f}")

                if best_sim >= self.link_threshold:
                    # Link to existing
                    matched_trend_id = active_trend_ids[best_match_idx]
                    self._add_cluster_to_trend(matched_trend_id, cluster, current_date)
                    
                    # UPDATE the matrix for the next iteration in this loop? 
                    # Ideally yes, but for simplicity/speed we assume daily clusters are distinct enough.
                    # However, we must update the 'running signature' if we wanted perfect real-time, 
                    # but simpler is better here.
                else:
                    # Create new
                    self._create_new_trend(cluster, current_date)
        else:
            # No history exists yet
            for cluster in daily_clusters:
                self._create_new_trend(cluster, current_date)

    def _add_cluster_to_trend(self, trend_id, cluster, date):
        self.trends[trend_id]['clusters'].append(cluster)
        self.trends[trend_id]['last_active_day'] = date
        cluster['trend_id'] = trend_id
        self._record_articles(trend_id, cluster)

    def _create_new_trend(self, cluster, date):
        new_id = str(uuid.uuid4())[:8]
        cluster['trend_id'] = new_id
        self.trends[new_id] = {
            'clusters': [cluster],
            'last_active_day': date,
            'start_date': date
        }
        self._record_articles(new_id, cluster)

    def _record_articles(self, trend_id, cluster):
        for art in cluster['articles']:
            self.article_assignments.append({
                'trend_id': trend_id,
                'cluster_id': cluster['cluster_id'],
                'date': art['date'],
                'source': art['source'],
                'title': art['title'],
                'link': art['link'],
                'description': art['description'][:200]
            })

    def get_trends_summary(self):
        output = []
        for t_id, data in self.trends.items():
            clusters = data['clusters']
            if len(clusters) < 2: continue 
            
            # Calculate trend-level keywords (more robust than single day)
            all_titles = []
            for c in clusters:
                all_titles.extend(c['titles'])
            
            # Recalculate keywords for the WHOLE trend
            # We can just take the most recent day's keywords for simplicity, 
            # or the longest day. Let's use the most recent day as it's "current status"
            keywords = clusters[-1]['keywords']

            summary = {
                'trend_id': t_id,
                'start': data['start_date'],
                'end': data['last_active_day'],
                'total_articles': sum(c['size'] for c in clusters),
                'num_days_active': len(clusters),
                'top_keywords': keywords, 
                'timeline': []
            }
            
            for c in clusters:
                summary['timeline'].append({
                    'date': c['day'],
                    'size': c['size'],
                    'title': c['representative_doc']
                })
            output.append(summary)
        return output

    def get_article_assignments(self):
        return self.article_assignments