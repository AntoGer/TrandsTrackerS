import pandas as pd
import os
import sys

sys.path.append(os.getcwd())

from processor import NewsProcessor
from deduplication import Deduplicator
from clustering import DailyClusterer
from trend_manager import TrendManager
from trend_merger import TrendMerger
from narrative import NarrativeGenerator # <--- NEW IMPORT
from exporter import TrendExporter

def run_pipeline(csv_path, overview_csv, articles_csv):
    # 1. Init
    processor = NewsProcessor(model_name='BAAI/bge-base-en-v1.5')
    deduplicator = Deduplicator(similarity_threshold=0.90)
    
    clusterer = DailyClusterer(
        semantic_weight=0.60, 
        entity_weight=0.40, 
        merge_threshold=0.60 
    ) 
    
    trend_manager = TrendManager(link_threshold=0.60, max_gap_days=3)
    merger = TrendMerger(sim_threshold=0.75)
    
    # --- NEW: Narrative Generator ---
    # Set api_key="sk-..." to use GPT-4 for summaries.
    # Set api_key=None to use the "Best Headline" heuristic (Free).
    api_key = ""

    narrator = NarrativeGenerator(api_key) 
    
    # 2. Load & Embed
    print("Loading and Embedding...")
    df = processor.load_data(csv_path)
    embeddings = processor.generate_embeddings(df['combined_text'].tolist())
    
    # 3. Deduplicate
    print("Deduplicating...")
    clean_df, clean_embeddings = deduplicator.deduplicate(df, embeddings)
    
    # 4. Daily Cluster Loop
    dates = sorted(clean_df['date'].dt.date.unique())
    print(f"Processing {len(dates)} days...")
    
    for current_date in dates:
        date_mask = clean_df['date'].dt.date == current_date
        day_df = clean_df[date_mask]
        day_embeds = clean_embeddings[date_mask]
        
        if len(day_df) == 0: continue
        
        day_clusters = clusterer.cluster_day(day_df, day_embeds, str(current_date))
        trend_manager.process_daily_clusters(day_clusters, pd.Timestamp(current_date))
        
    # 5. Merge & Narrate
    raw_trends = trend_manager.get_trends_summary()
    print("Merging sub-trends...")
    merged_trends = merger.merge_trends(raw_trends)
    
    # Filter small stuff
    final_trends = [t for t in merged_trends if t['total_articles'] > 5]
    final_trends.sort(key=lambda x: x['total_articles'], reverse=True)
    
    # --- NEW: Generate Names/Summaries ---
    print("Generating trend names and summaries...")
    for trend in final_trends:
        # This modifies the trend dictionary in-place
        narrator.enrich_trend(trend)
        
        # Optional: Print to console to see results
        print(f"Trend: {trend['trend_name']} ({trend['total_articles']} arts)")

    # 6. Export
    TrendExporter.save_trends_overview(final_trends, overview_csv)
    
    # Handle Article Mapping ID updates
    id_map = {}
    for ft in final_trends:
        for sub_id in ft['sub_trends']:
            id_map[sub_id] = ft['trend_id']
            
    all_assignments = trend_manager.get_article_assignments()
    valid_assignments = []
    for a in all_assignments:
        if a['trend_id'] in id_map:
            a['trend_id'] = id_map[a['trend_id']]
            valid_assignments.append(a)
            
    TrendExporter.save_article_assignments(valid_assignments, articles_csv)
    print("Pipeline Complete.")


if __name__ == "__main__":
    input_file = 'us_politics_top_sources_master.csv'
    # OUTPUT FILES
    overview_file = 'trends_overview3.csv'
    articles_file = 'trend_article_assignments3.csv'
    
    run_pipeline(input_file, overview_file, articles_file)
