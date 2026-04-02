import pandas as pd
import os

class TrendExporter:
    @staticmethod
    def save_trends_overview(trends_data, output_path):
        """Saves the high-level Trend timeline with names and descriptions."""
        print(f"Preparing to save {len(trends_data)} trends...")
        
        flattened_rows = []

        for trend in trends_data:
            trend_id = trend['trend_id']
            
            # Retrieve generated metadata (defaults to None if skipped)
            name = trend.get('trend_name', 'Unknown Trend')
            desc = trend.get('trend_description', '')
            
            # Join keywords
            keywords_str = ", ".join(trend['top_keywords'])
            
            for event in trend['timeline']:
                flattened_rows.append({
                    'trend_id': trend_id,
                    'trend_name': name,
                    'trend_description': desc,
                    'trend_keywords': keywords_str,
                    'trend_start': trend['start'],
                    'trend_end': trend['end'],
                    'event_date': event['date'],
                    'event_size': event['size'],
                    'event_title': event['title']
                })

        if flattened_rows:
            df = pd.DataFrame(flattened_rows)
            TrendExporter._save_df(df, output_path)

    @staticmethod
    def save_article_assignments(assignments_data, output_path):
        """Saves the granular mapping of every article to its trend."""
        if assignments_data:
            df = pd.DataFrame(assignments_data)
            # Sort for readability
            if 'trend_id' in df.columns and 'date' in df.columns:
                df = df.sort_values(['trend_id', 'date'])
            TrendExporter._save_df(df, output_path)

    @staticmethod
    def _save_df(df, path):
        """Helper to save DataFrame to CSV with directory creation."""
        directory = os.path.dirname(path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        df.to_csv(path, index=False, encoding='utf-8')
        print(f"Saved {len(df)} rows to {path}")