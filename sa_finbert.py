import pandas as pd
import torch
from io import StringIO
from transformers import BertTokenizer, BertForSequenceClassification, pipeline

# 1. LOAD THE DATA
# Using StringIO to simulate reading the CSV file you provided
MASTER_SENTIMENT_CSV  = "us_politics_top_sources_master_15s10nNanoSentiment.csv"
out  = "us_politics_top_sources_master_15s10nNanoSentimentPIUBERT.csv"

df = pd.read_csv(MASTER_SENTIMENT_CSV)

# 2. PREPROCESSING
# Fill NaN descriptions with empty strings to avoid errors
df['description'] = df['description'].fillna('')
df['title'] = df['title'].fillna('')

# Create a temporary column for analysis combining Title and Description
# FinBERT works best with context.
df['combined_text'] = df['title'] + ". " + df['description']

# 3. INITIALIZE FINBERT
print("Loading FinBERT model...")
# Using a pipeline makes the code cleaner (handles tokenization and softmax automatically)
finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert", tokenizer="ProsusAI/finbert")

# 4. PERFORM SENTIMENT ANALYSIS
def analyze_sentiment(text):
    # Truncation=True ensures text longer than 512 tokens doesn't crash the model
    # FinBERT output labels are usually: 'positive', 'negative', 'neutral' (lowercase)
    try:
        result = finbert(text, truncation=True, max_length=512)[0]
        label = result['label']
        
        # Capitalize label to match your existing 'sentiment' column format (e.g., 'neutral' -> 'Neutral')
        return label.title() 
    except Exception as e:
        return "Error"

print("Analyzing texts...")
# Apply the analysis to the combined text
df['fbert_sa'] = df['combined_text'].apply(analyze_sentiment)

# 5. CLEANUP AND SAVE
# Remove the temporary combined_text column
df.drop(columns=['combined_text'], inplace=True)

# Display the result (Title, Original Sentiment, New FinBERT Sentiment)
print("\n--- Analysis Results ---")
print(df[['title', 'sentiment', 'fbert_sa']].head(10))

# Save to new CSV
df.to_csv(out, index=False)
print("\nSaved to 'analyzed_news_finbert.csv'")