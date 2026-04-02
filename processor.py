import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import spacy

# Load Spacy small model for speed
nlp = spacy.load("en_core_web_sm")

class NewsProcessor:
    def __init__(self, model_name='BAAI/bge-base-en-v1.5'):
        self.model = SentenceTransformer(model_name)
        
        # STOP ENTITIES: These appear in almost every article. 
        # They provide NO signal for clustering. Ignore them.
        self.stop_entities = {
            "TRUMP", "BIDEN", "DONALD TRUMP", "JOE BIDEN", 
            "WHITE HOUSE", "CONGRESS", "SENATE", "HOUSE", 
            "GOP", "DEMOCRATS", "REPUBLICANS", "USA", "AMERICA",
            "WASHINGTON", "U.S.", "UNITED STATES", "FEDERAL",
            "SEN", "REP", "GOV", "ADMINISTRATION", "CABINET",
            "DEPARTMENT", "JUSTICE DEPARTMENT", "DOJ", "FBI"
        }

    def extract_entities(self, text):
        """
        Extracts PERSON, ORG, GPE, and NORP entities.
        Returns a set of uppercase entity strings.
        """
        doc = nlp(text)
        entities = set()
        for ent in doc.ents:
            if ent.label_ in ["PERSON", "ORG", "GPE", "NORP"]:
                clean_ent = ent.text.upper().strip()
                # Filter out generic political noise
                if clean_ent not in self.stop_entities:
                    entities.add(clean_ent)
        return list(entities)

    def load_data(self, file_path):
        df = pd.read_csv(file_path)
        df['date'] = pd.to_datetime(df['date'])
        df['title'] = df['title'].fillna("")
        df['description'] = df['description'].fillna("")
        
        # Combined text for embedding
        df['combined_text'] = df.apply(lambda x: f"{x['title']}. {x['description']}", axis=1)
        
        # --- NEW: Extract Entities for every row ---
        print("Extracting Named Entities (this may take a moment)...")
        df['entities'] = df['combined_text'].apply(self.extract_entities)
        
        df = df.sort_values('date').reset_index(drop=True)
        return df

    def generate_embeddings(self, texts):
        formatted_texts = ["Represent this political news article: " + t for t in texts]
        return self.model.encode(formatted_texts, batch_size=32, normalize_embeddings=True)