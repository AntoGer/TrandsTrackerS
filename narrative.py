import os
import openai

class NarrativeGenerator:
    def __init__(self, api_key=None, model="gpt-4o-mini"):
        """
        If api_key is None, it defaults to 'Extraction Mode' (Free).
        If api_key is provided, it uses 'Generative Mode' (LLM).
        """
        self.api_key = api_key
        self.model = model
        if self.api_key:
            self.client = openai.OpenAI(api_key=self.api_key)
        else:
            self.client = None

    def enrich_trend(self, trend_data):
        """
        Takes a trend object and adds 'trend_name' and 'trend_description'.
        """
        # Get top 10 titles
        headlines = [e['title'] for e in trend_data['timeline'][:10]]
        
        # Default/Heuristic Fallbacks
        default_title = self._get_best_representative_title(trend_data)
        default_desc = f"A trending story involving {', '.join(trend_data['top_keywords'][:3])}. Covered by multiple sources."

        if self.client:
            try:
                name, desc = self._generate_with_llm(headlines)
                trend_data['trend_name'] = name
                trend_data['trend_description'] = desc
            except Exception as e:
                print(f"LLM Error (falling back to heuristic): {e}")
                trend_data['trend_name'] = default_title
                trend_data['trend_description'] = default_desc
        else:
            # Heuristic Mode
            trend_data['trend_name'] = default_title
            trend_data['trend_description'] = default_desc
            
        return trend_data

    def _get_best_representative_title(self, trend_data):
        # Pick the title from the day with the highest volume
        if not trend_data['timeline']:
            return "Unknown Topic"
        best_day = max(trend_data['timeline'], key=lambda x: x['size'])
        return best_day['title']

    def _generate_with_llm(self, headlines):
        prompt = (
            f"Analyze these news headlines about a single topic:\n"
            f"{headlines}\n\n"
            f"1. Write a short, neutral Event Name (max 6 words).\n"
            f"2. Write a 1-sentence summary of what is happening.\n"
            f"Output format: Name | Summary"
        )

        # Logic to handle models that don't support temperature (like o1-mini/preview)
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt} 
                # Note: o1 models often don't support 'system' roles perfectly yet, 
                # so we put everything in 'user' or keep it simple.
            ]
        }

        # Only add temperature if it's NOT an o1 model
        if not self.model.startswith("gpt-4o"):
            kwargs["temperature"] = 0.3
            # Add system message for standard GPT models
            kwargs["messages"].insert(0, {"role": "system", "content": "You are a news editor. Be concise."})

        response = self.client.chat.completions.create(**kwargs)
        
        content = response.choices[0].message.content.strip()
        
        # Clean up response if needed
        if "|" in content:
            parts = content.split("|")
            return parts[0].strip(), parts[1].strip()
        else:
            # Fallback if model didn't follow format
            return content, "See headlines for details."