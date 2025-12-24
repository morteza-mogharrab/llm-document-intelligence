"""OpenAI-based language detector for job titles."""

import os
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import logging
import tiktoken
from dotenv import load_dotenv

from utils.rate_limiter import ThreadSafeRateLimiter

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    max_retries=5
)

# Token encoder
encoder = tiktoken.get_encoding("cl100k_base")

# System prompt
SYSTEM_PROMPT = """You are a language classifier. Analyze job titles and identify their language.

RULES:
- Return ONLY one of these three words: "English", "French", or "Mixed"
- English: Job title is entirely in English
- French: Job title is entirely in French
- Mixed: Job title contains both English and French words

EXAMPLES:
"Software Developer" → English
"Développeur logiciel" → French
"Software Developer / Développeur logiciel" → Mixed
"Analyste de données" → French
"Data Analyst - Analyste" → Mixed

Return ONLY the classification word. No explanations."""

system_tokens = len(encoder.encode(SYSTEM_PROMPT))
tokens_per_request = system_tokens + 35


class LanguageDetector:
    """OpenAI-based language classifier."""
    
    VALID_LANGUAGES = ['English', 'French', 'Mixed']
    
    def __init__(self, client, rate_limiter):
        self.client = client
        self.rate_limiter = rate_limiter
    
    def parse_response(self, text, idx):
        """Parse language classification response."""
        text_clean = text.strip().replace('`', '').strip()
        
        for valid_lang in self.VALID_LANGUAGES:
            if valid_lang.lower() in text_clean.lower():
                return {'language': valid_lang, 'error': None}
        
        logger.warning(f"Row {idx}: Unexpected response: {text_clean}")
        return {'language': 'ERROR', 'error': 'INVALID_RESPONSE'}
    
    def detect_language(self, row_data):
        """Detect language for a single job title."""
        idx, job_title = row_data
        
        user_prompt = f"Classify the language of this job title:\n\n{job_title}"
        
        self.rate_limiter.wait_if_needed()
        
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0
                )
                
                text = response.choices[0].message.content.strip()
                result = self.parse_response(text, idx)
                
                if result['error']:
                    logger.warning(f"Row {idx} ({job_title}): Parse error")
                
                return (idx, result)
                
            except Exception as e:
                logger.error(f"API error on row {idx}: {e}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        
        return (idx, {'language': 'API_ERROR', 'error': 'API_ERROR'})


def main():
    logger.info("=" * 60)
    logger.info("LANGUAGE DETECTOR - OpenAI")
    logger.info("=" * 60)
    
    # Configuration
    input_file = "data/sample_jobs.csv"
    output_file = "outputs/jobs_with_language.csv"
    max_workers = int(os.getenv("MAX_WORKERS", 10))
    
    # Read input
    try:
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} jobs from {input_file}")
    except Exception as e:
        logger.error(f"Error reading {input_file}: {e}")
        return
    
    if 'Job Title' not in df.columns:
        logger.error("Missing required column: 'Job Title'")
        return
    
    # Filter valid titles
    df_valid = df[df['Job Title'].notna() & (df['Job Title'].str.strip() != '')].copy()
    logger.info(f"Processing {len(df_valid)} jobs with valid titles")
    
    # Prepare data
    rows = [(idx, row['Job Title']) for idx, row in df_valid.iterrows()]
    
    # Initialize
    rate_limiter = ThreadSafeRateLimiter(
        max_per_minute=450,
        tokens_per_request=tokens_per_request,
        max_tokens_per_minute=200000
    )
    detector = LanguageDetector(client, rate_limiter)
    
    # Process
    results = {}
    logger.info("Starting language detection...")
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(detector.detect_language, r) for r in rows]
        
        for f in as_completed(futures):
            idx, result = f.result()
            results[idx] = result
    
    elapsed = time.time() - start_time
    logger.info(f"Completed in {elapsed:.1f}s ({len(rows)/elapsed*60:.1f} jobs/min)")
    
    # Add results
    df_valid['Language'] = df_valid.index.map(lambda x: results.get(x, {}).get('language', 'ERROR'))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("DETECTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"\nLanguage Distribution:")
    logger.info(df_valid['Language'].value_counts())
    
    # Save
    df_valid.to_csv(output_file, index=False)
    logger.info(f"\n✅ Results saved to {output_file}")


if __name__ == "__main__":
    main()