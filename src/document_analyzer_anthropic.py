"""Anthropic Claude-based document analyzer with web search capability."""

import os
import pandas as pd
from anthropic import Anthropic
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import logging
from dotenv import load_dotenv

from utils.rate_limiter import ThreadSafeRateLimiter

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Anthropic client
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Analysis prompt
ANALYSIS_PROMPT = """You are an expert career advisor and recruiter with deep knowledge of hiring practices across industries. Your task is to conduct thorough research on a company and role, then provide an in-depth analysis that goes beyond the surface-level job posting.

Your Research Process:
- Research the company thoroughly (history, culture, recent news, financial health, reputation)
- Investigate the specific role and department within the company
- Look for employee reviews and insights about working in this role
- Find information about the hiring manager or team if possible
- Research typical career paths and responsibilities for this role type

Your Analysis Must Include:

SECTION 1: WHAT THIS JOB ACTUALLY IS
- Cut through the corporate jargon and explain what this person does day-to-day
- Describe the real responsibilities vs. what's listed in the posting
- Identify the core 20% of work that produces 80% of the value
- Clarify any vague terms (e.g., "strategic thinking," "cross-functional collaboration")
- Explain the work environment, pace, and typical challenges

SECTION 2: REALITY CHECK - CAN YOU DO THIS JOB?
- List the genuinely essential skills vs. "nice-to-haves" they won't actually check
- Identify which requirements are flexible and which are non-negotiable
- Explain what experience level this role truly needs (not what they say they want)
- Flag any red flags or concerning aspects of the role
- Assess the learning curve and ramp-up time

SECTION 3: WHO THEY'RE REALLY LOOKING FOR
- Describe the archetype/profile of their ideal candidate
- Explain the unwritten requirements (culture fit, work style, personality traits)
- Identify what will make someone stand out beyond credentials
- Reveal what their pain points are and what problem this hire solves
- Decode any subtle signals about team dynamics or challenges

SECTION 4: STRATEGIC INSIGHTS
- Company context: growth stage, market position, strategic priorities
- Why this role exists now (expansion, replacement, new initiative?)
- Potential career trajectory if you get this role
- Compensation expectations based on market research
- Key talking points for interviews based on your research

Be direct, honest, and analytical. If something seems unrealistic or problematic, say so. If the posting has red flags, call them out.

JOB DESCRIPTION:
{job_description}"""


class JobAnalyzer:
    """Anthropic Claude-based job analyzer with web search."""
    
    def __init__(self, client, rate_limiter):
        self.client = client
        self.rate_limiter = rate_limiter
        self.model = "claude-sonnet-4-20250514"
        self.max_tokens = 8192
        
        # Define web_search tool
        self.tools = [
            {
                "name": "web_search",
                "description": "Search the web for current information about companies, roles, salaries, and industry insights.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query"
                        }
                    },
                    "required": ["query"]
                }
            }
        ]
    
    def analyze_job_with_search(self, job_data, max_rounds=20):
        """Analyze with Claude's web search capability."""
        idx, job_title, company, location, job_description = job_data
        
        user_prompt = ANALYSIS_PROMPT.format(
            job_description=f"Job Title: {job_title}\nCompany: {company}\nLocation: {location}\n\n{job_description}"
        )
        
        messages = [{"role": "user", "content": user_prompt}]
        
        self.rate_limiter.wait_if_needed()
        
        logger.info(f"🔍 Starting analysis: {job_title} at {company}")
        
        try:
            for round_num in range(max_rounds):
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    tools=self.tools,
                    messages=messages
                )
                
                if response.stop_reason == "tool_use":
                    logger.debug(f"  Round {round_num + 1}: Tool use requested")
                    
                    messages.append({
                        "role": "assistant",
                        "content": response.content
                    })
                    
                    # Create tool results
                    tool_results = []
                    for block in response.content:
                        if block.type == "tool_use":
                            logger.debug(f"    → Search: {block.input.get('query', 'N/A')}")
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": "Search completed."
                            })
                    
                    messages.append({
                        "role": "user",
                        "content": tool_results
                    })
                    
                    self.rate_limiter.wait_if_needed()
                    continue
                
                elif response.stop_reason == "end_turn":
                    final_text = ""
                    for block in response.content:
                        if block.type == "text":
                            final_text += block.text
                    
                    if final_text.strip():
                        logger.info(f"✓ Completed: {job_title} ({round_num + 1} API calls)")
                        return (idx, {"analysis": final_text.strip(), "error": ""})
                    else:
                        logger.warning(f"⚠ Empty response for: {job_title}")
                        return (idx, {"analysis": "", "error": "EMPTY_RESPONSE"})
                
                elif response.stop_reason == "max_tokens":
                    final_text = ""
                    for block in response.content:
                        if block.type == "text":
                            final_text += block.text
                    
                    logger.warning(f"⚠ Token limit hit for: {job_title}")
                    return (idx, {
                        "analysis": final_text.strip() + "\n\n[Analysis truncated - increase max_tokens]",
                        "error": "MAX_TOKENS"
                    })
                
                else:
                    logger.warning(f"⚠ Unexpected stop_reason '{response.stop_reason}' for: {job_title}")
                    return (idx, {"analysis": "", "error": f"UNEXPECTED_STOP: {response.stop_reason}"})
            
            logger.warning(f"⚠ Max rounds ({max_rounds}) exceeded for: {job_title}")
            return (idx, {"analysis": "", "error": "MAX_ROUNDS"})
            
        except Exception as e:
            logger.error(f"✗ API error for {job_title}: {str(e)}")
            return (idx, {"analysis": "", "error": f"API_ERROR: {str(e)}"})


def main():
    logger.info("=" * 70)
    logger.info("JOB ANALYSIS WITH CLAUDE SONNET 4")
    logger.info("=" * 70)
    
    # Configuration
    input_file = "data/sample_jobs.csv"
    output_file = "outputs/jobs_analyzed_anthropic.csv"
    use_web_search = True
    max_workers = 3
    requests_per_minute = 45
    
    # Read CSV
    try:
        df = pd.read_csv(input_file)
        logger.info(f"✓ Loaded {len(df)} jobs from {input_file}")
    except Exception as e:
        logger.error(f"✗ Error reading {input_file}: {e}")
        return
    
    # Verify columns
    required_cols = ['Job Title', 'Company', 'Location', 'Job Description']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logger.error(f"✗ Missing required columns: {missing_cols}")
        return
    
    # Filter valid jobs
    df_valid = df[df['Job Description'].notna() & (df['Job Description'].str.strip() != '')].copy()
    logger.info(f"✓ Processing {len(df_valid)} jobs with valid descriptions")
    
    if len(df_valid) == 0:
        logger.error("✗ No jobs with valid descriptions!")
        return
    
    # Prepare jobs
    jobs = [
        (idx, row['Job Title'], row['Company'], row['Location'], row['Job Description'])
        for idx, row in df_valid.iterrows()
    ]
    
    # Initialize
    rate_limiter = ThreadSafeRateLimiter(max_per_minute=requests_per_minute)
    analyzer = JobAnalyzer(client, rate_limiter)
    
    # Process
    results = {}
    logger.info(f"ℹ Using Claude's native web search")
    logger.info(f"Starting analysis with {max_workers} workers...\n")
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(analyzer.analyze_job_with_search, job) for job in jobs]
        
        completed = 0
        for future in as_completed(futures):
            try:
                idx, result = future.result()
                results[idx] = result
                completed += 1
                
                if completed % 5 == 0 or completed == len(jobs):
                    elapsed = time.time() - start_time
                    rate = completed / elapsed * 60 if elapsed > 0 else 0
                    eta = (len(jobs) - completed) / rate if rate > 0 else 0
                    logger.info(f"Progress: {completed}/{len(jobs)} ({rate:.1f}/min, ETA: {eta:.1f}min)")
                    
            except Exception as e:
                logger.error(f"Error: {e}")
    
    # Add results
    df_valid['Claude Analysis'] = df_valid.index.map(
        lambda x: results.get(x, {}).get('analysis', 'ERROR')
    )
    df_valid['Analysis Error'] = df_valid.index.map(
        lambda x: results.get(x, {}).get('error', '')
    )
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("ANALYSIS SUMMARY")
    logger.info("=" * 70)
    
    successful = df_valid[df_valid['Analysis Error'] == ''].shape[0]
    total_time = time.time() - start_time
    
    logger.info(f"✓ Successfully analyzed: {successful}/{len(df_valid)} jobs")
    logger.info(f"⏱ Total time: {total_time/60:.1f} minutes")
    
    # Save
    df_valid.to_csv(output_file, index=False)
    logger.info(f"\n✅ Results saved to {output_file}")


if __name__ == "__main__":
    main()