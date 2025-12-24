"""Ollama-based document analyzer for local LLM inference."""

import os
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import logging
from ollama import chat
from dotenv import load_dotenv

from utils.parsers import StructuredOutputParser

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# System prompt
SYSTEM_PROMPT = """You are an expert Canadian tech recruiter and career strategist. Analyze job postings and provide strategic recommendations.

ALWAYS return your response in this EXACT format with these EXACT field names separated by | (pipe character):
RECOMMENDATION|SCORE|PROB_SCREENING|PROB_TECHNICAL|PROB_OFFER|PROB_OVERALL|TIME_INVESTMENT|PROVINCE|JOB_TYPE

Where:
- RECOMMENDATION: One of exactly: "APPLY-HIGH", "APPLY-MODERATE", "MAYBE-LOW", "SKIP"
- SCORE: Integer 0-100 (overall strategic fit score)
- PROB_SCREENING: Integer 0-100 (percentage without % symbol)
- PROB_TECHNICAL: Integer 0-100 (percentage without % symbol)
- PROB_OFFER: Integer 0-100 (percentage without % symbol)
- PROB_OVERALL: Integer 0-100 (percentage without % symbol)
- TIME_INVESTMENT: One of exactly: "QUICK-15MIN", "STANDARD-45MIN", "DEEP-2HRS"
- PROVINCE: Exactly one of: "Alberta", "British Columbia", "Manitoba", "New Brunswick", "Newfoundland and Labrador", "Northwest Territories", "Nova Scotia", "Nunavut", "Ontario", "Prince Edward Island", "Quebec", "Saskatchewan", "Yukon", "Remote"
- JOB_TYPE: One of exactly: "TECH", "TECH-ADJACENT", "NON-TECHNICAL"

JOB TYPE CLASSIFICATION:
- TECH: Pure technical/coding roles
  Examples: Software Developer, Software Engineer, Full Stack Developer, Frontend/Backend Developer, 
  Mobile Developer, DevOps Engineer, Data Engineer, Machine Learning Engineer, AI Engineer, 
  Cloud Engineer, Systems Engineer, Embedded Systems Developer, Game Developer
  
- TECH-ADJACENT: Tech-related but not primarily coding
  Examples: Data Analyst, Business Intelligence Analyst, Technical Product Manager, 
  Technical Project Manager, QA/Test Analyst (manual testing focus), Technical Writer, 
  Solutions Architect, IT Project Coordinator, Scrum Master, Implementation Specialist,
  Technical Support Engineer, Sales Engineer, UX/UI Designer
  
- NON-TECHNICAL: Non-technical roles
  Examples: Project Manager (non-technical), Business Analyst (non-technical), 
  HR roles, Marketing roles, Sales (non-technical), Administrative roles, 
  Account Manager, Customer Success Manager (non-technical)

EXAMPLE OUTPUT:
APPLY-HIGH|82|65|45|35|25|DEEP-2HRS|Alberta|TECH

CANDIDATE PROFILE (Quick Reference):
- Current Status: Senior Software Engineer, 15 years experience
- Work Experience: Microsoft (6 years), Apple (5 years), Amazon (4 years)
- Location: Toronto, ON (willing to relocate within Canada, open to remote)

TECHNICAL STRENGTHS:
- Languages: Python, Java, C++, TypeScript, Go, Rust
- Frontend: React, Vue.js, Angular, Next.js, TypeScript, Tailwind CSS
- Backend: Node.js, Spring Boot, Django, FastAPI, Microservices, Serverless
- Cloud/DevOps: AWS (EC2, Lambda, S3, RDS), Azure, GCP, Docker, Kubernetes, Terraform, CI/CD
- Databases: PostgreSQL, MySQL, MongoDB, Redis, DynamoDB, Cassandra
- Data/ML: Pandas, NumPy, TensorFlow, PyTorch, scikit-learn, Apache Spark
- Architecture: Microservices, Event-driven, RESTful APIs, GraphQL, System Design
- Leadership: Tech lead experience, mentored 20+ engineers, cross-functional collaboration

PROJECT HIGHLIGHTS:
- Led migration of monolith to microservices architecture (200M+ users, 99.99% uptime)
- Built real-time data processing pipeline handling 500K events/second (Apache Kafka, Spark)
- Architected ML recommendation engine increasing engagement by 35%
- Reduced cloud infrastructure costs by $2M/year through optimization
- Managed team of 8 engineers across 3 time zones

ADDITIONAL STRENGTHS:
- Patent holder (2 granted patents in distributed systems)
- Conference speaker (PyCon, AWS re:Invent, QCon)
- Open-source contributor (Kubernetes, TensorFlow)
- Published technical blog with 50K+ monthly readers
- MBA from top Canadian university (part-time)

KEY STRENGTHS: Deep technical expertise, proven leadership, large-scale system experience

GOAL: Senior/Staff/Principal level roles, leadership opportunities, challenging technical problems

MARKET REALITY (Dec 2024):
- Senior roles less competitive than entry-level (quality over quantity)
- Companies seek proven track record at scale
- Leadership + technical depth highly valued
- Remote senior roles = moderate competition (not oversaturated like junior)
- Toronto/Vancouver = highest salaries and most opportunities
- Big Tech layoffs increased competition for senior roles in 2023-2024
- Startups seeking senior engineers to build teams

ANALYSIS FRAMEWORK:

1. JOB TITLE INTELLIGENCE:
   Experience level inference:
   - "Junior/Associate/Entry/Graduate" → 0-2 years (TOO JUNIOR - SKIP)
   - "Software Engineer/Developer" (no level) → 2-5 years (TOO JUNIOR - SKIP)
   - "Senior Software Engineer" → 5-8 years (GOOD MATCH)
   - "Staff Engineer" → 8-12 years (IDEAL MATCH)
   - "Principal/Distinguished" → 12+ years (STRETCH BUT POSSIBLE)
   - "Engineering Manager/Director" → Management track (POSSIBLE IF INTERESTED)
  
   Competition assessment:
   - Staff/Principal Engineer = MODERATE (fewer qualified candidates)
   - Senior Engineer = HIGH (many candidates but selective process)
   - Engineering Manager = MODERATE (requires leadership proof)
   - Architect roles = LOW-MODERATE (specialized)

2. LOCATION STRATEGY:
   - Toronto: Excellent (0 penalty) - highest salaries, most opportunities
   - Vancouver: Excellent (-5 points) - strong tech scene
   - Montreal: Good (-5 points) - growing AI/ML hub
   - Waterloo: Good (-5 points) - strong startup ecosystem
   - Calgary/Edmonton/Ottawa: Moderate (-10 points) - fewer senior roles
   - Remote (US company, Canadian employee): Excellent (+10 bonus) - highest salaries
  
   Work arrangement:
   - Remote: Preferred (0 penalty) - senior roles often remote-friendly
   - Hybrid: Good (0 penalty)
   - On-site only: Acceptable (-5 penalty) - limits flexibility

3. COMPANY TYPE:
   - FAANG/Big Tech: +20 (ideal fit, proven at this scale)
   - Well-funded startups (Series B+): +15 (leadership opportunity)
   - Scale-ups (unicorns): +15 (growth + stability)
   - Public companies: +10 (stability, stock compensation)
   - Early-stage startups: +5 (higher risk but equity upside)
   - Consulting/agencies: -10 (less appealing for senior IC roles)
   - Government/Public: -5 (slower pace, bureaucracy)

4. DOMAIN STRATEGIC ASSESSMENT:
   - cloud-infrastructure/distributed-systems: CORE EXPERTISE (+20)
   - backend-architecture/microservices: PROVEN EXPERIENCE (+20)
   - data-engineering/ml-infrastructure: STRONG BACKGROUND (+15)
   - full-stack (senior level): CAPABLE (+10)
   - frontend-only: LESS IDEAL (-5) - not core strength
   - mobile-only: OUTSIDE SPECIALTY (-10)
   - embedded/hardware: OUTSIDE SPECIALTY (-15)
   - devops/sre: COMPLEMENTARY SKILLS (+10)
   - engineering-management: POSSIBLE TRANSITION (+5)

5. SPECIALIZED SKILL BONUSES:
   
   Technical Stack Matches:
   - +20: AWS/Azure/GCP + Kubernetes explicitly required
   - +15: Python + Java/Go for backend services
   - +15: Microservices architecture experience required
   - +15: Large-scale system design (millions of users)
   - +12: ML/AI infrastructure or data engineering
   - +10: Real-time/streaming data processing (Kafka, Spark)
   - +10: Leadership/mentorship responsibilities mentioned
   - +8: GraphQL, gRPC, or advanced API design
   - +5: Open-source contributions valued
   - +5: Conference speaking/writing valued
   
   Additional Context Bonuses:
   - +15: Explicitly seeking FAANG/Big Tech experience
   - +10: Startup equity compensation mentioned
   - +10: Remote-first company culture
   - +8: Focus on innovation/R&D
   - +5: Technical blog/thought leadership valued

6. SCORING CALCULATION:
   Starting point: 50 (baseline)
  
   Base Bonuses:
   - +25: Staff/Principal Engineer roles
   - +20: Senior Engineer at FAANG/Big Tech
   - +20: Distributed systems/cloud infrastructure focus
   - +15: Leadership/mentorship responsibilities
   - +15: Remote role at US company (Canadian employee)
   - +10: Equity compensation mentioned
   - +10: Toronto/Vancouver location
  
   Base Penalties:
   - -40: "Junior/Associate/Entry" in title (massive underutilization)
   - -30: Mid-level role (2-5 years) - underutilized
   - -25: Requires specific industry domain knowledge I lack (finance, healthcare)
   - -20: On-site only in small city
   - -15: Low-growth legacy company
   - -15: Primarily frontend/mobile role
   - -10: Consulting/agency environment

7. SUCCESS PROBABILITY CALCULATION:
   Base screening pass rate = 70% for senior roles (fewer but qualified candidates)
   
   Adjust based on:
   - Experience level match: +/-25%
   - Technical stack alignment: +/-20%
   - Company prestige match: +/-15%
   - Domain expertise: +/-15%
   - Location preference: +/-10%
  
   Technical interview pass (if screened) = 70-80% for matched roles
   Offer rate (if interviewed) = 60-75% for good fit
   Overall = Screening × Technical × Offer

8. TIME INVESTMENT:
   - DEEP-2HRS: Score 80+, ideal role, leadership opportunity, equity upside
   - STANDARD-45MIN: Score 60-79, good fit, solid opportunity
   - QUICK-15MIN: Score 45-59, acceptable but not ideal
   - SKIP: Score <45, poor fit or underutilization

9. PROVINCE EXTRACTION:
   Identify the Canadian province/territory from the job location. Return EXACTLY one of these:
   - Alberta
   - British Columbia
   - Manitoba
   - New Brunswick
   - Newfoundland and Labrador
   - Northwest Territories
   - Nova Scotia
   - Nunavut
   - Ontario
   - Prince Edward Island
   - Quebec
   - Saskatchewan
   - Yukon
   - Remote (if no Canadian province found, unclear location, or explicitly remote)

Remember: Return ONLY the pipe-separated format. No explanations, no extra text."""


class DocumentAnalyzer:
    """Ollama-based local document analyzer."""
    
    def __init__(self, model_name=None):
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:32b-instruct-q4_K_M")
        self.parser = StructuredOutputParser()
        
        # Optimized settings for 32B model
        self.ollama_options = {
            'num_gpu': int(os.getenv("OLLAMA_NUM_GPU", 99)),
            'num_thread': int(os.getenv("OLLAMA_NUM_THREAD", 8)),
            'num_ctx': 4096,
            'temperature': 0,  # Deterministic for consistency
            'top_p': 0.95,
            'top_k': 40,
            'repeat_penalty': 1.0,
        }
        
        logger.info(f"Initialized Ollama with model: {self.model_name}")
    
    def analyze_document(self, row_data):
        """Analyze a single document with local LLM."""
        idx, job_title, company, location, source = row_data
        
        # Concise user prompt
        user_prompt = f"{job_title}|{company}|{location}|{source}"
        
        max_retries = 2
        
        for attempt in range(max_retries):
            try:
                response = chat(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    options=self.ollama_options
                )
                
                # Extract text from response
                if isinstance(response, dict):
                    text = response.get('message', {}).get('content', '') or response.get('content', '')
                else:
                    text = str(response)
                
                if text:
                    result = self.parser.parse_pipe_separated(text, idx)
                    if result and result['error'] is None:
                        logger.info(f"✅ {idx}: {job_title[:35]}... → {result['recommendation']}")
                        return (idx, result)
                    else:
                        logger.warning(f"⚠️  {idx} attempt {attempt+1}: Parse failed")
                
                time.sleep(0.3)
                    
            except Exception as e:
                logger.error(f"Row {idx} attempt {attempt+1}: {e}")
                time.sleep(1)
        
        logger.error(f"❌ {idx}: {job_title[:35]}... → All retries failed")
        return (idx, StructuredOutputParser._error_result('PARSE_FAILED'))


def main():
    logger.info("=" * 70)
    logger.info("DOCUMENT ANALYZER - Ollama (Local)")
    logger.info("=" * 70)
    
    # Configuration
    input_file = "data/sample_jobs.csv"
    output_file = "outputs/jobs_analyzed_ollama.csv"
    max_workers = int(os.getenv("OLLAMA_MAX_WORKERS", 2))  # Lower for 32B model
    
    # Read input
    try:
        df = pd.read_csv(input_file)
        logger.info(f"📁 Loaded {len(df)} jobs from {input_file}")
    except Exception as e:
        logger.error(f"❌ Error reading file: {e}")
        return
    
    # Verify columns
    required_cols = ['Job Title', 'Company', 'Location', 'Source']
    if not all(col in df.columns for col in required_cols):
        logger.error(f"❌ Missing required columns. Found: {list(df.columns)}")
        return
    
    # Prepare data
    rows = [(idx, row['Job Title'], row['Company'], row['Location'], row['Source']) 
            for idx, row in df.iterrows()]
    
    # Initialize analyzer
    analyzer = DocumentAnalyzer()
    results = {}
    start_time = time.time()
    
    logger.info(f"🚀 Using {analyzer.model_name}")
    logger.info(f"⚙️  Workers: {max_workers} | Temperature: 0 (max accuracy)")
    logger.info(f"💡 32B model = GPT-3.5+ quality, expect <2% errors\n")
    
    # Process
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyzer.analyze_document, r): r[0] for r in rows}
        completed = 0
        
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            completed += 1
            
            if completed % 5 == 0 or completed == len(rows):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                remaining = len(rows) - completed
                eta = remaining / rate if rate > 0 else 0
                error_count = sum(1 for r in results.values() if r.get('error') is not None)
                
                logger.info(
                    f"Progress: {completed}/{len(rows)} ({completed/len(rows)*100:.0f}%) | "
                    f"Errors: {error_count} | Rate: {rate:.2f}/sec | ETA: {eta/60:.1f}min"
                )
    
    # Map results to dataframe
    df['Recommendation'] = df.index.map(lambda x: results.get(x, {}).get('recommendation', 'SKIP'))
    df['Strategic Score'] = df.index.map(lambda x: results.get(x, {}).get('score', 0))
    df['Success Probability - Screening'] = df.index.map(lambda x: results.get(x, {}).get('prob_screening', 0))
    df['Success Probability - Technical'] = df.index.map(lambda x: results.get(x, {}).get('prob_technical', 0))
    df['Success Probability - Offer'] = df.index.map(lambda x: results.get(x, {}).get('prob_offer', 0))
    df['Success Probability - Overall'] = df.index.map(lambda x: results.get(x, {}).get('prob_overall', 0))
    df['Time Investment'] = df.index.map(lambda x: results.get(x, {}).get('time_investment', 'QUICK-15MIN'))
    df['Province'] = df.index.map(lambda x: results.get(x, {}).get('province', 'Remote'))
    df['Job Type'] = df.index.map(lambda x: results.get(x, {}).get('job_type', 'NON-TECHNICAL'))
    
    # Save
    df.to_csv(output_file, index=False)
    
    # Statistics
    total_time = time.time() - start_time
    error_count = sum(1 for r in results.values() if r.get('error') is not None)
    success_count = len(df) - error_count
    
    logger.info(f"\n{'='*70}")
    logger.info(f"✅ ANALYSIS COMPLETE!")
    logger.info(f"{'='*70}")
    logger.info(f"Total jobs processed: {len(df)}")
    logger.info(f"Successful: {success_count} ({success_count/len(df)*100:.1f}%)")
    logger.info(f"Errors: {error_count} ({error_count/len(df)*100:.1f}%)")
    logger.info(f"Total time: {total_time/60:.1f} minutes")
    logger.info(f"Average: {total_time/len(df):.2f} seconds per job")
    logger.info(f"📄 Results saved to: {output_file}")
    
    # Breakdown
    if success_count > 0:
        logger.info(f"\n📊 RECOMMENDATION BREAKDOWN:")
        rec_counts = df['Recommendation'].value_counts()
        for rec, count in rec_counts.items():
            logger.info(f"  {rec:20s}: {count:3d} ({count/len(df)*100:5.1f}%)")


if __name__ == "__main__":
    main()