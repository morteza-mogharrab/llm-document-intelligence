"""OpenAI-based document analyzer for structured data extraction."""

import os
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import logging
import tiktoken
from dotenv import load_dotenv

from utils.rate_limiter import ThreadSafeRateLimiter
from utils.parsers import StructuredOutputParser

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize OpenAI client from environment
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    max_retries=5
)

# Token encoder
encoder = tiktoken.get_encoding("cl100k_base")

# System prompt (same as before)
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

system_tokens = len(encoder.encode(SYSTEM_PROMPT))
tokens_per_request = system_tokens + 200


class DocumentAnalyzer:
    """OpenAI-based document analyzer."""
    
    def __init__(self, client, rate_limiter):
        self.client = client
        self.rate_limiter = rate_limiter
        self.parser = StructuredOutputParser()
    
    def extract_text_from_response(self, response):
        """Safely extract text from OpenAI response."""
        try:
            if hasattr(response, 'choices') and response.choices:
                return response.choices[0].message.content.strip()
            return str(response)
        except Exception as e:
            logger.error(f"Error extracting text: {e}")
            raise
    
    def analyze_document(self, row_data):
        """Analyze a single document."""
        idx, job_title, company, location, source = row_data
        
        user_prompt = f"""Analyze this job posting strategically:

JOB DETAILS:
- Job Title: {job_title}
- Company: {company}
- Location: {location}
- Source: {source}

Provide strategic analysis in the EXACT format specified:
RECOMMENDATION|SCORE|PROB_SCREENING|PROB_TECHNICAL|PROB_OFFER|PROB_OVERALL|TIME_INVESTMENT|PROVINCE|JOB_TYPE"""
        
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
                
                text = self.extract_text_from_response(response)
                result = self.parser.parse_pipe_separated(text, idx)
                
                if result['error']:
                    logger.warning(f"Row {idx} ({job_title}): Parse error")
                
                return (idx, result)
                
            except Exception as e:
                logger.error(f"API error on row {idx}: {e}")
                time.sleep(2 * (attempt + 1))
        
        return (idx, StructuredOutputParser._error_result('API_ERROR'))


def main():
    logger.info("=" * 60)
    logger.info("DOCUMENT ANALYZER - OpenAI")
    logger.info("=" * 60)
    
    # Configuration from environment
    input_file = "data/sample_jobs.csv"
    output_file = "outputs/jobs_analyzed_openai.csv"
    max_workers = int(os.getenv("MAX_WORKERS", 10))
    
    # Read input
    try:
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} jobs from {input_file}")
    except Exception as e:
        logger.error(f"Error reading {input_file}: {e}")
        return
    
    # Verify columns
    required_cols = ['Job Title', 'Company', 'Location', 'Source']
    if not all(col in df.columns for col in required_cols):
        logger.error(f"Missing required columns")
        return
    
    # Prepare data
    rows = [(idx, row['Job Title'], row['Company'], row['Location'], row['Source']) 
            for idx, row in df.iterrows()]
    
    # Initialize
    rate_limiter = ThreadSafeRateLimiter(
        max_per_minute=int(os.getenv("MAX_REQUESTS_PER_MINUTE", 450)),
        tokens_per_request=tokens_per_request,
        max_tokens_per_minute=int(os.getenv("MAX_TOKENS_PER_MINUTE", 200000))
    )
    analyzer = DocumentAnalyzer(client, rate_limiter)
    
    # Process
    results = {}
    logger.info(f"Starting analysis with {max_workers} workers...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(analyzer.analyze_document, r) for r in rows]
        
        for f in as_completed(futures):
            idx, result = f.result()
            results[idx] = result
    
    # Map results
    df['Recommendation'] = df.index.map(lambda x: results.get(x, {}).get('recommendation', 'ERROR'))
    df['Strategic Score'] = df.index.map(lambda x: results.get(x, {}).get('score', 'ERROR'))
    df['Success Probability - Screening'] = df.index.map(lambda x: results.get(x, {}).get('prob_screening', 'ERROR'))
    df['Success Probability - Technical'] = df.index.map(lambda x: results.get(x, {}).get('prob_technical', 'ERROR'))
    df['Success Probability - Offer'] = df.index.map(lambda x: results.get(x, {}).get('prob_offer', 'ERROR'))
    df['Success Probability - Overall'] = df.index.map(lambda x: results.get(x, {}).get('prob_overall', 'ERROR'))
    df['Time Investment'] = df.index.map(lambda x: results.get(x, {}).get('time_investment', 'ERROR'))
    df['Province'] = df.index.map(lambda x: results.get(x, {}).get('province', 'ERROR'))
    df['Job Type'] = df.index.map(lambda x: results.get(x, {}).get('job_type', 'ERROR'))
    
    # Save
    df.to_csv(output_file, index=False)
    logger.info(f"✅ Results saved to {output_file}")


if __name__ == "__main__":
    main()