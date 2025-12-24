"""Parsers for structured LLM outputs."""

import re
import logging

logger = logging.getLogger(__name__)


class StructuredOutputParser:
    """Parser for pipe-separated structured outputs from LLMs."""
    
    VALID_RECOMMENDATIONS = ['APPLY-HIGH', 'APPLY-MODERATE', 'MAYBE-LOW', 'SKIP']
    VALID_TIME_INVESTMENTS = ['QUICK-15MIN', 'STANDARD-45MIN', 'DEEP-2HRS']
    VALID_PROVINCES = [
        'Alberta', 'British Columbia', 'Manitoba', 'New Brunswick',
        'Newfoundland and Labrador', 'Northwest Territories', 'Nova Scotia',
        'Nunavut', 'Ontario', 'Prince Edward Island', 'Quebec',
        'Saskatchewan', 'Yukon', 'Remote'
    ]
    VALID_JOB_TYPES = ['TECH', 'TECH-ADJACENT', 'NON-TECHNICAL']
    
    @staticmethod
    def parse_pipe_separated(text, idx=None):
        """
        Parse pipe-separated LLM response into structured dict.
        
        Expected format: RECOMMENDATION|SCORE|P_SCREEN|P_TECH|P_OFFER|P_OVERALL|TIME|PROVINCE|TYPE
        
        Args:
            text: Raw LLM response text
            idx: Row index (for logging)
            
        Returns:
            dict: Parsed fields or error result
        """
        # Clean markdown and formatting
        text_clean = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        text_clean = re.sub(r'`', '', text_clean).strip()
        
        # Find line with most pipes (the data line)
        lines = [l.strip() for l in text_clean.split('\n') if l.strip()]
        pipe_line = max(lines, key=lambda x: x.count('|'), default="")
        
        if pipe_line.count('|') < 8:
            logger.warning(f"Row {idx}: Invalid format - expected 9 fields")
            return StructuredOutputParser._error_result('FORMAT_ERROR')
        
        parts = [p.strip() for p in pipe_line.split('|')]
        
        if len(parts) < 9:
            return StructuredOutputParser._error_result('FORMAT_ERROR')
        
        try:
            # Parse and validate fields
            recommendation = StructuredOutputParser._validate_recommendation(parts[0])
            score = StructuredOutputParser._safe_int(parts[1], 50)
            prob_screening = StructuredOutputParser._safe_int(parts[2], 30)
            prob_technical = StructuredOutputParser._safe_int(parts[3], 50)
            prob_offer = StructuredOutputParser._safe_int(parts[4], 40)
            prob_overall = StructuredOutputParser._safe_int(parts[5], 10)
            time_investment = StructuredOutputParser._validate_time(parts[6])
            province = StructuredOutputParser._validate_province(parts[7])
            job_type = StructuredOutputParser._validate_job_type(parts[8])
            
            return {
                'recommendation': recommendation,
                'score': score,
                'prob_screening': prob_screening,
                'prob_technical': prob_technical,
                'prob_offer': prob_offer,
                'prob_overall': prob_overall,
                'time_investment': time_investment,
                'province': province,
                'job_type': job_type,
                'error': None
            }
            
        except Exception as e:
            logger.error(f"Row {idx}: Parse error - {e}")
            return StructuredOutputParser._error_result('PARSE_ERROR')
    
    @staticmethod
    def _safe_int(val, default=50):
        """Extract integer from string, with default fallback."""
        try:
            nums = re.findall(r'\d+', str(val))
            if nums:
                return max(0, min(100, int(nums[0])))
            return default
        except:
            return default
    
    @staticmethod
    def _validate_recommendation(val):
        """Validate and normalize recommendation field."""
        val_upper = str(val).upper().strip()
        for valid in StructuredOutputParser.VALID_RECOMMENDATIONS:
            if valid in val_upper:
                return valid
        return 'MAYBE-LOW'
    
    @staticmethod
    def _validate_time(val):
        """Validate and normalize time investment field."""
        val_upper = str(val).upper().strip()
        for valid in StructuredOutputParser.VALID_TIME_INVESTMENTS:
            if valid in val_upper:
                return valid
        return 'STANDARD-45MIN'
    
    @staticmethod
    def _validate_province(val):
        """Validate and normalize province field."""
        val_str = str(val).strip()
        for valid in StructuredOutputParser.VALID_PROVINCES:
            if valid.lower() in val_str.lower() or val_str.lower() in valid.lower():
                return valid
        return 'Remote'
    
    @staticmethod
    def _validate_job_type(val):
        """Validate and normalize job type field."""
        val_upper = str(val).upper().strip()
        for valid in StructuredOutputParser.VALID_JOB_TYPES:
            if valid in val_upper:
                return valid
        return 'TECH-ADJACENT'
    
    @staticmethod
    def _error_result(error_type):
        """Return error result structure."""
        return {
            'recommendation': error_type,
            'score': error_type,
            'prob_screening': error_type,
            'prob_technical': error_type,
            'prob_offer': error_type,
            'prob_overall': error_type,
            'time_investment': error_type,
            'province': error_type,
            'job_type': error_type,
            'error': error_type
        }