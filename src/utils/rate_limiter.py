"""Thread-safe rate limiter for API calls."""

import time
from collections import deque
from threading import Lock
import logging

logger = logging.getLogger(__name__)


class ThreadSafeRateLimiter:
    """Thread-safe rate limiter using token bucket algorithm."""
    
    def __init__(self, max_per_minute=450, tokens_per_request=500, max_tokens_per_minute=200000):
        """
        Initialize rate limiter.
        
        Args:
            max_per_minute: Maximum requests per minute
            tokens_per_request: Estimated tokens per request
            max_tokens_per_minute: Maximum tokens per minute (API limit)
        """
        self.tokens_per_request = tokens_per_request
        self.max_tokens_per_minute = max_tokens_per_minute
        self.timestamps = deque()
        self.lock = Lock()
        
        # Adjust max_per_minute based on token limits (85% utilization for safety)
        safe_rate = int(max_tokens_per_minute / tokens_per_request * 0.85)
        self.max_per_minute = min(max_per_minute, safe_rate)
        
        logger.info(f"RateLimiter initialized: {self.max_per_minute}/min, {tokens_per_request} tokens each")
    
    def wait_if_needed(self):
        """Wait if rate limit would be exceeded."""
        with self.lock:
            now = time.time()
            
            # Remove timestamps older than 60 seconds
            while self.timestamps and now - self.timestamps[0] > 60:
                self.timestamps.popleft()
            
            # If at limit, sleep until we can make another request
            if len(self.timestamps) >= self.max_per_minute:
                sleep_time = 60 - (now - self.timestamps[0]) + 0.5
                logger.debug(f"Rate limit reached. Sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)
            
            self.timestamps.append(time.time())