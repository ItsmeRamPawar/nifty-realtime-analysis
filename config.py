"""
Configuration and utilities for the Indian Market Analysis Agent.
"""

import os
from typing import Dict, List, Any
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class AgentConfig:
    """Configuration class for the market analysis agent"""
    
    # LLM Configuration
    llm_provider: str = "ollama"  # "ollama", "huggingface", "openai"
    llm_model: str = "llama2"
    llm_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.1
    
    # News Configuration
    max_articles: int = 30
    news_lookback_hours: int = 24
    
    # Analysis Configuration
    confidence_threshold: float = 0.7
    sentiment_threshold: float = 0.6
    
    # Output Configuration
    save_reports: bool = True
    report_format: str = "markdown"  # "markdown", "json", "csv"
    
    # Market Configuration
    target_markets: List[str] = None
    focus_sectors: List[str] = None
    
    def __post_init__(self):
        if self.target_markets is None:
            self.target_markets = ["india", "nifty", "sensex", "bombay stock exchange"]
        
        if self.focus_sectors is None:
            self.focus_sectors = [
                "banking", "it", "pharma", "fmcg", "auto", "metal", "oil", "gas",
                "power", "real estate", "telecom", "media", "retail"
            ]
    
    @classmethod
    def from_env(cls) -> 'AgentConfig':
        """Create configuration from environment variables"""
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "ollama"),
            llm_model=os.getenv("LLM_MODEL", "llama2"),
            llm_base_url=os.getenv("LOCAL_LLM_URL", "http://localhost:11434"),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            max_articles=int(os.getenv("MAX_ARTICLES", "30")),
            news_lookback_hours=int(os.getenv("NEWS_LOOKBACK_HOURS", "24")),
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.7")),
            save_reports=os.getenv("SAVE_REPORTS", "true").lower() == "true"
        )


class MarketKeywords:
    """Market-related keywords for filtering and analysis"""
    
    MARKET_TERMS = [
        "stock market", "share market", "equity market", "sensex", "nifty",
        "bse", "nse", "bombay stock exchange", "national stock exchange",
        "market cap", "market capitalization", "share price", "stock price"
    ]
    
    ECONOMIC_INDICATORS = [
        "gdp", "inflation", "cpi", "wpi", "iip", "pmi", "fiscal deficit",
        "current account deficit", "repo rate", "reverse repo rate",
        "bank rate", "cash reserve ratio", "statutory liquidity ratio"
    ]
    
    REGULATORY_TERMS = [
        "rbi", "reserve bank of india", "sebi", "securities exchange board",
        "ministry of finance", "economic survey", "union budget", "state budget",
        "monetary policy", "fiscal policy", "demonetization", "gst"
    ]
    
    SECTOR_TERMS = [
        "banking", "financial services", "information technology", "pharmaceuticals",
        "fast moving consumer goods", "automobile", "metals", "mining",
        "oil", "petroleum", "natural gas", "power", "energy", "renewable energy",
        "real estate", "construction", "telecommunications", "media",
        "entertainment", "retail", "e-commerce", "agriculture", "textiles"
    ]
    
    SENTIMENT_INDICATORS = [
        # Positive
        "growth", "profit", "gain", "rise", "increase", "bullish", "optimistic",
        "positive", "strong", "robust", "healthy", "expansion", "boost",
        "surge", "rally", "uptick", "improvement",
        
        # Negative
        "decline", "fall", "drop", "loss", "decrease", "bearish", "pessimistic",
        "negative", "weak", "fragile", "contraction", "slowdown", "crash",
        "correction", "volatility", "uncertainty", "crisis"
    ]
    
    HIGH_IMPACT_EVENTS = [
        "budget", "election", "demonetization", "covid", "lockdown", "war",
        "oil crisis", "bank merger", "ipo", "listing", "acquisition", "merger",
        "delisting", "scandal", "scam", "fraud", "investigation", "raid"
    ]
    
    @classmethod
    def get_all_keywords(cls) -> List[str]:
        """Get all market-related keywords"""
        return (cls.MARKET_TERMS + cls.ECONOMIC_INDICATORS + 
                cls.REGULATORY_TERMS + cls.SECTOR_TERMS + 
                cls.SENTIMENT_INDICATORS + cls.HIGH_IMPACT_EVENTS)


class NewsSourceConfig:
    """Configuration for news sources"""
    
    INDIAN_NEWS_SOURCES = {
        "Economic Times": {
            "rss_url": "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
            "priority": 1,
            "reliability": 0.9
        },
        "Business Standard": {
            "rss_url": "https://www.business-standard.com/rss/home_page_top_stories.rss",
            "priority": 1,
            "reliability": 0.9
        },
        "Moneycontrol": {
            "rss_url": "https://www.moneycontrol.com/rss/MCtopnews.xml",
            "priority": 1,
            "reliability": 0.85
        },
        "LiveMint": {
            "rss_url": "https://www.livemint.com/rss/markets",
            "priority": 1,
            "reliability": 0.85
        },
        "NDTV Business": {
            "rss_url": "https://feeds.feedburner.com/ndtvprofit-latest",
            "priority": 2,
            "reliability": 0.8
        },
        "Financial Express": {
            "rss_url": "https://www.financialexpress.com/feed/",
            "priority": 2,
            "reliability": 0.8
        },
        "Business Today": {
            "rss_url": "https://www.businesstoday.in/rss/latest-stories",
            "priority": 3,
            "reliability": 0.75
        }
    }
    
    @classmethod
    def get_high_priority_sources(cls) -> Dict[str, Dict]:
        """Get high priority news sources"""
        return {name: config for name, config in cls.INDIAN_NEWS_SOURCES.items() 
                if config["priority"] == 1}


class PromptTemplates:
    """Prompt templates for LLM interactions"""
    
    SENTIMENT_ANALYSIS_PROMPT = """
    You are an expert financial analyst specializing in Indian markets. Analyze the sentiment of the following news text.
    
    Consider these factors:
    1. Impact on Indian stock markets (Sensex, Nifty)
    2. Sector-specific implications
    3. Regulatory and policy impacts
    4. Global market influences on India
    5. Economic indicators mentioned
    
    Text to analyze: {text}
    
    Provide your analysis in the following JSON format:
    {{
        "sentiment": "positive/negative/neutral",
        "confidence": 0.85,
        "reasoning": "Brief explanation of the sentiment",
        "market_impact_keywords": ["keyword1", "keyword2"],
        "affected_sectors": ["sector1", "sector2"],
        "urgency": "high/medium/low",
        "key_factors": ["factor1", "factor2"]
    }}
    """
    
    MARKET_PREDICTION_PROMPT = """
    You are an expert Indian market analyst. Based on the news and sentiment analysis, predict the potential market impact.
    
    News: {news_text}
    Sentiment Analysis: {sentiment}
    
    Consider:
    1. Indian market conditions and trends
    2. Global market influences
    3. Regulatory environment
    4. Economic indicators
    5. Sector rotation possibilities
    6. Historical patterns for similar events
    
    Provide prediction in JSON format:
    {{
        "direction": "bullish/bearish/neutral",
        "magnitude": "high/medium/low",
        "affected_sectors": ["banking", "it"],
        "affected_indices": ["sensex", "nifty", "banknifty"],
        "time_horizon": "immediate/short-term/medium-term/long-term",
        "confidence": 0.85,
        "price_targets": {{"support": "level", "resistance": "level"}},
        "recommendations": ["action1", "action2"],
        "risk_factors": ["risk1", "risk2"],
        "catalysts": ["catalyst1", "catalyst2"]
    }}
    """
    
    MARKET_SUMMARY_PROMPT = """
    You are a senior market strategist providing a comprehensive market outlook for Indian equities.
    
    Based on the following analysis of recent news and events, provide an overall market assessment:
    
    Sentiment Analysis Results: {sentiment_summary}
    Market Predictions: {prediction_summary}
    Key Events: {key_events}
    
    Provide a comprehensive market outlook covering:
    1. Overall market direction and conviction
    2. Key themes and trends
    3. Sector recommendations
    4. Risk assessment
    5. Investment strategy suggestions
    6. Key levels to watch
    
    Format your response as a structured market commentary suitable for institutional investors.
    """


class Utils:
    """Utility functions for the market analysis agent"""
    
    @staticmethod
    def calculate_sentiment_score(sentiments: List[Dict]) -> float:
        """Calculate overall sentiment score from individual sentiments"""
        if not sentiments:
            return 0.5  # Neutral
        
        total_score = 0
        total_weight = 0
        
        for sentiment in sentiments:
            confidence = sentiment.get('confidence', 0)
            if sentiment.get('sentiment') == 'positive':
                score = 1.0
            elif sentiment.get('sentiment') == 'negative':
                score = 0.0
            else:
                score = 0.5
            
            total_score += score * confidence
            total_weight += confidence
        
        return total_score / total_weight if total_weight > 0 else 0.5
    
    @staticmethod
    def extract_dominant_themes(articles: List[Dict], sentiment_results: List[Dict]) -> List[str]:
        """Extract dominant themes from news articles"""
        theme_scores = {}
        
        for i, article in enumerate(articles):
            text = f"{article['title']} {article['summary']}".lower()
            
            # Get sentiment weight
            sentiment_weight = 1.0
            if i < len(sentiment_results):
                confidence = sentiment_results[i].get('confidence', 0.5)
                sentiment_weight = confidence
            
            # Score themes based on keywords
            for sector in MarketKeywords.SECTOR_TERMS:
                if sector.lower() in text:
                    theme_scores[sector] = theme_scores.get(sector, 0) + sentiment_weight
            
            for event in MarketKeywords.HIGH_IMPACT_EVENTS:
                if event.lower() in text:
                    theme_scores[event] = theme_scores.get(event, 0) + sentiment_weight * 2
        
        # Return top themes
        sorted_themes = sorted(theme_scores.items(), key=lambda x: x[1], reverse=True)
        return [theme for theme, score in sorted_themes[:5]]
    
    @staticmethod
    def format_currency(amount: float, currency: str = "INR") -> str:
        """Format currency amounts in Indian format"""
        if currency == "INR":
            if amount >= 10000000:  # 1 crore
                return f"₹{amount/10000000:.2f} Cr"
            elif amount >= 100000:  # 1 lakh
                return f"₹{amount/100000:.2f} L"
            else:
                return f"₹{amount:,.2f}"
        else:
            return f"{currency} {amount:,.2f}"
    
    @staticmethod
    def validate_config(config: AgentConfig) -> List[str]:
        """Validate agent configuration and return any errors"""
        errors = []
        
        if config.confidence_threshold < 0 or config.confidence_threshold > 1:
            errors.append("Confidence threshold must be between 0 and 1")
        
        if config.max_articles < 1 or config.max_articles > 100:
            errors.append("Max articles must be between 1 and 100")
        
        if config.news_lookback_hours < 1:
            errors.append("News lookback hours must be at least 1")
        
        if config.llm_temperature < 0 or config.llm_temperature > 2:
            errors.append("LLM temperature must be between 0 and 2")
        
        return errors


# Global configuration instance
DEFAULT_CONFIG = AgentConfig.from_env()