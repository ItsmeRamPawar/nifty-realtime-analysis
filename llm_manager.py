"""
LLM Manager for handling different LLM providers and models.
"""

import os
import logging
from typing import Dict, Any, Optional, List
from enum import Enum
from abc import ABC, abstractmethod

from langchain_core.language_models.llms import LLM
from langchain_ollama import ChatOllama, OllamaLLM
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.outputs import LLMResult
import requests

logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    OPENAI = "openai"
    LOCAL_API = "local_api"


class BaseLLMManager(ABC):
    """Base class for LLM managers"""
    
    @abstractmethod
    def generate_response(self, prompt: str, **kwargs) -> str:
        pass
    
    @abstractmethod
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def predict_market_impact(self, news_text: str, sentiment: Dict[str, Any]) -> Dict[str, Any]:
        pass


class OllamaLLMManager(BaseLLMManager):
    """Manager for Ollama local LLM"""
    
    def __init__(self, model_name: str = "llama3.2:1b", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        
        try:
            self.chat_model = ChatOllama(
                model=model_name,
                base_url=base_url,
                temperature=0.1
            )
            self.llm = OllamaLLM(
                model=model_name,
                base_url=base_url,
                temperature=0.1
            )
            logger.info(f"Initialized Ollama with model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama: {e}")
            raise
    
    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response using Ollama LLM"""
        try:
            response = self.llm.invoke(prompt)
            return response
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error: {str(e)}"
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of given text"""
        prompt = f"""
        Analyze the sentiment of the following financial/market news text. 
        Provide a detailed analysis including:
        1. Overall sentiment (positive, negative, neutral)
        2. Confidence score (0-1)
        3. Key factors influencing the sentiment
        4. Potential market impact keywords
        
        Text to analyze:
        {text}
        
        Please respond in the following JSON format:
        {{
            "sentiment": "positive/negative/neutral",
            "confidence": 0.85,
            "reasoning": "explanation of the sentiment",
            "market_impact_keywords": ["keyword1", "keyword2"],
            "urgency": "high/medium/low"
        }}
        """
        
        try:
            response = self.generate_response(prompt)
            # Try to extract JSON from response
            import json
            import re
            
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            # Fallback response if JSON parsing fails
            return {
                "sentiment": self._extract_sentiment_fallback(response),
                "confidence": 0.5,
                "reasoning": response,
                "market_impact_keywords": [],
                "urgency": "medium"
            }
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {e}")
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}",
                "market_impact_keywords": [],
                "urgency": "low"
            }
    
    def predict_market_impact(self, news_text: str, sentiment: Dict[str, Any]) -> Dict[str, Any]:
        """Predict market impact based on news and sentiment"""
        prompt = f"""
        Based on the following Indian market news and its sentiment analysis, predict the potential market impact.
        
        News: {news_text[:1000]}
        
        Sentiment Analysis: {sentiment}
        
        Provide a comprehensive market impact prediction including:
        1. Expected direction (bullish, bearish, neutral)
        2. Impact magnitude (high, medium, low)
        3. Affected sectors
        4. Time horizon (immediate, short-term, long-term)
        5. Confidence level (0-1)
        6. Specific recommendations for investors
        
        Consider factors like:
        - Indian market conditions
        - Global market influences
        - Regulatory impacts
        - Economic indicators
        - Sector-specific effects
        
        Please respond in JSON format:
        {{
            "direction": "bullish/bearish/neutral",
            "magnitude": "high/medium/low",
            "affected_sectors": ["sector1", "sector2"],
            "time_horizon": "immediate/short-term/long-term",
            "confidence": 0.85,
            "recommendations": ["action1", "action2"],
            "risk_factors": ["risk1", "risk2"],
            "key_levels": {{"support": "level", "resistance": "level"}}
        }}
        """
        
        try:
            response = self.generate_response(prompt)
            # Try to extract JSON from response
            import json
            import re
            
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            # Fallback response
            return {
                "direction": self._extract_direction_fallback(response),
                "magnitude": "medium",
                "affected_sectors": ["general"],
                "time_horizon": "short-term",
                "confidence": 0.5,
                "recommendations": ["monitor closely"],
                "risk_factors": ["market volatility"],
                "key_levels": {"support": "unknown", "resistance": "unknown"}
            }
        except Exception as e:
            logger.error(f"Error predicting market impact: {e}")
            return {
                "direction": "neutral",
                "magnitude": "low",
                "affected_sectors": [],
                "time_horizon": "unknown",
                "confidence": 0.0,
                "recommendations": [],
                "risk_factors": [f"Analysis error: {str(e)}"],
                "key_levels": {"support": "unknown", "resistance": "unknown"}
            }
    
    def _extract_sentiment_fallback(self, response: str) -> str:
        """Extract sentiment using keyword matching as fallback"""
        response_lower = response.lower()
        positive_words = ['positive', 'bullish', 'optimistic', 'good', 'favorable']
        negative_words = ['negative', 'bearish', 'pessimistic', 'bad', 'unfavorable']
        
        positive_count = sum(1 for word in positive_words if word in response_lower)
        negative_count = sum(1 for word in negative_words if word in response_lower)
        
        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"
    
    def _extract_direction_fallback(self, response: str) -> str:
        """Extract market direction using keyword matching as fallback"""
        response_lower = response.lower()
        bullish_words = ['bullish', 'positive', 'up', 'rise', 'gain']
        bearish_words = ['bearish', 'negative', 'down', 'fall', 'loss']
        
        bullish_count = sum(1 for word in bullish_words if word in response_lower)
        bearish_count = sum(1 for word in bearish_words if word in response_lower)
        
        if bullish_count > bearish_count:
            return "bullish"
        elif bearish_count > bullish_count:
            return "bearish"
        else:
            return "neutral"


class HuggingFaceLLMManager(BaseLLMManager):
    """Manager for Hugging Face models"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        self.model_name = model_name
        try:
            from transformers import pipeline
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis", 
                model="cardiffnlp/twitter-roberta-base-sentiment-latest"
            )
            self.text_generator = pipeline(
                "text-generation",
                model="microsoft/DialoGPT-medium"
            )
            logger.info(f"Initialized HuggingFace models")
        except Exception as e:
            logger.error(f"Failed to initialize HuggingFace models: {e}")
            raise
    
    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response using Hugging Face model"""
        try:
            max_length = kwargs.get('max_length', 200)
            response = self.text_generator(prompt, max_length=max_length, num_return_sequences=1)
            return response[0]['generated_text']
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error: {str(e)}"
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment using Hugging Face model"""
        try:
            # Truncate text to avoid model limits
            text = text[:512]
            result = self.sentiment_analyzer(text)
            
            return {
                "sentiment": result[0]['label'].lower(),
                "confidence": result[0]['score'],
                "reasoning": f"HuggingFace sentiment analysis: {result[0]['label']}",
                "market_impact_keywords": self._extract_market_keywords(text),
                "urgency": "medium"
            }
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {e}")
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}",
                "market_impact_keywords": [],
                "urgency": "low"
            }
    
    def predict_market_impact(self, news_text: str, sentiment: Dict[str, Any]) -> Dict[str, Any]:
        """Predict market impact (simplified for HF models)"""
        # This is a simplified implementation
        # In practice, you'd want a specialized model for financial prediction
        direction = "neutral"
        magnitude = "low"
        
        if sentiment['sentiment'] == 'positive':
            direction = "bullish"
            magnitude = "medium" if sentiment['confidence'] > 0.7 else "low"
        elif sentiment['sentiment'] == 'negative':
            direction = "bearish"
            magnitude = "medium" if sentiment['confidence'] > 0.7 else "low"
        
        return {
            "direction": direction,
            "magnitude": magnitude,
            "affected_sectors": ["general"],
            "time_horizon": "short-term",
            "confidence": sentiment['confidence'],
            "recommendations": [f"Based on {sentiment['sentiment']} sentiment"],
            "risk_factors": ["model limitations"],
            "key_levels": {"support": "unknown", "resistance": "unknown"}
        }
    
    def _extract_market_keywords(self, text: str) -> List[str]:
        """Extract market-related keywords from text"""
        market_keywords = [
            'stock', 'market', 'shares', 'equity', 'bond', 'currency',
            'inflation', 'interest', 'gdp', 'rbi', 'sensex', 'nifty'
        ]
        
        found_keywords = []
        text_lower = text.lower()
        for keyword in market_keywords:
            if keyword in text_lower:
                found_keywords.append(keyword)
        
        return found_keywords


class LLMManagerFactory:
    """Factory class for creating LLM managers"""
    
    @staticmethod
    def create_manager(provider: LLMProvider, **kwargs) -> BaseLLMManager:
        """Create appropriate LLM manager based on provider"""
        
        if provider == LLMProvider.OLLAMA:
            model_name = kwargs.get('model_name', 'llama3.2:1b')
            base_url = kwargs.get('base_url', 'http://localhost:11434')
            return OllamaLLMManager(model_name, base_url)
        
        elif provider == LLMProvider.HUGGINGFACE:
            model_name = kwargs.get('model_name', 'microsoft/DialoGPT-medium')
            return HuggingFaceLLMManager(model_name)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    try:
        # Try Ollama first (requires Ollama to be running)
        manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
        
        sample_news = "RBI announces interest rate hike of 0.25% to combat inflation"
        
        sentiment = manager.analyze_sentiment(sample_news)
        print(f"Sentiment: {sentiment}")
        
        prediction = manager.predict_market_impact(sample_news, sentiment)
        print(f"Market Prediction: {prediction}")
        
    except Exception as e:
        logger.error(f"Error in example: {e}")
        print("Note: Make sure Ollama is running locally, or modify the example to use HuggingFace models")