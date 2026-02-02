"""
Alternative implementation using Hugging Face models for users without Ollama.
"""

import os
import logging
from typing import Dict, List, Any
from datetime import datetime
import json

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

from news_scraper import IndianMarketNewsScraper
from config import AgentConfig, MarketKeywords, PromptTemplates

logger = logging.getLogger(__name__)


class HuggingFaceMarketAnalyzer:
    """Market analyzer using Hugging Face models - no external LLM required"""
    
    def __init__(self, config: AgentConfig = None):
        """Initialize with Hugging Face models"""
        
        self.config = config or AgentConfig()
        self.news_scraper = IndianMarketNewsScraper()
        
        # Initialize models
        self._load_models()
        
        logger.info("HuggingFace Market Analyzer initialized")
    
    def _load_models(self):
        """Load Hugging Face models for analysis"""
        
        try:
            # Financial sentiment model
            self.sentiment_model = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert"
            )
            
            # General sentiment as backup
            self.general_sentiment = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest"
            )
            
            # Text classification for market impact
            self.classifier = pipeline(
                "text-classification",
                model="microsoft/DialoGPT-medium",
                return_all_scores=True
            )
            
            logger.info("Models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            # Fallback to basic models
            self.sentiment_model = pipeline("sentiment-analysis")
            self.general_sentiment = self.sentiment_model
            self.classifier = None
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment using FinBERT model"""
        
        try:
            # Truncate text to avoid token limits
            text = text[:512]
            
            # Use financial sentiment model
            fin_result = self.sentiment_model(text)[0]
            
            # Map FinBERT labels to our format
            sentiment_mapping = {
                'positive': 'positive',
                'negative': 'negative',
                'neutral': 'neutral',
                'POSITIVE': 'positive',
                'NEGATIVE': 'negative',
                'NEUTRAL': 'neutral'
            }
            
            sentiment = sentiment_mapping.get(fin_result['label'].lower(), 'neutral')
            confidence = fin_result['score']
            
            # Extract market keywords
            market_keywords = self._extract_market_keywords(text)
            
            # Determine urgency based on keywords and confidence
            urgency = self._determine_urgency(text, confidence)
            
            # Extract affected sectors
            affected_sectors = self._extract_sectors(text)
            
            return {
                "sentiment": sentiment,
                "confidence": round(confidence, 3),
                "reasoning": f"FinBERT analysis: {fin_result['label']} ({confidence:.3f})",
                "market_impact_keywords": market_keywords,
                "affected_sectors": affected_sectors,
                "urgency": urgency,
                "key_factors": self._extract_key_factors(text)
            }
            
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {e}")
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}",
                "market_impact_keywords": [],
                "affected_sectors": [],
                "urgency": "low",
                "key_factors": []
            }
    
    def predict_market_impact(self, news_text: str, sentiment: Dict[str, Any]) -> Dict[str, Any]:
        """Predict market impact using rule-based approach with ML features"""
        
        try:
            text = news_text.lower()
            sentiment_score = sentiment.get('confidence', 0)
            sentiment_label = sentiment.get('sentiment', 'neutral')
            
            # Determine direction based on sentiment and keywords
            direction = self._predict_direction(text, sentiment_label, sentiment_score)
            
            # Determine magnitude based on keywords and confidence
            magnitude = self._predict_magnitude(text, sentiment_score)
            
            # Extract affected sectors
            affected_sectors = sentiment.get('affected_sectors', [])
            if not affected_sectors:
                affected_sectors = self._extract_sectors(text)
            
            # Determine affected indices
            affected_indices = self._determine_affected_indices(text, affected_sectors)
            
            # Determine time horizon
            time_horizon = self._determine_time_horizon(text)
            
            # Calculate confidence
            prediction_confidence = self._calculate_prediction_confidence(
                sentiment_score, magnitude, len(affected_sectors)
            )
            
            # Generate recommendations
            recommendations = self._generate_recommendations(direction, magnitude, affected_sectors)
            
            # Identify risk factors
            risk_factors = self._identify_risk_factors(text, sentiment_label)
            
            # Identify catalysts
            catalysts = self._identify_catalysts(text)
            
            return {
                "direction": direction,
                "magnitude": magnitude,
                "affected_sectors": affected_sectors,
                "affected_indices": affected_indices,
                "time_horizon": time_horizon,
                "confidence": round(prediction_confidence, 3),
                "price_targets": {"support": "To be determined", "resistance": "To be determined"},
                "recommendations": recommendations,
                "risk_factors": risk_factors,
                "catalysts": catalysts
            }
            
        except Exception as e:
            logger.error(f"Error in market prediction: {e}")
            return {
                "direction": "neutral",
                "magnitude": "low",
                "affected_sectors": [],
                "affected_indices": [],
                "time_horizon": "unknown",
                "confidence": 0.0,
                "price_targets": {"support": "unknown", "resistance": "unknown"},
                "recommendations": ["Monitor developments"],
                "risk_factors": [f"Analysis error: {str(e)}"],
                "catalysts": []
            }
    
    def _extract_market_keywords(self, text: str) -> List[str]:
        """Extract market-relevant keywords from text"""
        text_lower = text.lower()
        found_keywords = []
        
        for keyword in MarketKeywords.get_all_keywords():
            if keyword.lower() in text_lower:
                found_keywords.append(keyword)
        
        return list(set(found_keywords))[:10]  # Return unique keywords, max 10
    
    def _extract_sectors(self, text: str) -> List[str]:
        """Extract affected sectors from text"""
        text_lower = text.lower()
        found_sectors = []
        
        sector_keywords = {
            "banking": ["bank", "banking", "financial services", "hdfc", "icici", "sbi"],
            "it": ["information technology", "software", "tcs", "infosys", "wipro", "tech"],
            "pharma": ["pharmaceutical", "drug", "medicine", "doctor reddy", "cipla", "sun pharma"],
            "auto": ["automobile", "car", "vehicle", "tata motors", "mahindra", "bajaj"],
            "fmcg": ["consumer goods", "fmcg", "hindustan unilever", "itc", "nestle"],
            "metal": ["steel", "iron", "aluminum", "copper", "metal", "tata steel"],
            "oil": ["petroleum", "oil", "gas", "reliance", "ongc", "ioc"],
            "telecom": ["telecom", "mobile", "airtel", "jio", "vodafone"],
            "real_estate": ["real estate", "property", "housing", "dlf", "godrej properties"]
        }
        
        for sector, keywords in sector_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                found_sectors.append(sector)
        
        return found_sectors
    
    def _determine_urgency(self, text: str, confidence: float) -> str:
        """Determine urgency based on text content and confidence"""
        text_lower = text.lower()
        
        high_urgency_keywords = [
            "crash", "crisis", "emergency", "urgent", "immediate", "breaking",
            "alert", "warning", "critical", "severe", "major"
        ]
        
        medium_urgency_keywords = [
            "important", "significant", "notable", "considerable", "substantial"
        ]
        
        if any(keyword in text_lower for keyword in high_urgency_keywords) or confidence > 0.9:
            return "high"
        elif any(keyword in text_lower for keyword in medium_urgency_keywords) or confidence > 0.7:
            return "medium"
        else:
            return "low"
    
    def _extract_key_factors(self, text: str) -> List[str]:
        """Extract key factors influencing sentiment"""
        text_lower = text.lower()
        factors = []
        
        factor_patterns = {
            "earnings": ["earnings", "profit", "revenue", "sales", "quarterly results"],
            "policy": ["policy", "government", "regulation", "rbi", "budget"],
            "global": ["global", "international", "world", "us", "china", "europe"],
            "economic": ["gdp", "inflation", "growth", "economy", "economic"],
            "corporate": ["merger", "acquisition", "ipo", "listing", "corporate"]
        }
        
        for factor, keywords in factor_patterns.items():
            if any(keyword in text_lower for keyword in keywords):
                factors.append(factor)
        
        return factors[:5]
    
    def _predict_direction(self, text: str, sentiment_label: str, sentiment_score: float) -> str:
        """Predict market direction"""
        
        # Start with sentiment
        if sentiment_label == "positive" and sentiment_score > 0.6:
            base_direction = "bullish"
        elif sentiment_label == "negative" and sentiment_score > 0.6:
            base_direction = "bearish"
        else:
            base_direction = "neutral"
        
        # Adjust based on specific keywords
        bullish_keywords = [
            "growth", "profit", "gain", "rise", "increase", "boost", "expansion",
            "strong", "robust", "positive", "improvement", "rally", "surge"
        ]
        
        bearish_keywords = [
            "decline", "fall", "drop", "loss", "decrease", "weak", "negative",
            "slowdown", "crisis", "crash", "correction", "volatility"
        ]
        
        bullish_count = sum(1 for keyword in bullish_keywords if keyword in text)
        bearish_count = sum(1 for keyword in bearish_keywords if keyword in text)
        
        if bullish_count > bearish_count + 2:
            return "bullish"
        elif bearish_count > bullish_count + 2:
            return "bearish"
        else:
            return base_direction
    
    def _predict_magnitude(self, text: str, sentiment_score: float) -> str:
        """Predict magnitude of market impact"""
        
        high_impact_keywords = [
            "major", "significant", "substantial", "massive", "huge", "dramatic",
            "crisis", "crash", "surge", "boom", "record", "historic"
        ]
        
        medium_impact_keywords = [
            "notable", "considerable", "important", "meaningful", "moderate"
        ]
        
        high_count = sum(1 for keyword in high_impact_keywords if keyword in text)
        medium_count = sum(1 for keyword in medium_impact_keywords if keyword in text)
        
        if high_count > 0 or sentiment_score > 0.9:
            return "high"
        elif medium_count > 0 or sentiment_score > 0.7:
            return "medium"
        else:
            return "low"
    
    def _determine_affected_indices(self, text: str, sectors: List[str]) -> List[str]:
        """Determine which indices might be affected"""
        text_lower = text.lower()
        indices = []
        
        # Direct mentions
        if any(term in text_lower for term in ["sensex", "bse"]):
            indices.append("sensex")
        if any(term in text_lower for term in ["nifty", "nse"]):
            indices.append("nifty")
        if "banknifty" in text_lower or "banking" in sectors:
            indices.append("banknifty")
        
        # Sector-based inference
        if "it" in sectors:
            indices.append("nifty_it")
        if "pharma" in sectors:
            indices.append("nifty_pharma")
        if "auto" in sectors:
            indices.append("nifty_auto")
        
        # Default to main indices if none specified
        if not indices:
            indices = ["sensex", "nifty"]
        
        return indices
    
    def _determine_time_horizon(self, text: str) -> str:
        """Determine time horizon of impact"""
        text_lower = text.lower()
        
        immediate_keywords = ["immediate", "instant", "today", "now", "urgent"]
        short_term_keywords = ["week", "month", "quarter", "short"]
        long_term_keywords = ["year", "long", "structural", "permanent"]
        
        if any(keyword in text_lower for keyword in immediate_keywords):
            return "immediate"
        elif any(keyword in text_lower for keyword in long_term_keywords):
            return "long-term"
        elif any(keyword in text_lower for keyword in short_term_keywords):
            return "short-term"
        else:
            return "medium-term"
    
    def _calculate_prediction_confidence(self, sentiment_score: float, magnitude: str, sector_count: int) -> float:
        """Calculate confidence in prediction"""
        base_confidence = sentiment_score
        
        # Adjust based on magnitude
        if magnitude == "high":
            base_confidence += 0.1
        elif magnitude == "low":
            base_confidence -= 0.1
        
        # Adjust based on sector specificity
        if sector_count > 2:
            base_confidence += 0.05
        elif sector_count == 0:
            base_confidence -= 0.1
        
        return max(0.0, min(1.0, base_confidence))
    
    def _generate_recommendations(self, direction: str, magnitude: str, sectors: List[str]) -> List[str]:
        """Generate investment recommendations"""
        recommendations = []
        
        if direction == "bullish":
            if magnitude == "high":
                recommendations.append("Consider increasing equity allocation")
                recommendations.append("Look for entry points in quality stocks")
            else:
                recommendations.append("Maintain current positions with selective buying")
        
        elif direction == "bearish":
            if magnitude == "high":
                recommendations.append("Consider reducing equity exposure")
                recommendations.append("Increase cash positions and defensive assets")
            else:
                recommendations.append("Monitor positions closely for exit opportunities")
        
        else:  # neutral
            recommendations.append("Maintain current allocation")
            recommendations.append("Focus on stock-specific opportunities")
        
        # Sector-specific recommendations
        if sectors:
            for sector in sectors[:3]:
                if direction == "bullish":
                    recommendations.append(f"Consider increasing exposure to {sector} sector")
                elif direction == "bearish":
                    recommendations.append(f"Be cautious with {sector} sector exposure")
        
        return recommendations
    
    def _identify_risk_factors(self, text: str, sentiment: str) -> List[str]:
        """Identify risk factors"""
        text_lower = text.lower()
        risks = []
        
        risk_keywords = {
            "Global uncertainty": ["global", "international", "trade war", "geopolitical"],
            "Regulatory risk": ["regulation", "policy", "government", "rbi", "sebi"],
            "Economic slowdown": ["slowdown", "recession", "gdp", "growth"],
            "Market volatility": ["volatile", "volatility", "uncertain", "fluctuation"],
            "Sector-specific risk": ["sector", "industry", "competition"],
            "Currency risk": ["rupee", "dollar", "currency", "exchange rate"],
            "Interest rate risk": ["interest", "rate", "monetary", "rbi policy"]
        }
        
        for risk_name, keywords in risk_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                risks.append(risk_name)
        
        if not risks:
            risks = ["General market risk", "Economic uncertainty"]
        
        return risks[:5]
    
    def _identify_catalysts(self, text: str) -> List[str]:
        """Identify potential catalysts"""
        text_lower = text.lower()
        catalysts = []
        
        catalyst_keywords = {
            "Earnings announcement": ["earnings", "results", "quarterly"],
            "Policy decision": ["policy", "budget", "rbi", "government"],
            "Corporate action": ["merger", "acquisition", "ipo", "dividend"],
            "Economic data": ["gdp", "inflation", "pmi", "iip"],
            "Global events": ["fed", "global", "international", "trade"],
            "Sector development": ["sector", "industry", "technology"]
        }
        
        for catalyst_name, keywords in catalyst_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                catalysts.append(catalyst_name)
        
        return catalysts[:5]
    
    def analyze_market(self, hours_back: int = 24) -> Dict[str, Any]:
        """Perform comprehensive market analysis"""
        
        logger.info(f"Starting market analysis for last {hours_back} hours")
        
        # Fetch news
        news_articles = self.news_scraper.get_market_news(
            hours_back=hours_back, 
            max_articles=self.config.max_articles
        )
        
        logger.info(f"Fetched {len(news_articles)} articles")
        
        # Analyze each article
        sentiment_results = []
        prediction_results = []
        
        for article in news_articles:
            text = f"{article['title']} {article['summary']}"
            
            # Sentiment analysis
            sentiment = self.analyze_sentiment(text)
            sentiment['article_title'] = article['title']
            sentiment['article_source'] = article['source']
            sentiment_results.append(sentiment)
            
            # Market prediction
            prediction = self.predict_market_impact(text, sentiment)
            prediction['article_title'] = article['title']
            prediction['article_source'] = article['source']
            prediction_results.append(prediction)
        
        # Calculate overall metrics
        overall_sentiment = self._calculate_overall_sentiment(sentiment_results)
        overall_direction = self._calculate_overall_direction(prediction_results)
        confidence_score = self._calculate_overall_confidence(sentiment_results, prediction_results)
        
        # Extract insights
        key_events = self._extract_key_events(news_articles, sentiment_results, prediction_results)
        dominant_themes = self._extract_dominant_themes(news_articles)
        sector_sentiment = self._analyze_sector_sentiment(sentiment_results)
        
        return {
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "overall_sentiment": overall_sentiment,
                "overall_direction": overall_direction,
                "confidence_score": confidence_score,
                "articles_analyzed": len(news_articles)
            },
            "news_articles": news_articles,
            "sentiment_analysis": sentiment_results,
            "market_predictions": prediction_results,
            "key_events": key_events,
            "dominant_themes": dominant_themes,
            "sector_sentiment": sector_sentiment,
            "recommendations": self._generate_overall_recommendations(
                overall_direction, confidence_score, sector_sentiment
            )
        }
    
    def _calculate_overall_sentiment(self, sentiments: List[Dict]) -> str:
        """Calculate overall sentiment from individual results"""
        if not sentiments:
            return "neutral"
        
        sentiment_scores = {"positive": 0, "negative": 0, "neutral": 0}
        
        for s in sentiments:
            sentiment = s.get('sentiment', 'neutral')
            confidence = s.get('confidence', 0)
            sentiment_scores[sentiment] += confidence
        
        return max(sentiment_scores, key=sentiment_scores.get)
    
    def _calculate_overall_direction(self, predictions: List[Dict]) -> str:
        """Calculate overall market direction"""
        if not predictions:
            return "neutral"
        
        direction_scores = {"bullish": 0, "bearish": 0, "neutral": 0}
        
        for p in predictions:
            direction = p.get('direction', 'neutral')
            confidence = p.get('confidence', 0)
            direction_scores[direction] += confidence
        
        return max(direction_scores, key=direction_scores.get)
    
    def _calculate_overall_confidence(self, sentiments: List[Dict], predictions: List[Dict]) -> float:
        """Calculate overall confidence score"""
        all_confidences = []
        
        for s in sentiments:
            all_confidences.append(s.get('confidence', 0))
        
        for p in predictions:
            all_confidences.append(p.get('confidence', 0))
        
        return round(sum(all_confidences) / len(all_confidences), 3) if all_confidences else 0.0
    
    def _extract_key_events(self, news: List[Dict], sentiments: List[Dict], predictions: List[Dict]) -> List[str]:
        """Extract key events from analysis"""
        key_events = []
        
        for i, article in enumerate(news):
            if i < len(sentiments) and i < len(predictions):
                sentiment = sentiments[i]
                prediction = predictions[i]
                
                # Check significance
                is_significant = (
                    sentiment.get('urgency') == 'high' or
                    prediction.get('magnitude') == 'high' or
                    sentiment.get('confidence', 0) > 0.8 or
                    prediction.get('confidence', 0) > 0.8
                )
                
                if is_significant:
                    key_events.append(article['title'])
        
        return key_events[:10]
    
    def _extract_dominant_themes(self, news: List[Dict]) -> List[str]:
        """Extract dominant themes from news"""
        theme_counts = {}
        
        for article in news:
            text = f"{article['title']} {article['summary']}".lower()
            
            for sector in MarketKeywords.SECTOR_TERMS:
                if sector in text:
                    theme_counts[sector] = theme_counts.get(sector, 0) + 1
            
            for event in MarketKeywords.HIGH_IMPACT_EVENTS:
                if event in text:
                    theme_counts[event] = theme_counts.get(event, 0) + 1
        
        sorted_themes = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)
        return [theme for theme, count in sorted_themes[:5]]
    
    def _analyze_sector_sentiment(self, sentiments: List[Dict]) -> Dict[str, Dict]:
        """Analyze sentiment by sector"""
        sector_sentiment = {}
        
        for sentiment in sentiments:
            affected_sectors = sentiment.get('affected_sectors', [])
            sentiment_label = sentiment.get('sentiment', 'neutral')
            confidence = sentiment.get('confidence', 0)
            
            for sector in affected_sectors:
                if sector not in sector_sentiment:
                    sector_sentiment[sector] = {
                        'positive': 0, 'negative': 0, 'neutral': 0, 'total_confidence': 0
                    }
                
                sector_sentiment[sector][sentiment_label] += 1
                sector_sentiment[sector]['total_confidence'] += confidence
        
        # Calculate average confidence for each sector
        for sector in sector_sentiment:
            total_articles = sum([
                sector_sentiment[sector]['positive'],
                sector_sentiment[sector]['negative'],
                sector_sentiment[sector]['neutral']
            ])
            if total_articles > 0:
                sector_sentiment[sector]['avg_confidence'] = round(
                    sector_sentiment[sector]['total_confidence'] / total_articles, 3
                )
        
        return sector_sentiment
    
    def _generate_overall_recommendations(self, direction: str, confidence: float, sector_sentiment: Dict) -> List[str]:
        """Generate overall investment recommendations"""
        recommendations = []
        
        # Overall strategy
        if direction == "bullish" and confidence > 0.7:
            recommendations.append("Market outlook is positive - consider increasing equity allocation")
            recommendations.append("Look for quality stocks at reasonable valuations")
        elif direction == "bearish" and confidence > 0.7:
            recommendations.append("Market outlook is negative - consider defensive positioning")
            recommendations.append("Increase cash allocation and focus on quality defensive stocks")
        else:
            recommendations.append("Mixed market signals - maintain balanced approach")
            recommendations.append("Focus on stock-specific opportunities")
        
        # Sector recommendations
        if sector_sentiment:
            positive_sectors = []
            negative_sectors = []
            
            for sector, sentiment_data in sector_sentiment.items():
                if sentiment_data['positive'] > sentiment_data['negative']:
                    positive_sectors.append(sector)
                elif sentiment_data['negative'] > sentiment_data['positive']:
                    negative_sectors.append(sector)
            
            if positive_sectors:
                recommendations.append(f"Positive sectors to consider: {', '.join(positive_sectors[:3])}")
            
            if negative_sectors:
                recommendations.append(f"Exercise caution in: {', '.join(negative_sectors[:3])}")
        
        # Risk management
        recommendations.append("Maintain proper position sizing and risk management")
        recommendations.append("Stay updated with global market developments")
        
        return recommendations


def main():
    """Main function for HuggingFace implementation"""
    
    print("🇮🇳 Indian Market Analysis Agent (HuggingFace Edition)")
    print("=" * 60)
    
    try:
        # Initialize analyzer
        analyzer = HuggingFaceMarketAnalyzer()
        
        print("✅ Analyzer initialized successfully!")
        print("🤖 Using HuggingFace models for analysis")
        
        # Run analysis
        print("\n📰 Fetching and analyzing market news...")
        result = analyzer.analyze_market(hours_back=24)
        
        print(f"\n📊 Analysis completed!")
        print(f"🎯 Overall Sentiment: {result['summary']['overall_sentiment'].title()}")
        print(f"📈 Market Direction: {result['summary']['overall_direction'].title()}")
        print(f"🔍 Confidence Score: {result['summary']['confidence_score']}")
        print(f"📰 Articles Analyzed: {result['summary']['articles_analyzed']}")
        
        # Display key findings
        print(f"\n🔑 Key Events:")
        for event in result['key_events'][:5]:
            print(f"  • {event}")
        
        print(f"\n📊 Dominant Themes:")
        for theme in result['dominant_themes']:
            print(f"  • {theme.title()}")
        
        print(f"\n💡 Recommendations:")
        for rec in result['recommendations']:
            print(f"  • {rec}")
        
        # Save detailed results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"hf_market_analysis_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Detailed results saved to: {filename}")
        print("\n✅ Analysis completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in analysis: {e}")
        print(f"\n❌ Error: {str(e)}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you have internet connection for HuggingFace models")
        print("2. Install required packages: pip install transformers torch")
        print("3. Check if the news sources are accessible")


if __name__ == "__main__":
    main()