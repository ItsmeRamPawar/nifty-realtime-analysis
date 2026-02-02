"""
Main LangChain agent for Indian market analysis.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import json
from dataclasses import dataclass, asdict

from langchain_community.tools import BaseTool
from langchain_core.prompts import StringPromptTemplate
from langchain_core.agents import AgentAction, AgentFinish
from langchain.chains.llm import LLMChain
from langchain_core.callbacks.base import BaseCallbackHandler
from pydantic import BaseModel
from typing import Type
import pandas as pd

from news_scraper import IndianMarketNewsScraper
from llm_manager import LLMManagerFactory, LLMProvider, BaseLLMManager
from realtime_nifty_agent import RealTimeNiftyAgent

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MarketAnalysisResult:
    """Data class to hold market analysis results"""
    timestamp: str
    news_articles: List[Dict]
    sentiment_analysis: List[Dict]
    market_predictions: List[Dict]
    overall_sentiment: str
    overall_prediction: str
    confidence_score: float
    key_events: List[str]
    recommendations: List[str]
    risk_factors: List[str]


class MarketAnalysisCallbackHandler(BaseCallbackHandler):
    """Callback handler to track agent execution"""
    
    def __init__(self):
        self.actions = []
        self.observations = []
    
    def on_agent_action(self, action: AgentAction, **kwargs):
        self.actions.append(action)
        logger.info(f"Agent Action: {action.tool} - {action.tool_input}")
    
    def on_agent_finish(self, finish: AgentFinish, **kwargs):
        logger.info(f"Agent Finished: {finish.return_values}")


class IndianMarketAgent:
    """Main agent class for Indian market analysis"""
    
    def __init__(self, llm_provider: LLMProvider = LLMProvider.OLLAMA, **llm_kwargs):
        """Initialize the market analysis agent"""
        
        # Initialize components
        self.news_scraper = IndianMarketNewsScraper()
        self.llm_manager = LLMManagerFactory.create_manager(llm_provider, **llm_kwargs)
        self.callback_handler = MarketAnalysisCallbackHandler()
        self.realtime_nifty = RealTimeNiftyAgent(llm_manager=self.llm_manager)
        
        # Initialize tools
        self.tools = self._create_tools()
        
        logger.info("Indian Market Agent initialized successfully")
    
    def _create_tools(self) -> List[BaseTool]:
        """Create LangChain tools for the agent"""
        
        class FetchNewsSchema(BaseModel):
            hours_back: str = "24"
        
        class AnalyzeSentimentSchema(BaseModel):
            news_text: str
        
        class PredictImpactSchema(BaseModel):
            input_data: str
        
        class MarketSummarySchema(BaseModel):
            input_str: str = ""
        
        class RealTimeNiftySchema(BaseModel):
            input_str: str = ""
        
        class CombinedAnalysisSchema(BaseModel):
            input_str: str = ""
        
        class RealTimeNiftyTool(BaseTool):
            name: str = "get_realtime_nifty"
            description: str = "Get real-time NIFTY 50 chart analysis and movement predictions."
            args_schema: Type[BaseModel] = RealTimeNiftySchema
            
            def _run(self, input_str: str = "") -> str:
                return self._parent._get_realtime_nifty_tool(input_str)
        
        class CombinedAnalysisTool(BaseTool):
            name: str = "get_combined_analysis"
            description: str = "Get combined technical and fundamental analysis with weighted scoring (60% technical + 40% news sentiment)."
            args_schema: Type[BaseModel] = CombinedAnalysisSchema
            
            def _run(self, input_str: str = "") -> str:
                return self._parent._get_combined_analysis_tool(input_str)
        
        class FetchNewsTool(BaseTool):
            name: str = "fetch_market_news"
            description: str = "Fetch latest Indian market news and events. Input should be number of hours to look back (default 24)."
            args_schema: Type[BaseModel] = FetchNewsSchema
            
            def _run(self, hours_back: str = "24") -> str:
                return self._parent._fetch_news_tool(hours_back)
        
        class AnalyzeSentimentTool(BaseTool):
            name: str = "analyze_sentiment"
            description: str = "Analyze sentiment of news text. Input should be the news text to analyze."
            args_schema: Type[BaseModel] = AnalyzeSentimentSchema
            
            def _run(self, news_text: str) -> str:
                return self._parent._analyze_sentiment_tool(news_text)
        
        class PredictImpactTool(BaseTool):
            name: str = "predict_market_impact"
            description: str = "Predict market impact based on news and sentiment. Input should be JSON string with 'news' and 'sentiment' keys."
            args_schema: Type[BaseModel] = PredictImpactSchema
            
            def _run(self, input_data: str) -> str:
                return self._parent._predict_impact_tool(input_data)
        
        class MarketSummaryTool(BaseTool):
            name: str = "get_market_summary"
            description: str = "Get overall market summary and recommendations. No input required."
            args_schema: Type[BaseModel] = MarketSummarySchema
            
            def _run(self, input_str: str = "") -> str:
                return self._parent._get_market_summary_tool(input_str)
        
        # Set parent reference for tools
        fetch_tool = FetchNewsTool()
        fetch_tool._parent = self
        
        sentiment_tool = AnalyzeSentimentTool()
        sentiment_tool._parent = self
        
        impact_tool = PredictImpactTool()
        impact_tool._parent = self
        
        summary_tool = MarketSummaryTool()
        summary_tool._parent = self
        
        nifty_tool = RealTimeNiftyTool()
        nifty_tool._parent = self
        
        combined_tool = CombinedAnalysisTool()
        combined_tool._parent = self
        
        tools = [fetch_tool, sentiment_tool, impact_tool, summary_tool, nifty_tool, combined_tool]
        
        return tools
    
    def _fetch_news_tool(self, hours_back: str = "24") -> str:
        """Tool function to fetch market news"""
        try:
            hours = int(hours_back)
            news_articles = self.news_scraper.get_market_news(hours_back=hours, max_articles=20)
            
            # Store news for later use
            self._current_news = news_articles
            
            # Return summary
            summary = f"Fetched {len(news_articles)} market news articles from last {hours} hours.\n\n"
            
            for i, article in enumerate(news_articles[:5], 1):
                summary += f"{i}. {article['title']}\n   Source: {article['source']}\n   Summary: {article['summary'][:150]}...\n\n"
            
            return summary
            
        except Exception as e:
            logger.error(f"Error fetching news: {e}")
            return f"Error fetching news: {str(e)}"
    
    def _analyze_sentiment_tool(self, news_text: str) -> str:
        """Tool function to analyze sentiment"""
        try:
            sentiment_result = self.llm_manager.analyze_sentiment(news_text)
            return json.dumps(sentiment_result, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {e}")
            return f"Error analyzing sentiment: {str(e)}"
    
    def _predict_impact_tool(self, input_data: str) -> str:
        """Tool function to predict market impact"""
        try:
            # Parse input JSON
            data = json.loads(input_data)
            news_text = data.get('news', '')
            sentiment = data.get('sentiment', {})
            
            prediction_result = self.llm_manager.predict_market_impact(news_text, sentiment)
            return json.dumps(prediction_result, indent=2)
        except Exception as e:
            logger.error(f"Error predicting impact: {e}")
            return f"Error predicting impact: {str(e)}"
    
    def _get_market_summary_tool(self, input_str: str = "") -> str:
        """Tool function to get overall market summary"""
        try:
            if not hasattr(self, '_current_news'):
                return "No news data available. Please fetch news first."
            
            # Analyze all news articles
            all_sentiments = []
            all_predictions = []
            key_events = []
            
            for article in self._current_news[:10]:  # Limit to avoid token limits
                # Analyze sentiment
                sentiment = self.llm_manager.analyze_sentiment(article['title'] + " " + article['summary'])
                all_sentiments.append(sentiment)
                
                # Predict impact
                prediction = self.llm_manager.predict_market_impact(article['title'] + " " + article['summary'], sentiment)
                all_predictions.append(prediction)
                
                # Extract key events
                if sentiment.get('urgency') == 'high' or prediction.get('magnitude') == 'high':
                    key_events.append(article['title'])
            
            # Calculate overall metrics
            positive_count = sum(1 for s in all_sentiments if s.get('sentiment') == 'positive')
            negative_count = sum(1 for s in all_sentiments if s.get('sentiment') == 'negative')
            total_count = len(all_sentiments)
            
            if positive_count > negative_count:
                overall_sentiment = "positive"
            elif negative_count > positive_count:
                overall_sentiment = "negative"
            else:
                overall_sentiment = "neutral"
            
            bullish_count = sum(1 for p in all_predictions if p.get('direction') == 'bullish')
            bearish_count = sum(1 for p in all_predictions if p.get('direction') == 'bearish')
            
            if bullish_count > bearish_count:
                overall_prediction = "bullish"
            elif bearish_count > bullish_count:
                overall_prediction = "bearish"
            else:
                overall_prediction = "neutral"
            
            # Calculate confidence
            avg_confidence = sum(s.get('confidence', 0) for s in all_sentiments) / max(len(all_sentiments), 1)
            
            summary = {
                "overall_sentiment": overall_sentiment,
                "overall_prediction": overall_prediction,
                "confidence_score": round(avg_confidence, 2),
                "total_articles_analyzed": total_count,
                "key_events": key_events[:5],
                "sentiment_breakdown": {
                    "positive": positive_count,
                    "negative": negative_count,
                    "neutral": total_count - positive_count - negative_count
                },
                "market_direction_breakdown": {
                    "bullish": bullish_count,
                    "bearish": bearish_count,
                    "neutral": len(all_predictions) - bullish_count - bearish_count
                }
            }
            
            return json.dumps(summary, indent=2)
            
        except Exception as e:
            logger.error(f"Error getting market summary: {e}")
            return f"Error getting market summary: {str(e)}"
    
    def _get_realtime_nifty_tool(self, input_str: str = "") -> str:
        """Tool function to get real-time NIFTY analysis"""
        try:
            logger.info("Fetching real-time NIFTY analysis...")
            analysis = self.realtime_nifty.get_current_analysis()
            
            if 'error' in analysis:
                return f"Error fetching NIFTY data: {analysis['error']}"
            
            # Format response for LLM consumption
            market_data = analysis['market_data']
            indicators = analysis['technical_indicators']
            trend = analysis['trend_analysis']
            signals = analysis['trading_signals']
            
            response = {
                "timestamp": analysis['timestamp'],
                "nifty_current_price": market_data['current_price'],
                "price_change": market_data['change'],
                "price_change_percent": market_data['change_percent'],
                "trend_direction": trend['trend_direction'],
                "trend_strength": trend['trend_strength'],
                "trend_confidence": trend['confidence'],
                "trading_signal": signals['action'],
                "signal_confidence": signals['confidence'],
                "rsi": indicators['rsi'],
                "support_level": indicators['support'],
                "resistance_level": indicators['resistance'],
                "key_signals": trend['signals'][:3],
                "recommendations": signals['reasoning'][:3],
                "risk_reward_ratio": signals.get('risk_reward_ratio', 0),
                "position_size": signals['position_size'],
                "time_frame": signals['time_frame']
            }
            
            # Add LLM insights if available
            if 'llm_insights' in analysis and 'error' not in analysis['llm_insights']:
                response['ai_summary'] = analysis['llm_insights'].get('market_summary', '')
                response['short_term_outlook'] = analysis['llm_insights'].get('short_term_outlook', '')
            
            return json.dumps(response, indent=2)
            
        except Exception as e:
            logger.error(f"Error getting real-time NIFTY analysis: {e}")
            return f"Error getting real-time NIFTY analysis: {str(e)}"
    
    def _get_combined_analysis_tool(self, input_str: str = "") -> str:
        """Tool function to get combined technical and fundamental analysis"""
        try:
            logger.info("Fetching combined technical and fundamental analysis...")
            
            # This needs to be run in async context
            import asyncio
            try:
                # Try to get current event loop
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If already in async context, create a task
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(
                            asyncio.run, 
                            self.realtime_nifty.get_combined_analysis()
                        )
                        analysis = future.result(timeout=30)
                else:
                    # If not in async context, run normally
                    analysis = asyncio.run(self.realtime_nifty.get_combined_analysis())
            except RuntimeError:
                # Fallback: run in new event loop
                analysis = asyncio.run(self.realtime_nifty.get_combined_analysis())
            
            if 'error' in analysis:
                return f"Error in combined analysis: {analysis['error']}"
            
            # Format response for LLM consumption
            combined_score = analysis.get('combined_score', 0)
            recommendation = analysis.get('recommendation', 'UNKNOWN')
            confidence_level = analysis.get('confidence_level', 'unknown')
            risk_level = analysis.get('risk_level', 'unknown')
            
            tech_analysis = analysis.get('technical_analysis', {})
            fund_analysis = analysis.get('fundamental_analysis', {})
            
            market_data = tech_analysis.get('market_data', {})
            
            response = {
                "timestamp": analysis.get('timestamp', ''),
                "combined_score": combined_score,
                "recommendation": recommendation,
                "confidence_level": confidence_level,
                "risk_level": risk_level,
                
                # Component scores
                "technical_score": analysis.get('technical_score', 0),
                "fundamental_score": analysis.get('fundamental_score', 0),
                "technical_weight": analysis.get('technical_weight', 0.6),
                "fundamental_weight": analysis.get('fundamental_weight', 0.4),
                
                # Market data
                "nifty_current_price": market_data.get('current_price', 0),
                "price_change": market_data.get('change', 0),
                "price_change_percent": market_data.get('change_percent', 0),
                
                # Technical highlights
                "rsi": tech_analysis.get('technical_indicators', {}).get('rsi', 0),
                "trend_direction": tech_analysis.get('trend_analysis', {}).get('trend_direction', 'unknown'),
                "trading_signal": tech_analysis.get('trading_signals', {}).get('action', 'UNKNOWN'),
                
                # Fundamental highlights  
                "news_sentiment": fund_analysis.get('overall_sentiment', 'neutral'),
                "articles_analyzed": fund_analysis.get('articles_analyzed', 0),
                "high_impact_events": fund_analysis.get('high_impact_events', 0),
                
                # Insights
                "key_insights": analysis.get('key_insights', []),
                "market_regime": analysis.get('market_regime', 'Unknown'),
                "risk_factors": analysis.get('risk_factors', [])
            }
            
            return json.dumps(response, indent=2)
            
        except Exception as e:
            logger.error(f"Error getting combined analysis: {e}")
            return f"Error getting combined analysis: {str(e)}"
    
    def analyze_market(self, hours_back: int = 24, detailed: bool = True) -> MarketAnalysisResult:
        """Perform comprehensive market analysis"""
        
        logger.info(f"Starting market analysis for last {hours_back} hours")
        
        try:
            # Step 1: Fetch news
            news_articles = self.news_scraper.get_market_news(hours_back=hours_back, max_articles=30)
            logger.info(f"Fetched {len(news_articles)} news articles")
            
            # Step 2: Analyze sentiment for each article
            sentiment_results = []
            for article in news_articles:
                text = f"{article['title']} {article['summary']}"
                sentiment = self.llm_manager.analyze_sentiment(text)
                sentiment['article_title'] = article['title']
                sentiment['article_source'] = article['source']
                sentiment_results.append(sentiment)
            
            logger.info(f"Completed sentiment analysis for {len(sentiment_results)} articles")
            
            # Step 3: Predict market impact for each article
            prediction_results = []
            for i, article in enumerate(news_articles):
                if i < len(sentiment_results):
                    text = f"{article['title']} {article['summary']}"
                    prediction = self.llm_manager.predict_market_impact(text, sentiment_results[i])
                    prediction['article_title'] = article['title']
                    prediction['article_source'] = article['source']
                    prediction_results.append(prediction)
            
            logger.info(f"Completed market prediction for {len(prediction_results)} articles")
            
            # Step 4: Calculate overall metrics
            overall_sentiment, overall_prediction, confidence_score = self._calculate_overall_metrics(
                sentiment_results, prediction_results
            )
            
            # Step 5: Extract key events and recommendations
            key_events = self._extract_key_events(news_articles, sentiment_results, prediction_results)
            recommendations = self._generate_recommendations(sentiment_results, prediction_results, overall_prediction)
            risk_factors = self._identify_risk_factors(sentiment_results, prediction_results)
            
            # Create result object
            result = MarketAnalysisResult(
                timestamp=datetime.now().isoformat(),
                news_articles=news_articles,
                sentiment_analysis=sentiment_results,
                market_predictions=prediction_results,
                overall_sentiment=overall_sentiment,
                overall_prediction=overall_prediction,
                confidence_score=confidence_score,
                key_events=key_events,
                recommendations=recommendations,
                risk_factors=risk_factors
            )
            
            logger.info("Market analysis completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Error in market analysis: {e}")
            raise
    
    def _calculate_overall_metrics(self, sentiments: List[Dict], predictions: List[Dict]) -> tuple:
        """Calculate overall sentiment and prediction metrics"""
        
        # Sentiment calculation
        sentiment_scores = {
            'positive': sum(1 for s in sentiments if s.get('sentiment') == 'positive'),
            'negative': sum(1 for s in sentiments if s.get('sentiment') == 'negative'),
            'neutral': sum(1 for s in sentiments if s.get('sentiment') == 'neutral')
        }
        
        overall_sentiment = max(sentiment_scores, key=sentiment_scores.get)
        
        # Prediction calculation
        prediction_scores = {
            'bullish': sum(1 for p in predictions if p.get('direction') == 'bullish'),
            'bearish': sum(1 for p in predictions if p.get('direction') == 'bearish'),
            'neutral': sum(1 for p in predictions if p.get('direction') == 'neutral')
        }
        
        overall_prediction = max(prediction_scores, key=prediction_scores.get)
        
        # Confidence calculation
        avg_confidence = sum(s.get('confidence', 0) for s in sentiments) / max(len(sentiments), 1)
        
        return overall_sentiment, overall_prediction, round(avg_confidence, 2)
    
    def _extract_key_events(self, news: List[Dict], sentiments: List[Dict], predictions: List[Dict]) -> List[str]:
        """Extract key market-impacting events"""
        key_events = []
        
        for i, article in enumerate(news):
            if i < len(sentiments) and i < len(predictions):
                sentiment = sentiments[i]
                prediction = predictions[i]
                
                # Check if event is significant
                is_significant = (
                    sentiment.get('urgency') == 'high' or
                    prediction.get('magnitude') == 'high' or
                    sentiment.get('confidence', 0) > 0.8
                )
                
                if is_significant:
                    key_events.append(article['title'])
        
        return key_events[:10]  # Return top 10
    
    def _generate_recommendations(self, sentiments: List[Dict], predictions: List[Dict], overall_prediction: str) -> List[str]:
        """Generate investment recommendations"""
        recommendations = []
        
        # High-confidence predictions
        high_conf_predictions = [p for p in predictions if p.get('confidence', 0) > 0.7]
        
        if overall_prediction == 'bullish':
            recommendations.append("Consider increasing equity exposure in fundamentally strong stocks")
            recommendations.append("Monitor for entry points in growth sectors")
        elif overall_prediction == 'bearish':
            recommendations.append("Consider reducing risk exposure and increasing cash positions")
            recommendations.append("Look for defensive stocks and hedging opportunities")
        else:
            recommendations.append("Maintain current allocation with cautious optimism")
            recommendations.append("Focus on stock-specific opportunities rather than broad market moves")
        
        # Sector-specific recommendations
        affected_sectors = []
        for prediction in predictions:
            sectors = prediction.get('affected_sectors', [])
            affected_sectors.extend(sectors)
        
        # Count sector mentions
        sector_counts = {}
        for sector in affected_sectors:
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
        
        # Add sector-specific recommendations
        for sector, count in sorted(sector_counts.items(), key=lambda x: x[1], reverse=True)[:3]:
            if sector != 'general':
                recommendations.append(f"Pay special attention to {sector} sector developments")
        
        return recommendations
    
    def _identify_risk_factors(self, sentiments: List[Dict], predictions: List[Dict]) -> List[str]:
        """Identify key risk factors"""
        risk_factors = []
        
        # Sentiment-based risks
        negative_sentiments = [s for s in sentiments if s.get('sentiment') == 'negative']
        if len(negative_sentiments) > len(sentiments) * 0.3:
            risk_factors.append("High proportion of negative market sentiment")
        
        # Prediction-based risks
        high_risk_predictions = [p for p in predictions if 'risk' in str(p.get('risk_factors', []))]
        if high_risk_predictions:
            # Extract common risk themes
            all_risks = []
            for prediction in predictions:
                all_risks.extend(prediction.get('risk_factors', []))
            
            risk_counts = {}
            for risk in all_risks:
                risk_counts[risk] = risk_counts.get(risk, 0) + 1
            
            # Add top risks
            for risk, count in sorted(risk_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                risk_factors.append(risk)
        
        # Default risks
        if not risk_factors:
            risk_factors = [
                "Market volatility due to global factors",
                "Regulatory policy changes",
                "Economic indicator fluctuations"
            ]
        
        return risk_factors
    
    def generate_report(self, analysis_result: MarketAnalysisResult, save_to_file: bool = True) -> str:
        """Generate a comprehensive market analysis report"""
        
        report = f"""
# Indian Market Analysis Report
## Generated on: {analysis_result.timestamp}

## Executive Summary
- **Overall Market Sentiment**: {analysis_result.overall_sentiment.title()}
- **Market Prediction**: {analysis_result.overall_prediction.title()}
- **Confidence Score**: {analysis_result.confidence_score}/1.0
- **Articles Analyzed**: {len(analysis_result.news_articles)}

## Key Events Identified
{chr(10).join(f"• {event}" for event in analysis_result.key_events)}

## Market Sentiment Breakdown
"""
        
        # Add sentiment breakdown
        sentiment_counts = {}
        for s in analysis_result.sentiment_analysis:
            sentiment = s.get('sentiment', 'unknown')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        for sentiment, count in sentiment_counts.items():
            percentage = (count / len(analysis_result.sentiment_analysis)) * 100
            report += f"- {sentiment.title()}: {count} articles ({percentage:.1f}%)\n"
        
        report += f"""

## Market Direction Predictions
"""
        
        # Add prediction breakdown
        direction_counts = {}
        for p in analysis_result.market_predictions:
            direction = p.get('direction', 'unknown')
            direction_counts[direction] = direction_counts.get(direction, 0) + 1
        
        for direction, count in direction_counts.items():
            percentage = (count / len(analysis_result.market_predictions)) * 100
            report += f"- {direction.title()}: {count} predictions ({percentage:.1f}%)\n"
        
        report += f"""

## Recommendations
{chr(10).join(f"• {rec}" for rec in analysis_result.recommendations)}

## Risk Factors to Monitor
{chr(10).join(f"• {risk}" for risk in analysis_result.risk_factors)}

## Detailed Analysis
### Top News Articles
"""
        
        # Add top 5 news articles with analysis
        for i, article in enumerate(analysis_result.news_articles[:5], 1):
            sentiment = analysis_result.sentiment_analysis[i-1] if i-1 < len(analysis_result.sentiment_analysis) else {}
            prediction = analysis_result.market_predictions[i-1] if i-1 < len(analysis_result.market_predictions) else {}
            
            report += f"""
#### {i}. {article['title']}
**Source**: {article['source']}
**Sentiment**: {sentiment.get('sentiment', 'N/A').title()} (Confidence: {sentiment.get('confidence', 0):.2f})
**Market Impact**: {prediction.get('direction', 'N/A').title()} - {prediction.get('magnitude', 'N/A').title()}
**Summary**: {article['summary'][:200]}...
"""
        
        report += f"""

---
*Report generated by Indian Market Analysis Agent*
*Disclaimer: This analysis is for informational purposes only and should not be considered as financial advice.*
"""
        
        # Save to file if requested
        if save_to_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"market_analysis_report_{timestamp}.md"
            filepath = os.path.join(os.getcwd(), filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logger.info(f"Report saved to: {filepath}")
        
        return report


def main():
    """Main function to run the market analysis agent"""
    
    print("🇮🇳 Indian Market Analysis Agent")
    print("=" * 50)
    
    try:
        # Initialize agent with Ollama (change to HuggingFace if Ollama is not available)
        agent = IndianMarketAgent(
            llm_provider=LLMProvider.OLLAMA,
            model_name="llama2",  # or "mistral", "codellama", etc.
            base_url="http://localhost:11434"
        )
        
        print("✅ Agent initialized successfully!")
        
        # Run analysis
        print("\n📰 Fetching latest market news...")
        analysis_result = agent.analyze_market(hours_back=24, detailed=True)
        
        print(f"\n📊 Analysis completed! Analyzed {len(analysis_result.news_articles)} articles")
        print(f"🎯 Overall Sentiment: {analysis_result.overall_sentiment.title()}")
        print(f"📈 Market Prediction: {analysis_result.overall_prediction.title()}")
        print(f"🔍 Confidence Score: {analysis_result.confidence_score}/1.0")
        
        # Generate and display report
        print("\n📋 Generating detailed report...")
        report = agent.generate_report(analysis_result, save_to_file=True)
        
        print("\n" + "=" * 50)
        print("KEY FINDINGS:")
        print("=" * 50)
        
        print(f"\n🔑 Key Events:")
        for event in analysis_result.key_events[:5]:
            print(f"  • {event}")
        
        print(f"\n💡 Recommendations:")
        for rec in analysis_result.recommendations:
            print(f"  • {rec}")
        
        print(f"\n⚠️  Risk Factors:")
        for risk in analysis_result.risk_factors:
            print(f"  • {risk}")
        
        print("\n✅ Full report has been saved to file!")
        
    except Exception as e:
        logger.error(f"Error running agent: {e}")
        print(f"\n❌ Error: {str(e)}")
        print("\nTroubleshooting tips:")
        print("1. Make sure Ollama is installed and running: ollama serve")
        print("2. Install a model: ollama pull llama2")
        print("3. Or modify the code to use HuggingFace models instead")


if __name__ == "__main__":
    main()