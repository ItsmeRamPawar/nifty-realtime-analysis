#!/usr/bin/env python3
"""
Comprehensive demo of the LangChain-based Indian market agent
with real-time NIFTY analysis capabilities.
"""

import asyncio
import json
import logging
from datetime import datetime

from market_agent import IndianMarketAgent
from llm_manager import LLMProvider

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DemoRunner:
    def __init__(self):
        self.agent = None
    
    async def setup_agent(self):
        """Initialize the market agent"""
        try:
            logger.info("Initializing Indian Market Agent with Ollama...")
            self.agent = IndianMarketAgent(llm_provider=LLMProvider.OLLAMA)
            logger.info("Agent initialized successfully!")
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            raise
    
    def print_section(self, title: str):
        """Print a formatted section header"""
        print("\n" + "="*60)
        print(f"  {title}")
        print("="*60)
    
    async def demo_news_analysis(self):
        """Demo news fetching and analysis"""
        self.print_section("NEWS ANALYSIS DEMO")
        
        try:
            # Fetch news
            print("📰 Fetching latest Indian market news...")
            news_result = await self.agent.fetch_news()
            
            if news_result['status'] == 'success':
                articles = news_result['data']
                print(f"✅ Found {len(articles)} articles")
                
                # Show first few articles
                for i, article in enumerate(articles[:3]):
                    print(f"\n📄 Article {i+1}:")
                    print(f"Title: {article['title']}")
                    print(f"Source: {article['source']}")
                    print(f"Summary: {article['summary'][:200]}...")
                
                # Analyze sentiment for first article
                if articles:
                    first_article = articles[0]
                    print(f"\n🎯 Analyzing sentiment for: {first_article['title']}")
                    
                    sentiment_result = await self.agent.analyze_sentiment(
                        first_article['title'] + " " + first_article['summary']
                    )
                    
                    if sentiment_result['status'] == 'success':
                        sentiment = sentiment_result['data']
                        print(f"Sentiment: {sentiment.get('sentiment', 'Unknown')}")
                        print(f"Confidence: {sentiment.get('confidence', 0):.2f}")
                        print(f"Urgency: {sentiment.get('urgency', 'Unknown')}")
            
            else:
                print(f"❌ Failed to fetch news: {news_result['message']}")
                
        except Exception as e:
            logger.error(f"Error in news analysis demo: {e}")
            print(f"❌ Error: {e}")
    
    async def demo_realtime_nifty(self):
        """Demo real-time NIFTY analysis"""
        self.print_section("REAL-TIME NIFTY ANALYSIS DEMO")
        
        try:
            print("📈 Fetching real-time NIFTY data and analysis...")
            
            # Get real-time analysis
            nifty_result = await self.agent.realtime_nifty.get_current_analysis_async()
            
            if 'error' not in nifty_result:
                self.display_nifty_analysis(nifty_result)
            else:
                print(f"❌ Error getting NIFTY analysis: {nifty_result['error']}")
                
        except Exception as e:
            logger.error(f"Error in real-time NIFTY demo: {e}")
            print(f"❌ Error: {e}")
    
    def display_nifty_analysis(self, analysis):
        """Display NIFTY analysis in a formatted way"""
        try:
            market_data = analysis.get('market_data', {})
            indicators = analysis.get('technical_indicators', {})
            trend = analysis.get('trend_analysis', {})
            signals = analysis.get('trading_signals', {})
            
            # Market Data
            print(f"\n💰 Current NIFTY Data:")
            print(f"   Price: ₹{market_data.get('current_price', 'N/A')}")
            print(f"   Change: {market_data.get('change', 'N/A')} ({market_data.get('change_percent', 'N/A')}%)")
            print(f"   Volume: {market_data.get('volume', 'N/A'):,}")
            
            # Technical Indicators
            print(f"\n📊 Technical Indicators:")
            print(f"   RSI: {indicators.get('rsi', 'N/A'):.2f}" if indicators.get('rsi') else "   RSI: N/A")
            print(f"   Support: ₹{indicators.get('support', 'N/A')}")
            print(f"   Resistance: ₹{indicators.get('resistance', 'N/A')}")
            
            if indicators.get('macd'):
                macd = indicators['macd']
                print(f"   MACD: {macd.get('macd', 'N/A'):.2f}")
                print(f"   Signal: {macd.get('signal', 'N/A'):.2f}")
            
            # Trend Analysis
            print(f"\n📈 Trend Analysis:")
            print(f"   Direction: {trend.get('trend_direction', 'N/A').upper()}")
            print(f"   Strength: {trend.get('trend_strength', 'N/A')}")
            print(f"   Confidence: {trend.get('confidence', 0):.1f}%")
            
            # Trading Signals
            print(f"\n🎯 Trading Signals:")
            print(f"   Action: {signals.get('action', 'N/A').upper()}")
            print(f"   Confidence: {signals.get('confidence', 0):.1f}%")
            print(f"   Risk/Reward: {signals.get('risk_reward_ratio', 'N/A')}")
            print(f"   Position Size: {signals.get('position_size', 'N/A')}")
            print(f"   Time Frame: {signals.get('time_frame', 'N/A')}")
            
            # Key Signals
            if trend.get('signals'):
                print(f"\n🔍 Key Signals:")
                for signal in trend['signals'][:3]:
                    print(f"   • {signal}")
            
            # Reasoning
            if signals.get('reasoning'):
                print(f"\n💡 Reasoning:")
                for reason in signals['reasoning'][:3]:
                    print(f"   • {reason}")
            
            # LLM Insights
            if 'llm_insights' in analysis and 'error' not in analysis['llm_insights']:
                insights = analysis['llm_insights']
                print(f"\n🤖 AI Insights:")
                if insights.get('market_summary'):
                    print(f"   Summary: {insights['market_summary']}")
                if insights.get('short_term_outlook'):
                    print(f"   Outlook: {insights['short_term_outlook']}")
                if insights.get('confidence_score'):
                    print(f"   AI Confidence: {insights['confidence_score']:.1f}%")
            
        except Exception as e:
            logger.error(f"Error displaying NIFTY analysis: {e}")
            print(f"❌ Error displaying analysis: {e}")
    
    async def demo_market_summary(self):
        """Demo market summary generation"""
        self.print_section("MARKET SUMMARY DEMO")
        
        try:
            print("📊 Generating comprehensive market summary...")
            
            # First get news to analyze
            await self.agent.fetch_news()
            
            # Get market summary
            summary_result = await self.agent.get_market_summary()
            
            if summary_result['status'] == 'success':
                summary = summary_result['data']
                
                print(f"\n🎯 Overall Analysis:")
                print(f"   Sentiment: {summary.get('overall_sentiment', 'N/A').upper()}")
                print(f"   Prediction: {summary.get('overall_prediction', 'N/A').upper()}")
                print(f"   Confidence: {summary.get('confidence_score', 0):.2f}")
                print(f"   Articles Analyzed: {summary.get('total_articles_analyzed', 0)}")
                
                # Sentiment breakdown
                if summary.get('sentiment_breakdown'):
                    breakdown = summary['sentiment_breakdown']
                    print(f"\n📈 Sentiment Breakdown:")
                    print(f"   Positive: {breakdown.get('positive', 0)}")
                    print(f"   Negative: {breakdown.get('negative', 0)}")
                    print(f"   Neutral: {breakdown.get('neutral', 0)}")
                
                # Key events
                if summary.get('key_events'):
                    print(f"\n🚨 Key Events:")
                    for event in summary['key_events']:
                        print(f"   • {event}")
            
            else:
                print(f"❌ Failed to get market summary: {summary_result['message']}")
                
        except Exception as e:
            logger.error(f"Error in market summary demo: {e}")
            print(f"❌ Error: {e}")
    
    async def demo_real_time_monitoring(self, duration_minutes=2):
        """Demo real-time monitoring capabilities"""
        self.print_section("REAL-TIME MONITORING DEMO")
        
        print(f"🔄 Starting real-time monitoring for {duration_minutes} minutes...")
        print("   (This will show NIFTY updates every 30 seconds)")
        
        try:
            # Start monitoring
            monitoring_task = asyncio.create_task(
                self.agent.realtime_nifty.start_monitoring(
                    interval_seconds=30,
                    duration_minutes=duration_minutes
                )
            )
            
            # Wait for completion
            await monitoring_task
            
        except Exception as e:
            logger.error(f"Error in real-time monitoring demo: {e}")
            print(f"❌ Error: {e}")
    
    async def interactive_demo(self):
        """Interactive demo allowing user to choose what to test"""
        self.print_section("INTERACTIVE DEMO")
        
        while True:
            print(f"\n🎮 Choose a demo option:")
            print("1. News Analysis")
            print("2. Real-time NIFTY Analysis")
            print("3. Market Summary")
            print("4. Real-time Monitoring (2 min)")
            print("5. Run All Demos")
            print("6. Exit")
            
            choice = input("\nEnter your choice (1-6): ").strip()
            
            if choice == '1':
                await self.demo_news_analysis()
            elif choice == '2':
                await self.demo_realtime_nifty()
            elif choice == '3':
                await self.demo_market_summary()
            elif choice == '4':
                await self.demo_real_time_monitoring()
            elif choice == '5':
                await self.run_all_demos()
            elif choice == '6':
                print("👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please try again.")
    
    async def run_all_demos(self):
        """Run all demos in sequence"""
        print("🚀 Running all demos...")
        
        await self.demo_news_analysis()
        await asyncio.sleep(2)
        
        await self.demo_realtime_nifty()
        await asyncio.sleep(2)
        
        await self.demo_market_summary()
        
        print("\n✅ All demos completed!")

async def main():
    """Main function to run the demo"""
    print("🇮🇳 Indian Market Analysis Agent - Comprehensive Demo")
    print("=" * 60)
    
    demo = DemoRunner()
    
    try:
        # Setup agent
        await demo.setup_agent()
        
        # Ask user what they want to do
        print(f"\n🎯 What would you like to demo?")
        print("1. Interactive Demo (choose what to run)")
        print("2. Quick Demo (news + NIFTY analysis)")
        print("3. Full Demo (all features)")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            await demo.interactive_demo()
        elif choice == '2':
            await demo.demo_news_analysis()
            await demo.demo_realtime_nifty()
        elif choice == '3':
            await demo.run_all_demos()
        else:
            print("❌ Invalid choice. Running quick demo...")
            await demo.demo_news_analysis()
            await demo.demo_realtime_nifty()
            
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user. Goodbye!")
    except Exception as e:
        logger.error(f"Error in main demo: {e}")
        print(f"❌ Demo failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())