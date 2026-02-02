#!/usr/bin/env python3
"""
Combined Technical & Fundamental NIFTY Analysis Demo
"""

import asyncio
import logging
from datetime import datetime

from realtime_nifty_agent import RealTimeNiftyAgent
from llm_manager import LLMManagerFactory, LLMProvider

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CombinedAnalysisDemo:
    def __init__(self):
        self.agent = None
    
    async def setup_agent(self):
        """Initialize the market agent"""
        try:
            logger.info("Initializing NIFTY Agent with combined analysis...")
            llm_manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
            self.agent = RealTimeNiftyAgent(llm_manager=llm_manager)
            logger.info("Agent initialized successfully!")
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            raise
    
    def print_header(self, title: str):
        """Print a formatted header"""
        print("\n" + "="*80)
        print(f"  {title}")
        print("="*80)
    
    async def demo_technical_only(self):
        """Demo technical analysis only"""
        self.print_header("TECHNICAL ANALYSIS ONLY")
        
        try:
            print("📈 Fetching real-time technical analysis...")
            tech_analysis = self.agent.get_current_analysis()
            
            if 'error' not in tech_analysis:
                self._display_technical_summary(tech_analysis)
            else:
                print(f"❌ Error: {tech_analysis['error']}")
                
        except Exception as e:
            logger.error(f"Error in technical demo: {e}")
            print(f"❌ Error: {e}")
    
    async def demo_fundamental_only(self):
        """Demo fundamental analysis only"""
        self.print_header("FUNDAMENTAL ANALYSIS ONLY")
        
        try:
            print("📰 Fetching and analyzing recent news...")
            fund_analysis = await self.agent.get_fundamental_analysis()
            
            if 'error' not in fund_analysis:
                self._display_fundamental_summary(fund_analysis)
            else:
                print(f"❌ Error: {fund_analysis['error']}")
                
        except Exception as e:
            logger.error(f"Error in fundamental demo: {e}")
            print(f"❌ Error: {e}")
    
    async def demo_combined_analysis(self):
        """Demo combined technical and fundamental analysis"""
        self.print_header("COMBINED TECHNICAL & FUNDAMENTAL ANALYSIS")
        
        try:
            print("🎯 Performing combined analysis with weighted scoring...")
            combined_analysis = await self.agent.get_combined_analysis()
            
            if 'error' not in combined_analysis:
                self._display_combined_summary(combined_analysis)
            else:
                print(f"❌ Error: {combined_analysis['error']}")
                
        except Exception as e:
            logger.error(f"Error in combined demo: {e}")
            print(f"❌ Error: {e}")
    
    async def demo_real_time_monitoring(self, duration_minutes=3):
        """Demo real-time monitoring with both technical and fundamental updates"""
        self.print_header("REAL-TIME COMBINED MONITORING")
        
        try:
            print(f"🔄 Starting {duration_minutes}-minute monitoring demo...")
            print("   • Technical updates every 60 seconds")
            print("   • Fundamental updates every 2 minutes")
            
            await self.agent.start_combined_monitoring(
                tech_interval_seconds=60,
                news_interval_minutes=2,
                duration_minutes=duration_minutes
            )
            
        except Exception as e:
            logger.error(f"Error in monitoring demo: {e}")
            print(f"❌ Error: {e}")
    
    def _display_technical_summary(self, analysis):
        """Display technical analysis summary"""
        
        market_data = analysis.get('market_data', {})
        indicators = analysis.get('technical_indicators', {})
        trend = analysis.get('trend_analysis', {})
        signals = analysis.get('trading_signals', {})
        
        price = market_data.get('current_price', 0)
        change = market_data.get('change', 0)
        change_pct = market_data.get('change_percent', 0)
        
        direction_emoji = "🔴" if change < 0 else "🟢" if change > 0 else "⚫"
        
        print(f"\\n💰 Current Price: ₹{price:,.2f} {direction_emoji}")
        print(f"📊 Change: {change:+.2f} ({change_pct:+.2f}%)")
        
        # Technical indicators
        rsi = indicators.get('rsi', 0)
        support = indicators.get('support', 0)
        resistance = indicators.get('resistance', 0)
        
        rsi_status = "🔴 Overbought" if rsi > 70 else "🔴 Oversold" if rsi < 30 else "🟢 Normal"
        
        print(f"\\n📈 Technical Indicators:")
        print(f"   RSI: {rsi:.1f} {rsi_status}")
        print(f"   Support: ₹{support:,.2f}")
        print(f"   Resistance: ₹{resistance:,.2f}")
        
        # Trend and signals
        trend_dir = trend.get('trend_direction', 'Unknown').upper()
        trend_emoji = "📈" if trend_dir == 'BULLISH' else "📉" if trend_dir == 'BEARISH' else "➡️"
        
        action = signals.get('action', 'Unknown').upper()
        action_emoji = "🟢" if action == 'BUY' else "🔴" if action == 'SELL' else "🟡"
        
        print(f"\\n🎯 Analysis:")
        print(f"   Trend: {trend_dir} {trend_emoji} ({trend.get('confidence', 0):.1f}% confidence)")
        print(f"   Signal: {action} {action_emoji} ({signals.get('confidence', 0):.1f}% confidence)")
    
    def _display_fundamental_summary(self, analysis):
        """Display fundamental analysis summary"""
        
        sentiment_score = analysis.get('sentiment_score', 0)
        impact_score = analysis.get('impact_score', 0)
        overall_sentiment = analysis.get('overall_sentiment', 'neutral')
        articles_count = analysis.get('articles_analyzed', 0)
        high_impact = analysis.get('high_impact_events', 0)
        
        sentiment_emoji = "🟢" if overall_sentiment == 'bullish' else "🔴" if overall_sentiment == 'bearish' else "🟡"
        
        print(f"\\n📰 News Analysis Summary:")
        print(f"   Articles Analyzed: {articles_count}")
        print(f"   Overall Sentiment: {overall_sentiment.upper()} {sentiment_emoji}")
        print(f"   Sentiment Score: {sentiment_score:.2f}/100")
        print(f"   Impact Score: {impact_score:.2f}/100")
        print(f"   High Impact Events: {high_impact}")
        
        # Key events
        key_events = analysis.get('key_events', [])
        if key_events:
            print(f"\\n🚨 Key Market Events:")
            for i, event in enumerate(key_events[:3]):
                title = event.get('title', '')[:70]
                impact = event.get('impact', 'unknown')
                event_emoji = "🟢" if impact == 'bullish' else "🔴" if impact == 'bearish' else "🟡"
                print(f"   {i+1}. {title}... {event_emoji}")
        
        # Ratios
        positive_ratio = analysis.get('positive_ratio', 0)
        negative_ratio = analysis.get('negative_ratio', 0)
        
        print(f"\\n📊 Sentiment Breakdown:")
        print(f"   Positive News: {positive_ratio*100:.1f}%")
        print(f"   Negative News: {negative_ratio*100:.1f}%")
        print(f"   Neutral News: {(1-positive_ratio-negative_ratio)*100:.1f}%")
    
    def _display_combined_summary(self, analysis):
        """Display combined analysis summary"""
        
        combined_score = analysis.get('combined_score', 0)
        recommendation = analysis.get('recommendation', 'UNKNOWN')
        confidence_level = analysis.get('confidence_level', 'unknown')
        risk_level = analysis.get('risk_level', 'unknown')
        
        tech_score = analysis.get('technical_score', 0)
        fund_score = analysis.get('fundamental_score', 0)
        tech_weight = analysis.get('technical_weight', 0.6)
        fund_weight = analysis.get('fundamental_weight', 0.4)
        
        # Combined analysis header
        score_emoji = "🟢" if combined_score > 20 else "🟡" if combined_score > -20 else "🔴"
        confidence_emoji = "💪" if confidence_level == 'high' else "👍" if confidence_level == 'medium' else "👌"
        risk_emoji = "🔴" if risk_level == 'high' else "🟡" if risk_level == 'medium' else "🟢"
        
        print(f"\\n🎯 COMBINED ANALYSIS RESULT:")
        print(f"   Score: {combined_score:.1f}/100 {score_emoji}")
        print(f"   Recommendation: {recommendation} {confidence_emoji}")
        print(f"   Confidence: {confidence_level.upper()}")
        print(f"   Risk Level: {risk_level.upper()} {risk_emoji}")
        
        # Component breakdown
        tech_emoji = "🟢" if tech_score > 10 else "🟡" if tech_score > -10 else "🔴"
        fund_emoji = "🟢" if fund_score > 10 else "🟡" if fund_score > -10 else "🔴"
        
        print(f"\\n📊 Component Analysis:")
        print(f"   Technical Score: {tech_score:.1f} {tech_emoji} (Weight: {tech_weight*100:.0f}%)")
        print(f"   Fundamental Score: {fund_score:.1f} {fund_emoji} (Weight: {fund_weight*100:.0f}%)")
        
        # Market data from technical analysis
        tech_analysis = analysis.get('technical_analysis', {})
        market_data = tech_analysis.get('market_data', {})
        
        price = market_data.get('current_price', 0)
        change = market_data.get('change', 0)
        change_pct = market_data.get('change_percent', 0)
        
        direction_emoji = "🔴" if change < 0 else "🟢" if change > 0 else "⚫"
        print(f"\\n💰 Current NIFTY: ₹{price:,.2f} {direction_emoji} ({change:+.2f}, {change_pct:+.2f}%)")
        
        # Key insights
        insights = analysis.get('key_insights', [])
        if insights:
            print(f"\\n💡 Key Insights:")
            for insight in insights:
                print(f"   • {insight}")
        
        # Market regime
        regime = analysis.get('market_regime', 'Unknown')
        print(f"\\n🏛️  Market Regime: {regime}")
        
        # Risk factors
        risks = analysis.get('risk_factors', [])
        if risks:
            print(f"\\n⚠️  Risk Factors:")
            for risk in risks[:3]:
                print(f"   • {risk}")
        
        # Trading recommendation details
        tech_signals = tech_analysis.get('trading_signals', {})
        if tech_signals.get('action') in ['BUY', 'SELL']:
            entry_price = tech_signals.get('entry_price', 0)
            target_price = tech_signals.get('target_price', 0)
            stop_loss = tech_signals.get('stop_loss', 0)
            
            if entry_price > 0:
                print(f"\\n🎯 Trading Levels:")
                print(f"   Entry: ₹{entry_price:.2f}")
                print(f"   Target: ₹{target_price:.2f}")
                print(f"   Stop Loss: ₹{stop_loss:.2f}")
    
    async def interactive_demo(self):
        """Interactive demo menu"""
        
        while True:
            print(f"\\n🎮 Combined Analysis Demo - Choose Option:")
            print("1. Technical Analysis Only")
            print("2. Fundamental Analysis Only")
            print("3. Combined Analysis")
            print("4. Real-time Monitoring (3 min)")
            print("5. Quick All-in-One Demo")
            print("6. Exit")
            
            choice = input("\\nEnter your choice (1-6): ").strip()
            
            if choice == '1':
                await self.demo_technical_only()
            elif choice == '2':
                await self.demo_fundamental_only()
            elif choice == '3':
                await self.demo_combined_analysis()
            elif choice == '4':
                await self.demo_real_time_monitoring()
            elif choice == '5':
                await self.demo_technical_only()
                await asyncio.sleep(2)
                await self.demo_fundamental_only()
                await asyncio.sleep(2)
                await self.demo_combined_analysis()
            elif choice == '6':
                print("👋 Demo complete!")
                break
            else:
                print("❌ Invalid choice. Please try again.")

async def main():
    """Main demo function"""
    
    print("🇮🇳 NIFTY Combined Technical & Fundamental Analysis Demo")
    print("="*80)
    print("This demo combines:")
    print("📈 Real-time technical analysis (RSI, MACD, Support/Resistance)")
    print("📰 Fundamental news analysis (Sentiment, Market Impact)")
    print("🎯 Weighted scoring system (60% Technical + 40% Fundamental)")
    print("🤖 AI-powered insights using LangChain + Ollama")
    
    demo = CombinedAnalysisDemo()
    
    try:
        # Setup
        await demo.setup_agent()
        
        # Run interactive demo
        await demo.interactive_demo()
        
    except KeyboardInterrupt:
        print("\\n\\n👋 Demo interrupted by user. Goodbye!")
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())