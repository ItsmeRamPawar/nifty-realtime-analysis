#!/usr/bin/env python3
"""
Final Demo: Continuous Combined Technical (60%) + Fundamental (40%) NIFTY Analysis
Runs every 2 minutes, tracks 15-minute trends, provides confidence-based recommendations
"""

import asyncio
import logging
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List, Any
import time

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TrendTracker:
    """Track trends over multiple timeframes for confidence scoring"""
    
    def __init__(self):
        self.analysis_history = deque(maxlen=50)  # Store last 50 analysis (25 minutes worth)
        self.recommendations = deque(maxlen=20)   # Store last 20 recommendations
        
    def add_analysis(self, analysis: Dict[str, Any]):
        """Add new analysis to history"""
        analysis['timestamp'] = datetime.now()
        self.analysis_history.append(analysis)
        
    def get_15min_trend(self) -> Dict[str, Any]:
        """Analyze trend over last 15 minutes"""
        if len(self.analysis_history) < 3:
            return {"trend": "INSUFFICIENT_DATA", "confidence": 0.0}
            
        # Get last 15 minutes of data
        cutoff_time = datetime.now() - timedelta(minutes=15)
        recent_analyses = [a for a in self.analysis_history if a['timestamp'] > cutoff_time]
        
        if len(recent_analyses) < 3:
            return {"trend": "INSUFFICIENT_DATA", "confidence": 0.0}
            
        # Analyze trend consistency
        scores = [a.get('combined_score', 50) for a in recent_analyses]
        directions = [a.get('recommendation', 'HOLD') for a in recent_analyses]
        
        # Calculate trend strength
        score_trend = "BULLISH" if scores[-1] > scores[0] else "BEARISH"
        direction_consistency = len(set(directions)) == 1  # All same direction
        
        # Calculate confidence based on consistency and strength
        score_change = abs(scores[-1] - scores[0])
        confidence = min(0.9, (score_change / 30.0) * 0.6 + (0.4 if direction_consistency else 0.1))
        
        return {
            "trend": score_trend,
            "confidence": confidence,
            "consistency": direction_consistency,
            "score_change": score_change,
            "recent_scores": scores[-5:],  # Last 5 scores
            "analysis_count": len(recent_analyses)
        }
        
    def get_confidence_recommendation(self, current_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Get recommendation with confidence based on trend analysis"""
        trend_data = self.get_15min_trend()
        current_score = current_analysis.get('combined_score', 50)
        
        # Base confidence from current analysis
        base_confidence = current_analysis.get('confidence', 0.5)
        
        # Adjust confidence based on trend consistency
        trend_confidence = trend_data.get('confidence', 0.0)
        
        # Combined confidence
        final_confidence = (base_confidence * 0.6) + (trend_confidence * 0.4)
        
        # Determine action based on score and confidence
        if final_confidence > 0.7 and current_score > 70:
            action = "STRONG_BUY"
        elif final_confidence > 0.7 and current_score < 30:
            action = "STRONG_SELL"
        elif final_confidence > 0.5 and current_score > 60:
            action = "BUY"
        elif final_confidence > 0.5 and current_score < 40:
            action = "SELL"
        else:
            action = "HOLD"
            
        return {
            "action": action,
            "confidence": final_confidence,
            "trend_data": trend_data,
            "current_score": current_score,
            "should_trade": final_confidence > 0.6 and action in ["STRONG_BUY", "STRONG_SELL", "BUY", "SELL"]
        }

async def continuous_market_monitoring():
    """Continuous monitoring with trend tracking and confidence-based recommendations"""
    
    print("🇮🇳 NIFTY CONTINUOUS MONITORING SYSTEM")
    print("=" * 80)
    print("🎯 System: 60% Technical + 40% Fundamental Analysis")
    print("⏰ Refresh: Every 2 minutes")
    print("📊 Trend Analysis: Last 15 minutes")
    print("🎯 Smart Recommendations: Confidence-based trading signals")
    print("=" * 80)
    
    # Initialize system
    print("\n🔧 Initializing Continuous Monitoring System...")
    
    try:
        from llm_manager import LLMManagerFactory, LLMProvider
        from news_scraper import IndianMarketNewsScraper
        from realtime_nifty_clean import RealTimeNiftyAgent
        
        llm_manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
        agent = RealTimeNiftyAgent(llm_manager)
        news_scraper = IndianMarketNewsScraper()
        trend_tracker = TrendTracker()
        
        print("✅ System initialized successfully!")
        print("🚀 Starting continuous monitoring...")
        print("=" * 80)
        
        cycle_count = 0
        last_news_fetch = None
        news_data = []
        
        while True:
            cycle_count += 1
            current_time = datetime.now()
            
            print(f"\n🔄 CYCLE {cycle_count} - {current_time.strftime('%H:%M:%S')}")
            print("-" * 60)
            
            try:
                # Step 1: Technical Analysis (every cycle)
                print("📈 Getting Technical Analysis...")
                tech_analysis = agent.get_current_analysis()
                
                if 'error' in tech_analysis:
                    print(f"❌ Technical analysis failed: {tech_analysis['error']}")
                    continue
                    
                market_data = tech_analysis['market_data']
                indicators = tech_analysis['technical_indicators']
                trend = tech_analysis['trend_analysis']
                
                # Display current market data
                print(f"💰 NIFTY 50: ₹{market_data['current_price']:,.2f}")
                print(f"📊 Change: {market_data['price_change']:+.2f} ({market_data['price_change_percent']:+.2f}%)")
                print(f"📈 RSI: {indicators.get('rsi', 0):.1f} | Support: ₹{indicators.get('support', 0):,.2f} | Resistance: ₹{indicators.get('resistance', 0):,.2f}")
                
                # Step 2: Fundamental Analysis (every 5 minutes or first run)
                should_fetch_news = (last_news_fetch is None or 
                                   (current_time - last_news_fetch).total_seconds() > 300)
                
                if should_fetch_news:
                    print("📰 Fetching Fresh News...")
                    try:
                        news_data = news_scraper.get_latest_news(max_articles=5, max_age_hours=6)
                        last_news_fetch = current_time
                        print(f"✅ Found {len(news_data)} articles")
                    except Exception as e:
                        print(f"⚠️  News fetch failed: {e}")
                        news_data = []
                else:
                    print(f"📰 Using cached news ({len(news_data)} articles)")
                
                # Analyze news sentiment
                if news_data:
                    print("🎭 Analyzing sentiment...")
                    fundamental_analysis = await agent.analyze_news_sentiment(news_data)
                else:
                    fundamental_analysis = {
                        'overall_sentiment': 'NEUTRAL',
                        'sentiment_score': 50.0,
                        'confidence': 0.3
                    }
                
                # Step 3: Combined Analysis
                tech_score = trend.get('score', 50)
                fundamental_score = fundamental_analysis.get('sentiment_score', 50)
                combined_score = tech_score * 0.6 + fundamental_score * 0.4
                
                # Create current analysis record
                current_analysis = {
                    'combined_score': combined_score,
                    'tech_score': tech_score,
                    'fundamental_score': fundamental_score,
                    'price': market_data['current_price'],
                    'recommendation': 'BUY' if combined_score > 60 else 'SELL' if combined_score < 40 else 'HOLD',
                    'confidence': (tech_analysis.get('confidence', 0.5) + fundamental_analysis.get('confidence', 0.5)) / 2
                }
                
                # Add to trend tracker
                trend_tracker.add_analysis(current_analysis)
                
                # Get confidence-based recommendation
                smart_recommendation = trend_tracker.get_confidence_recommendation(current_analysis)
                
                # Display results
                print("\n🎯 ANALYSIS RESULTS:")
                print(f"   Combined Score: {combined_score:.1f}/100")
                print(f"   Technical: {tech_score:.1f}/100 (60%)")
                print(f"   Fundamental: {fundamental_score:.1f}/100 (40%)")
                
                print(f"\n📊 TREND ANALYSIS (15-min window):")
                trend_data = smart_recommendation['trend_data']
                print(f"   Data Points: {trend_data.get('analysis_count', 0)}")
                print(f"   Trend: {trend_data.get('trend', 'UNKNOWN')}")
                print(f"   Consistency: {'YES' if trend_data.get('consistency', False) else 'NO'}")
                print(f"   Score Change: {trend_data.get('score_change', 0):.1f}")
                
                print(f"\n🎯 SMART RECOMMENDATION:")
                action = smart_recommendation['action']
                confidence = smart_recommendation['confidence']
                should_trade = smart_recommendation['should_trade']
                
                # Color coding for recommendations
                if action in ['STRONG_BUY', 'BUY']:
                    emoji = '🟢'
                elif action in ['STRONG_SELL', 'SELL']:
                    emoji = '🔴'
                else:
                    emoji = '🟡'
                    
                print(f"   Action: {action} {emoji}")
                print(f"   Confidence: {confidence:.1%}")
                print(f"   Trade Signal: {'🚀 YES' if should_trade else '⏸️  WAIT'}")
                
                if should_trade:
                    print(f"\n💡 TRADING SUGGESTION:")
                    if action in ['STRONG_BUY', 'BUY']:
                        print(f"   📈 Consider BUYING near ₹{market_data['current_price']:,.2f}")
                        print(f"   🎯 Target: ₹{market_data['current_price'] * 1.02:,.2f}")
                        print(f"   🛡️  Stop Loss: ₹{market_data['current_price'] * 0.98:,.2f}")
                    elif action in ['STRONG_SELL', 'SELL']:
                        print(f"   📉 Consider SELLING near ₹{market_data['current_price']:,.2f}")
                        print(f"   🎯 Target: ₹{market_data['current_price'] * 0.98:,.2f}")
                        print(f"   🛡️  Stop Loss: ₹{market_data['current_price'] * 1.02:,.2f}")
                
                print(f"\n⏳ Next update in 2 minutes...")
                
            except Exception as e:
                logger.error(f"Cycle {cycle_count} failed: {e}")
                print(f"❌ Cycle failed: {e}")
            
            # Wait for 2 minutes before next cycle
            await asyncio.sleep(120)  # 2 minutes
            
    except KeyboardInterrupt:
        print("\n\n🛑 Monitoring stopped by user")
    except Exception as e:
        logger.error(f"System failed: {e}")
        print(f"❌ System failed: {e}")

if __name__ == "__main__":
    print("🚀 Starting NIFTY Continuous Monitoring...")
    print("Press Ctrl+C to stop")
    asyncio.run(continuous_market_monitoring())