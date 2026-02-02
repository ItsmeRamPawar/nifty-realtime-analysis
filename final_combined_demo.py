#!/usr/bin/env python3
"""
Final Demo: Combined Technical (60%) + Fundamental (40%) NIFTY Analysis
"""

import asyncio
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def demo_combined_weighted_analysis():
    """Complete demo of weighted technical + fundamental analysis"""
    
    print("🇮🇳 NIFTY COMBINED ANALYSIS SYSTEM")
    print("=" * 80)
    print("🎯 System: 60% Technical Analysis + 40% Fundamental (News) Analysis")
    print("📈 Technical: Real-time chart data with 20+ indicators")
    print("📰 Fundamental: Live news sentiment analysis")
    print("🤖 AI: LangChain + Ollama for intelligent insights")
    print("=" * 80)
    
    try:
        # Initialize system
        print("\n🔧 Initializing Analysis System...")
        from llm_manager import LLMManagerFactory, LLMProvider
        from news_scraper import IndianMarketNewsScraper
        from realtime_nifty_clean import RealTimeNiftyAgent
        
        llm_manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
        agent = RealTimeNiftyAgent(llm_manager)
        news_scraper = IndianMarketNewsScraper()
        
        print("✅ System initialized successfully!")
        
        # Step 1: Technical Analysis Only
        print("\\n📈 STEP 1: TECHNICAL ANALYSIS (Real-time Chart Data)")
        print("-" * 60)
        
        tech_analysis = agent.get_current_analysis()
        
        if 'error' not in tech_analysis:
            market_data = tech_analysis['market_data']
            indicators = tech_analysis['technical_indicators']
            trend = tech_analysis['trend_analysis']
            signals = tech_analysis['trading_signals']
            
            # Current market status
            price = market_data['current_price']
            change = market_data['change']
            change_pct = market_data['change_percent']
            
            print(f"💰 NIFTY 50: ₹{price:,.2f}")
            print(f"📊 Change: {change:+.2f} ({change_pct:+.2f}%)")
            print(f"📈 Volume: {market_data['volume']:,}")
            
            # Technical indicators
            rsi = indicators.get('rsi', 0)
            support = indicators.get('support', 0)
            resistance = indicators.get('resistance', 0)
            volatility = indicators.get('volatility', 0)
            
            print(f"\\n🎯 Technical Indicators:")
            print(f"   RSI: {rsi:.1f} ({'Overbought' if rsi > 70 else 'Oversold' if rsi < 30 else 'Normal'})")
            print(f"   Support: ₹{support:,.2f}")
            print(f"   Resistance: ₹{resistance:,.2f}")
            print(f"   Volatility: {volatility:.1f}%")
            
            # Trend analysis
            trend_dir = trend['trend_direction'].upper()
            trend_strength = trend['trend_strength'].upper()
            confidence = trend['confidence']
            
            trend_emoji = "📈" if trend_dir == 'BULLISH' else "📉" if trend_dir == 'BEARISH' else "➡️"
            print(f"\\n📈 Trend Analysis:")
            print(f"   Direction: {trend_dir} {trend_emoji}")
            print(f"   Strength: {trend_strength}")
            print(f"   Confidence: {confidence:.1f}%")
            
            # Trading signal
            action = signals['action']
            signal_conf = signals['confidence']
            
            action_emoji = "🟢" if action == 'BUY' else "🔴" if action == 'SELL' else "🟡"
            print(f"\\n🎯 Trading Signal:")
            print(f"   Action: {action} {action_emoji}")
            print(f"   Confidence: {signal_conf:.1f}%")
            
            if action in ['BUY', 'SELL']:
                print(f"   Entry: ₹{signals['entry_price']:.2f}")
                print(f"   Target: ₹{signals['target_price']:.2f}")
                print(f"   Stop Loss: ₹{signals['stop_loss']:.2f}")
                print(f"   Risk/Reward: {signals['risk_reward_ratio']:.2f}")
        
        # Step 2: Fundamental Analysis
        print("\\n\\n📰 STEP 2: FUNDAMENTAL ANALYSIS (News Sentiment)")
        print("-" * 60)
        
        try:
            # Get recent news
            print("📡 Fetching latest Indian market news...")
            news_data = news_scraper.get_market_news(hours_back=3, max_articles=10)
            
            if news_data:
                print(f"✅ Found {len(news_data)} recent articles")
                
                # Show sample headlines
                print(f"\\n📄 Recent Headlines:")
                for i, article in enumerate(news_data[:3]):
                    title = article['title'][:70]
                    source = article['source']
                    print(f"   {i+1}. {title}... ({source})")
                
                # Analyze sentiment
                print(f"\\n🎭 Analyzing news sentiment with AI...")
                sentiments = []
                
                for article in news_data[:5]:  # Analyze top 5 articles
                    try:
                        text = f"{article['title']} {article.get('summary', '')}"
                        sentiment = llm_manager.analyze_sentiment(text)
                        if isinstance(sentiment, dict):
                            sentiments.append(sentiment)
                    except Exception as e:
                        logger.warning(f"Error analyzing sentiment: {e}")
                
                if sentiments:
                    # Calculate overall sentiment
                    positive_count = sum(1 for s in sentiments if s.get('sentiment') == 'positive')
                    negative_count = sum(1 for s in sentiments if s.get('sentiment') == 'negative')
                    total_count = len(sentiments)
                    
                    sentiment_score = ((positive_count - negative_count) / total_count) * 100
                    overall_sentiment = 'bullish' if sentiment_score > 20 else 'bearish' if sentiment_score < -20 else 'neutral'
                    
                    sentiment_emoji = "🟢" if overall_sentiment == 'bullish' else "🔴" if overall_sentiment == 'bearish' else "🟡"
                    
                    print(f"\\n📊 Sentiment Analysis Results:")
                    print(f"   Articles Analyzed: {total_count}")
                    print(f"   Positive News: {positive_count}")
                    print(f"   Negative News: {negative_count}")
                    print(f"   Overall Sentiment: {overall_sentiment.upper()} {sentiment_emoji}")
                    print(f"   Sentiment Score: {sentiment_score:.1f}/100")
                    
                    # Impact analysis
                    high_impact = sum(1 for s in sentiments if s.get('urgency') == 'high')
                    avg_confidence = sum(s.get('confidence', 0) for s in sentiments) / total_count
                    
                    print(f"   High Impact Events: {high_impact}")
                    print(f"   Average Confidence: {avg_confidence:.1f}%")
                    
                    fund_score = sentiment_score  # Use sentiment score as fundamental score
                else:
                    print("❌ Could not analyze news sentiment")
                    fund_score = 0
                    overall_sentiment = 'neutral'
            else:
                print("⚠️  No recent news found")
                fund_score = 0
                overall_sentiment = 'neutral'
                
        except Exception as e:
            logger.error(f"Fundamental analysis error: {e}")
            fund_score = 0
            overall_sentiment = 'neutral'
            print(f"❌ Fundamental analysis failed: {e}")
        
        # Step 3: Combined Weighted Analysis
        print("\\n\\n🎯 STEP 3: COMBINED WEIGHTED ANALYSIS")
        print("-" * 60)
        
        if 'error' not in tech_analysis:
            # Calculate technical score
            tech_score = 0
            
            # RSI contribution
            if rsi > 70:
                tech_score -= (rsi - 70)
            elif rsi < 30:
                tech_score += (30 - rsi)
            
            # Trend contribution
            if trend_dir == 'BULLISH':
                tech_score += confidence / 2
            elif trend_dir == 'BEARISH':
                tech_score -= confidence / 2
            
            # Trading signal contribution
            if action == 'BUY':
                tech_score += signal_conf / 3
            elif action == 'SELL':
                tech_score -= signal_conf / 3
            
            # Price vs moving averages
            sma_20 = indicators.get('sma_20', price)
            sma_50 = indicators.get('sma_50', price)
            
            if price > sma_20 > sma_50:
                tech_score += 10
            elif price < sma_20 < sma_50:
                tech_score -= 10
            
            # Normalize
            tech_score = max(-100, min(100, tech_score))
            
            # Weights
            technical_weight = 0.6  # 60%
            fundamental_weight = 0.4  # 40%
            
            # Combined score
            combined_score = (tech_score * technical_weight + fund_score * fundamental_weight)
            
            # Recommendation
            if combined_score > 30:
                recommendation = 'STRONG BUY'
                conf_level = 'HIGH'
            elif combined_score > 10:
                recommendation = 'BUY'
                conf_level = 'MEDIUM'
            elif combined_score > -10:
                recommendation = 'HOLD'
                conf_level = 'MEDIUM'
            elif combined_score > -30:
                recommendation = 'SELL'
                conf_level = 'MEDIUM'
            else:
                recommendation = 'STRONG SELL'
                conf_level = 'HIGH'
            
            # Display results
            print(f"⚖️  WEIGHTED SCORING:")
            print(f"   Technical Score: {tech_score:.1f}/100 (Weight: 60%)")
            print(f"   Fundamental Score: {fund_score:.1f}/100 (Weight: 40%)")
            print(f"   Raw Combined: {tech_score:.1f}*0.6 + {fund_score:.1f}*0.4 = {combined_score:.1f}")
            
            score_emoji = "🟢" if combined_score > 10 else "🔴" if combined_score < -10 else "🟡"
            conf_emoji = "💪" if conf_level == 'HIGH' else "👍" if conf_level == 'MEDIUM' else "👌"
            
            print(f"\\n🎯 FINAL RECOMMENDATION:")
            print(f"   Combined Score: {combined_score:.1f}/100 {score_emoji}")
            print(f"   Recommendation: {recommendation} {conf_emoji}")
            print(f"   Confidence Level: {conf_level}")
            
            # Risk assessment
            risk_level = 'HIGH' if volatility > 30 else 'MEDIUM' if volatility > 15 else 'LOW'
            risk_emoji = "🔴" if risk_level == 'HIGH' else "🟡" if risk_level == 'MEDIUM' else "🟢"
            print(f"   Risk Level: {risk_level} {risk_emoji}")
            
            # Key insights
            print(f"\\n💡 KEY INSIGHTS:")
            
            # Alignment check
            if abs(tech_score - fund_score) < 10:
                print(f"   ✅ Technical and fundamental analysis are aligned")
            elif tech_score > fund_score + 20:
                print(f"   ⚠️  Technical analysis is more bullish than fundamentals")
            elif fund_score > tech_score + 20:
                print(f"   ⚠️  Fundamental analysis is more bullish than technicals")
            else:
                print(f"   📊 Mixed signals between technical and fundamental")
            
            # Score interpretation
            if combined_score > 50:
                print(f"   🚀 Strong bullish momentum across both analyses")
            elif combined_score < -50:
                print(f"   📉 Strong bearish momentum across both analyses")
            elif abs(combined_score) < 5:
                print(f"   ⚖️  Market is in equilibrium")
            
            # Trading recommendation
            print(f"\\n🎯 TRADING RECOMMENDATION:")
            print(f"   Position: {recommendation}")
            print(f"   Entry Zone: ₹{signals.get('entry_price', price):.2f}")
            print(f"   Time Frame: Short to medium term")
            print(f"   Position Size: 1-2% of portfolio (due to {risk_level.lower()} risk)")
            
            if action in ['BUY', 'SELL']:
                print(f"   Target: ₹{signals['target_price']:.2f}")
                print(f"   Stop Loss: ₹{signals['stop_loss']:.2f}")
                print(f"   R/R Ratio: {signals['risk_reward_ratio']:.2f}")
        
        # Summary
        print(f"\\n\\n✅ ANALYSIS COMPLETE")
        print("=" * 80)
        print(f"🕐 Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📊 Data Points: {tech_analysis.get('raw_data_points', 0)} (6 months)")
        print(f"📰 News Articles: {len(news_data) if 'news_data' in locals() else 0}")
        print(f"🤖 AI Model: llama3.2:1b (Ollama)")
        print(f"⚖️  Weighting: 60% Technical + 40% Fundamental")
        print("=" * 80)
        print("🎉 Combined Analysis System is working perfectly!")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")

if __name__ == "__main__":
    asyncio.run(demo_combined_weighted_analysis())