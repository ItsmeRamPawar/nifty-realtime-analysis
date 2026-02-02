#!/usr/bin/env python3
"""
Simple test script for real-time NIFTY analysis
"""

import asyncio
import logging
import json
from datetime import datetime

from realtime_nifty_agent import RealTimeNiftyAgent
from llm_manager import LLMManagerFactory, LLMProvider

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_realtime_nifty():
    """Test the real-time NIFTY analysis"""
    
    print("🇮🇳 Real-time NIFTY Analysis Test")
    print("=" * 50)
    
    try:
        # Initialize LLM manager
        print("🤖 Initializing Ollama LLM...")
        llm_manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
        
        # Initialize NIFTY agent
        print("📈 Initializing NIFTY agent...")
        nifty_agent = RealTimeNiftyAgent(llm_manager=llm_manager)
        
        # Get current analysis
        print("\n📊 Fetching current NIFTY analysis...")
        analysis = nifty_agent.get_current_analysis()
        
        if 'error' in analysis:
            print(f"❌ Error: {analysis['error']}")
            return
        
        # Display results
        print_analysis_results(analysis)
        
        # Test real-time monitoring for 1 minute
        print(f"\n🔄 Starting 1-minute real-time monitoring...")
        print("   Updates every 15 seconds:")
        
        await nifty_agent.start_monitoring(
            interval_seconds=15,
            duration_minutes=1
        )
        
        print("✅ Test completed successfully!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        print(f"❌ Test failed: {e}")

def print_analysis_results(analysis):
    """Print analysis results in a formatted way"""
    
    market_data = analysis.get('market_data', {})
    indicators = analysis.get('technical_indicators', {})
    trend = analysis.get('trend_analysis', {})
    signals = analysis.get('trading_signals', {})
    
    print(f"\n📈 NIFTY Analysis Results ({analysis.get('timestamp', 'Unknown time')}):")
    print("-" * 50)
    
    # Current price and change
    current_price = market_data.get('current_price')
    change = market_data.get('change')
    change_percent = market_data.get('change_percent')
    
    if current_price:
        direction_emoji = "🔴" if change < 0 else "🟢" if change > 0 else "⚫"
        print(f"Price: ₹{current_price:,.2f} {direction_emoji}")
        print(f"Change: {change:+.2f} ({change_percent:+.2f}%)")
    
    # Technical indicators
    print(f"\n📊 Technical Indicators:")
    if indicators.get('rsi'):
        rsi = indicators['rsi']
        rsi_status = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Normal"
        print(f"   RSI: {rsi:.1f} ({rsi_status})")
    
    if indicators.get('support') and indicators.get('resistance'):
        print(f"   Support: ₹{indicators['support']:,.2f}")
        print(f"   Resistance: ₹{indicators['resistance']:,.2f}")
    
    # Trend analysis
    print(f"\n📈 Trend Analysis:")
    trend_dir = trend.get('trend_direction', 'Unknown').upper()
    trend_emoji = "📈" if trend_dir == "BULLISH" else "📉" if trend_dir == "BEARISH" else "➡️"
    print(f"   Direction: {trend_dir} {trend_emoji}")
    print(f"   Strength: {trend.get('trend_strength', 'Unknown')}")
    print(f"   Confidence: {trend.get('confidence', 0):.1f}%")
    
    # Trading signals
    print(f"\n🎯 Trading Signals:")
    action = signals.get('action', 'Unknown').upper()
    action_emoji = "🟢" if action == "BUY" else "🔴" if action == "SELL" else "⚫"
    print(f"   Action: {action} {action_emoji}")
    print(f"   Confidence: {signals.get('confidence', 0):.1f}%")
    
    if signals.get('risk_reward_ratio'):
        print(f"   Risk/Reward: {signals['risk_reward_ratio']:.2f}")
    
    # Key signals
    if trend.get('signals'):
        print(f"\n🔍 Key Technical Signals:")
        for signal in trend['signals'][:3]:
            print(f"   • {signal}")
    
    # LLM insights
    if 'llm_insights' in analysis and 'error' not in analysis['llm_insights']:
        insights = analysis['llm_insights']
        print(f"\n🤖 AI Analysis:")
        
        if insights.get('market_summary'):
            print(f"   Summary: {insights['market_summary']}")
        
        if insights.get('short_term_outlook'):
            print(f"   Outlook: {insights['short_term_outlook']}")
        
        if insights.get('confidence_score'):
            print(f"   AI Confidence: {insights['confidence_score']:.1f}%")

if __name__ == "__main__":
    asyncio.run(test_realtime_nifty())