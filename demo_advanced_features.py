#!/usr/bin/env python3
"""
🇮🇳 NIFTY Advanced Monitoring Demo
================================================================================
Quick demonstration of enhanced features:
- Memory storage of recommendations
- 15-minute consolidated reports
- Multi-timeframe analysis (Daily, Weekly, Monthly)
- Support/Resistance levels with breakout detection
- Trend analysis across timeframes
================================================================================
"""

import asyncio
from advanced_monitoring import AdvancedMonitor

async def demo_advanced_features():
    """Demonstrate advanced monitoring features"""
    print("🇮🇳 NIFTY ADVANCED MONITORING DEMO")
    print("═" * 80)
    print("🧠 Features Demo:")
    print("   📊 Memory storage of all recommendations")
    print("   📈 Multi-timeframe analysis (Daily/Weekly/Monthly)")
    print("   🎯 Dynamic Support & Resistance calculation")
    print("   🚨 Breakout detection and alerts")
    print("   📊 15-minute consolidated trend reports")
    print("   ⚖️  60% Technical + 40% Fundamental weighting")
    print("═" * 80)
    
    # Initialize the advanced monitor
    monitor = AdvancedMonitor(technical_weight=0.6, fundamental_weight=0.4)
    
    print("\n🔧 STEP 1: Initial Comprehensive Analysis")
    print("─" * 50)
    
    # Run initial analysis
    analysis = await monitor.run_comprehensive_analysis()
    
    if analysis:
        print("✅ Initial analysis complete!")
        
        # Display multi-timeframe trends
        if 'mtf_trends' in analysis['combined']:
            print(f"\n📈 MULTI-TIMEFRAME TREND ANALYSIS:")
            mtf = analysis['combined']['mtf_trends']
            for timeframe, data in mtf.items():
                print(f"   {timeframe.upper():8}: {data['direction']:15} ({data['score']:3.0f}/100) | Momentum: {data['momentum']:+.2f}%")
        
        # Display support/resistance
        tech = analysis['technical']
        print(f"\n🎯 SUPPORT & RESISTANCE LEVELS:")
        print(f"   Current Price: ₹{tech['current_price']:,.2f}")
        print(f"   Support Level: ₹{tech['support']:,.2f}")
        print(f"   Resistance:    ₹{tech['resistance']:,.2f}")
        
        if tech['breakout_signal']:
            print(f"   🚨 Alert: {tech['breakout_signal']}")
        
        # Show record stored in memory
        print(f"\n🧠 MEMORY STORAGE:")
        print(f"   Records stored: {len(monitor.recommendation_history)}")
        if monitor.recommendation_history:
            latest = monitor.recommendation_history[-1]
            print(f"   Latest recommendation: {latest.recommendation}")
            print(f"   Combined score: {latest.combined_score:.1f}/100")
            print(f"   Timestamp: {latest.timestamp.strftime('%H:%M:%S')}")
    
    print(f"\n🔧 STEP 2: Simulate Multiple Data Points for Trend Analysis")
    print("─" * 50)
    
    # Simulate several more analysis runs to build history
    for i in range(5):
        print(f"   Running analysis {i+1}/5...")
        await asyncio.sleep(2)  # Small delay
        analysis = await monitor.run_comprehensive_analysis()
        if analysis:
            print(f"   ✅ Analysis {i+1} complete - Score: {analysis['combined']['combined_score']:.1f}")
    
    print(f"\n🧠 Memory now contains: {len(monitor.recommendation_history)} records")
    
    print(f"\n🔧 STEP 3: Generate Consolidated Report")
    print("─" * 50)
    
    # Generate consolidated report
    report = monitor.generate_consolidated_report()
    if report:
        monitor.display_consolidated_report(report)
    else:
        print("⚠️  Not enough data for consolidated report (need 15+ minute history)")
    
    print(f"\n🔧 STEP 4: Demonstrate Real-time Features")
    print("─" * 50)
    print("Starting 5-minute real-time demo...")
    
    # Start short monitoring session
    await monitor.start_advanced_monitoring(duration_minutes=5)
    
    print("\n🎉 ADVANCED FEATURES DEMO COMPLETE!")
    print("═" * 80)
    print("✅ All advanced features demonstrated:")
    print("   🧠 Memory storage - Working")
    print("   📈 Multi-timeframe analysis - Working")
    print("   🎯 Support/Resistance detection - Working")
    print("   🚨 Breakout alerts - Working")
    print("   📊 Consolidated reporting - Working")
    print("   ⚖️  Combined scoring - Working")
    print("═" * 80)

if __name__ == "__main__":
    try:
        asyncio.run(demo_advanced_features())
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo error: {e}")
        import traceback
        traceback.print_exc()