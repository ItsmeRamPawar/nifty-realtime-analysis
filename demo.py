"""
Quick demo script to test the Indian Market Analysis Agent
"""

import sys
import os
import logging
from datetime import datetime

# Add current directory to path
sys.path.append(os.getcwd())

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def test_news_scraper():
    """Test the news scraping functionality"""
    print("🔍 Testing News Scraper...")
    
    try:
        from news_scraper import IndianMarketNewsScraper
        
        scraper = IndianMarketNewsScraper()
        news = scraper.get_market_news(max_articles=5)
        
        print(f"✅ Successfully fetched {len(news)} news articles")
        
        if news:
            print("\n📰 Sample Articles:")
            for i, article in enumerate(news[:3], 1):
                print(f"{i}. {article['title']}")
                print(f"   Source: {article['source']}")
                print(f"   Summary: {article['summary'][:100]}...")
                print()
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing news scraper: {e}")
        return False

def test_huggingface_analysis():
    """Test HuggingFace-based analysis"""
    print("🤖 Testing HuggingFace Analysis...")
    
    try:
        from hf_market_agent import HuggingFaceMarketAnalyzer
        
        analyzer = HuggingFaceMarketAnalyzer()
        
        # Test with sample news
        sample_news = "RBI announces repo rate hike of 0.25% to control inflation"
        
        print("📊 Analyzing sample news...")
        sentiment = analyzer.analyze_sentiment(sample_news)
        
        print(f"✅ Sentiment Analysis Result:")
        print(f"   Sentiment: {sentiment.get('sentiment', 'N/A')}")
        print(f"   Confidence: {sentiment.get('confidence', 0):.3f}")
        print(f"   Urgency: {sentiment.get('urgency', 'N/A')}")
        
        # Test market prediction
        prediction = analyzer.predict_market_impact(sample_news, sentiment)
        
        print(f"\n📈 Market Prediction Result:")
        print(f"   Direction: {prediction.get('direction', 'N/A')}")
        print(f"   Magnitude: {prediction.get('magnitude', 'N/A')}")
        print(f"   Time Horizon: {prediction.get('time_horizon', 'N/A')}")
        print(f"   Confidence: {prediction.get('confidence', 0):.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing HuggingFace analysis: {e}")
        return False

def test_full_analysis():
    """Test full market analysis"""
    print("🇮🇳 Testing Full Market Analysis...")
    
    try:
        from hf_market_agent import HuggingFaceMarketAnalyzer
        
        analyzer = HuggingFaceMarketAnalyzer()
        
        print("🔄 Running market analysis (this may take a few minutes)...")
        result = analyzer.analyze_market(hours_back=24)
        
        summary = result.get('summary', {})
        
        print(f"\n✅ Analysis Completed!")
        print(f"📊 Results:")
        print(f"   Overall Sentiment: {summary.get('overall_sentiment', 'N/A')}")
        print(f"   Market Direction: {summary.get('overall_direction', 'N/A')}")
        print(f"   Confidence Score: {summary.get('confidence_score', 0)}")
        print(f"   Articles Analyzed: {summary.get('articles_analyzed', 0)}")
        
        # Show key events
        key_events = result.get('key_events', [])
        if key_events:
            print(f"\n🔑 Key Events:")
            for event in key_events[:3]:
                print(f"   • {event}")
        
        # Show recommendations
        recommendations = result.get('recommendations', [])
        if recommendations:
            print(f"\n💡 Recommendations:")
            for rec in recommendations[:3]:
                print(f"   • {rec}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in full analysis: {e}")
        return False

def main():
    """Main demo function"""
    
    print("🇮🇳 Indian Market Analysis Agent - Demo")
    print("=" * 50)
    
    # Test components step by step
    tests = [
        ("News Scraper", test_news_scraper),
        ("HuggingFace Analysis", test_huggingface_analysis),
        ("Full Analysis", test_full_analysis)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        
        try:
            success = test_func()
            results[test_name] = success
        except KeyboardInterrupt:
            print(f"\n⚠️ Test '{test_name}' interrupted by user")
            results[test_name] = False
            break
        except Exception as e:
            print(f"❌ Unexpected error in '{test_name}': {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*50}")
    print("📋 Demo Results Summary:")
    print(f"{'='*50}")
    
    for test_name, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{test_name:.<30} {status}")
    
    passed = sum(results.values())
    total = len(results)
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The agent is working correctly.")
        print("\nNext steps:")
        print("1. Run 'python hf_market_agent.py' for full analysis")
        print("2. Or run 'python market_agent.py' if you have Ollama setup")
        print("3. Check the generated report files")
    else:
        print(f"\n⚠️ Some tests failed. Check the error messages above.")
        print("\nTroubleshooting:")
        print("1. Ensure internet connection for HuggingFace models")
        print("2. Install missing packages: pip install -r requirements.txt")
        print("3. Check if news sources are accessible")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        print("Please check your setup and try again.")