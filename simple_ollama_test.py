"""
Simple Ollama test to verify connectivity and basic functionality
"""

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_simple_ollama():
    """Simple test of Ollama LLM manager"""
    try:
        from llm_manager import OllamaLLMManager
        
        print("🔄 Testing Ollama LLM Manager...")
        
        # Initialize manager
        manager = OllamaLLMManager(model_name="llama3.2:1b")
        
        print("✅ LLM Manager initialized")
        
        # Test simple text generation
        response = manager.generate_response("What is the capital of India?")
        print(f"📝 Response: {response[:100]}...")
        
        # Test sentiment analysis
        sentiment = manager.analyze_sentiment("RBI announces rate cut, markets expected to rally")
        print(f"📊 Sentiment: {sentiment}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_news_with_ollama():
    """Test news scraping with Ollama analysis"""
    try:
        from news_scraper import IndianMarketNewsScraper
        from llm_manager import OllamaLLMManager
        
        print("🔄 Testing News + Ollama...")
        
        # Get some news
        scraper = IndianMarketNewsScraper()
        news = scraper.get_market_news(max_articles=2)
        
        if not news:
            print("⚠️ No news found")
            return False
            
        print(f"📰 Found {len(news)} articles")
        
        # Analyze with Ollama
        manager = OllamaLLMManager(model_name="llama3.2:1b")
        
        for article in news[:1]:  # Test with just one article
            text = f"{article['title']} {article['summary']}"
            print(f"📝 Analyzing: {text[:100]}...")
            
            sentiment = manager.analyze_sentiment(text)
            print(f"📊 Sentiment: {sentiment.get('sentiment', 'N/A')}")
            
            prediction = manager.predict_market_impact(text, sentiment)
            print(f"📈 Prediction: {prediction.get('direction', 'N/A')}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    """Main test function"""
    
    print("🦙 Simple Ollama Test")
    print("=" * 40)
    
    tests = [
        ("Basic Ollama", test_simple_ollama),
        ("News + Ollama", test_news_with_ollama)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        try:
            result = test_func()
            results.append(result)
            print(f"{'✅ PASSED' if result else '❌ FAILED'}")
        except Exception as e:
            print(f"❌ FAILED: {e}")
            results.append(False)
    
    print(f"\n📋 Results: {sum(results)}/{len(results)} passed")

if __name__ == "__main__":
    main()