"""
Test script for Ollama-based market analysis agent
"""

import sys
import os
import logging

# Add current directory to path
sys.path.append(os.getcwd())

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def test_ollama_connection():
    """Test if Ollama is running and accessible"""
    print("🔍 Testing Ollama connection...")
    
    try:
        import requests
        
        # Test Ollama API
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        
        if response.status_code == 200:
            models = response.json()
            print(f"✅ Ollama is running!")
            print(f"📋 Available models: {[model['name'] for model in models.get('models', [])]}")
            return True
        else:
            print(f"❌ Ollama API returned status code: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama. Is it running?")
        print("💡 To start Ollama: ollama serve")
        return False
    except Exception as e:
        print(f"❌ Error connecting to Ollama: {e}")
        return False

def test_ollama_market_agent():
    """Test the Ollama-based market agent"""
    print("🤖 Testing Ollama Market Agent...")
    
    try:
        from market_agent import IndianMarketAgent
        from llm_manager import LLMProvider
        
        # Initialize agent
        agent = IndianMarketAgent(
            llm_provider=LLMProvider.OLLAMA,
            model_name="llama3.2:1b",  # Use the model we just pulled
            base_url="http://localhost:11434"
        )
        
        print("✅ Agent initialized successfully!")
        
        # Test with sample news
        sample_news = "RBI maintains repo rate at 6.5%, signals cautious approach"
        
        print("📊 Testing sentiment analysis...")
        sentiment = agent.llm_manager.analyze_sentiment(sample_news)
        
        print(f"✅ Sentiment Analysis:")
        print(f"   Sentiment: {sentiment.get('sentiment', 'N/A')}")
        print(f"   Confidence: {sentiment.get('confidence', 0):.3f}")
        
        print("\n📈 Testing market prediction...")
        prediction = agent.llm_manager.predict_market_impact(sample_news, sentiment)
        
        print(f"✅ Market Prediction:")
        print(f"   Direction: {prediction.get('direction', 'N/A')}")
        print(f"   Magnitude: {prediction.get('magnitude', 'N/A')}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing Ollama agent: {e}")
        return False

def test_full_ollama_analysis():
    """Test full analysis with Ollama"""
    print("🇮🇳 Testing Full Ollama Analysis...")
    
    try:
        from market_agent import IndianMarketAgent
        from llm_manager import LLMProvider
        
        agent = IndianMarketAgent(LLMProvider.OLLAMA)
        
        print("🔄 Running market analysis with Ollama (this may take several minutes)...")
        result = agent.analyze_market(hours_back=24)
        
        print(f"\n✅ Ollama Analysis Completed!")
        print(f"📊 Overall Sentiment: {result.overall_sentiment}")
        print(f"📈 Market Prediction: {result.overall_prediction}")
        print(f"🔍 Confidence Score: {result.confidence_score}")
        
        # Generate report
        report = agent.generate_report(result, save_to_file=True)
        print(f"\n📋 Report generated and saved!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in full Ollama analysis: {e}")
        return False

def main():
    """Main test function for Ollama"""
    
    print("🦙 Ollama Market Analysis Agent - Test")
    print("=" * 50)
    
    # Test Ollama connection first
    if not test_ollama_connection():
        print("\n⚠️ Ollama is not available. Please:")
        print("1. Install Ollama from https://ollama.ai")
        print("2. Start Ollama: ollama serve")
        print("3. Pull a model: ollama pull llama2")
        print("\nOr use the HuggingFace version: python hf_market_agent.py")
        return
    
    # Run tests
    tests = [
        ("Ollama Agent", test_ollama_market_agent),
        ("Full Ollama Analysis", test_full_ollama_analysis)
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
    print("📋 Ollama Test Results:")
    print(f"{'='*50}")
    
    for test_name, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{test_name:.<30} {status}")
    
    passed = sum(results.values())
    total = len(results)
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 Ollama agent is working perfectly!")
        print("🚀 The LangChain-based agent with local LLM is ready!")
    else:
        print(f"\n⚠️ Some tests failed.")
        print("💡 Consider using the HuggingFace version as an alternative.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        print("Please check your Ollama setup.")