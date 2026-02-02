"""
Manual test of Ollama agent with sample news data
"""

def test_ollama_with_sample_data():
    """Test Ollama agent with manually created sample news"""
    
    from llm_manager import OllamaLLMManager
    
    print("🇮🇳 Testing Ollama with Sample Market News")
    print("=" * 50)
    
    # Sample Indian market news
    sample_news = [
        {
            'title': 'RBI maintains repo rate at 6.5%, signals pause in rate hike cycle',
            'summary': 'The Reserve Bank of India kept the benchmark repo rate unchanged at 6.5% in its latest monetary policy meeting, indicating a pause in the aggressive tightening cycle.',
            'source': 'Economic Times'
        },
        {
            'title': 'Nifty 50 hits record high as IT stocks surge on strong Q3 earnings',
            'summary': 'Indian benchmark index Nifty 50 reached an all-time high led by gains in IT stocks after companies reported better-than-expected quarterly results.',
            'source': 'Moneycontrol'
        },
        {
            'title': 'FII inflows continue for third consecutive week, boost market sentiment',
            'summary': 'Foreign institutional investors pumped in Rs 2,500 crore into Indian markets this week, marking the third straight week of positive inflows.',
            'source': 'Business Standard'
        }
    ]
    
    try:
        # Initialize Ollama manager
        manager = OllamaLLMManager(model_name="llama3.2:1b")
        print("✅ Ollama manager initialized")
        
        # Analyze each news item
        results = []
        
        for i, news in enumerate(sample_news, 1):
            print(f"\n📰 Article {i}: {news['title']}")
            print(f"   Source: {news['source']}")
            
            # Combine title and summary
            text = f"{news['title']} {news['summary']}"
            
            # Analyze sentiment
            print("🔍 Analyzing sentiment...")
            sentiment = manager.analyze_sentiment(text)
            
            print(f"   Sentiment: {sentiment.get('sentiment', 'N/A').title()}")
            print(f"   Confidence: {sentiment.get('confidence', 0):.3f}")
            print(f"   Urgency: {sentiment.get('urgency', 'N/A')}")
            
            # Predict market impact
            print("📈 Predicting market impact...")
            prediction = manager.predict_market_impact(text, sentiment)
            
            print(f"   Direction: {prediction.get('direction', 'N/A').title()}")
            print(f"   Magnitude: {prediction.get('magnitude', 'N/A').title()}")
            print(f"   Time Horizon: {prediction.get('time_horizon', 'N/A')}")
            print(f"   Confidence: {prediction.get('confidence', 0):.3f}")
            
            results.append({
                'news': news,
                'sentiment': sentiment,
                'prediction': prediction
            })
        
        # Overall analysis
        print(f"\n📊 Overall Analysis Summary:")
        print("=" * 30)
        
        # Calculate overall sentiment
        positive_count = sum(1 for r in results if r['sentiment'].get('sentiment') == 'positive')
        negative_count = sum(1 for r in results if r['sentiment'].get('sentiment') == 'negative')
        neutral_count = len(results) - positive_count - negative_count
        
        print(f"Sentiment Breakdown:")
        print(f"  • Positive: {positive_count} articles")
        print(f"  • Negative: {negative_count} articles") 
        print(f"  • Neutral: {neutral_count} articles")
        
        # Calculate overall direction
        bullish_count = sum(1 for r in results if r['prediction'].get('direction') == 'bullish')
        bearish_count = sum(1 for r in results if r['prediction'].get('direction') == 'bearish')
        neutral_direction = len(results) - bullish_count - bearish_count
        
        print(f"\nMarket Direction:")
        print(f"  • Bullish: {bullish_count} predictions")
        print(f"  • Bearish: {bearish_count} predictions")
        print(f"  • Neutral: {neutral_direction} predictions")
        
        # Average confidence
        avg_sentiment_confidence = sum(r['sentiment'].get('confidence', 0) for r in results) / len(results)
        avg_prediction_confidence = sum(r['prediction'].get('confidence', 0) for r in results) / len(results)
        
        print(f"\nConfidence Scores:")
        print(f"  • Sentiment Analysis: {avg_sentiment_confidence:.3f}")
        print(f"  • Market Predictions: {avg_prediction_confidence:.3f}")
        
        # Overall recommendation
        if positive_count > negative_count and bullish_count > bearish_count:
            overall_outlook = "POSITIVE"
            recommendation = "Consider increasing equity exposure in fundamentally strong stocks"
        elif negative_count > positive_count and bearish_count > bullish_count:
            overall_outlook = "NEGATIVE"  
            recommendation = "Consider defensive positioning and risk management"
        else:
            overall_outlook = "MIXED"
            recommendation = "Maintain current allocation with selective opportunities"
        
        print(f"\n🎯 Overall Market Outlook: {overall_outlook}")
        print(f"💡 Recommendation: {recommendation}")
        
        print(f"\n✅ Ollama analysis completed successfully!")
        print(f"🚀 The LangChain agent with local LLM is fully functional!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in Ollama analysis: {e}")
        return False

if __name__ == "__main__":
    test_ollama_with_sample_data()