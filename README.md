# 🇮🇳 NIFTY Real-Time Analysis System

A comprehensive real-time trading analysis system for NIFTY 50 using LangChain, combining technical and fundamental analysis with AI-powered insights.

## 🚀 Features

### ⚡ Core Analysis
- **Real-time Technical Analysis**: 20+ technical indicators (RSI, MACD, Bollinger Bands, etc.)
- **Fundamental Analysis**: News sentiment analysis with AI
- **Combined Scoring**: Weighted analysis (60% Technical + 40% Fundamental)
- **Multi-timeframe Analysis**: Daily, Weekly, Monthly trends

### 🧠 Advanced Features
- **Memory Storage**: Stores all recommendations for trend analysis
- **Consolidated Reports**: 15-minute trend summaries
- **Support/Resistance Detection**: Auto-calculated levels with breakout alerts
- **Multi-timeframe Trends**: Analyze across different time horizons
- **Breakout Detection**: Real-time alerts for S/R level breaks

### 🤖 AI Integration
- **LangChain Framework**: Agent-based architecture
- **Ollama LLM**: Local AI model (llama3.2:1b) for sentiment analysis
- **Yahoo Finance API**: Real-time market data
- **News Scraping**: Live Indian market news analysis

## 📊 System Architecture

```
📈 Technical Analysis (Every 1 minute)
    ↓
🧠 Memory Storage
    ↓
📰 Fundamental Analysis (Every 5 minutes)  
    ↓
⚖️ Combined Weighted Scoring
    ↓
📊 Consolidated Reports (Every 15 minutes)
    ↓
🎯 Trading Recommendations
```

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd LangChain
```

2. **Create virtual environment**:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Install Ollama and model**:
```bash
# Install Ollama from https://ollama.ai
ollama pull llama3.2:1b
```

5. **Set up environment**:
```bash
# Create .env file (optional)
cp .env.example .env
```

## 🎯 Usage

### Quick Demo
```bash
# Run comprehensive combined analysis demo
python final_combined_demo.py

# Test clean implementation
python realtime_nifty_clean.py
```

### Advanced Monitoring
```bash
# Advanced monitoring with memory and S/R detection
python demo_advanced_features.py

# Full real-time monitoring system
python advanced_monitoring.py
```

### Simple Monitoring
```bash
# Simplified monitoring (no complex dependencies)
python simple_monitoring.py
```

## 📁 File Structure

### Core Files
- `realtime_nifty_clean.py` - Clean implementation of combined analysis
- `advanced_monitoring.py` - Full-featured monitoring with memory storage
- `market_agent.py` - LangChain agent with tool integration
- `llm_manager.py` - Ollama LLM integration
- `news_scraper.py` - Indian market news scraping

### Demo Files
- `final_combined_demo.py` - Comprehensive demo
- `demo_advanced_features.py` - Advanced features demo
- `simple_monitoring.py` - Simplified monitoring demo

### Test Files
- `test_combined_analysis.py` - Combined analysis tests
- `test_realtime_nifty.py` - Real-time system tests

## 🎯 Key Features in Detail

### 1. Combined Analysis (60% Technical + 40% Fundamental)
```python
# Technical indicators: RSI, MACD, SMA, EMA, Bollinger Bands
technical_score = calculate_technical_indicators(nifty_data)

# News sentiment analysis with AI
fundamental_score = analyze_news_sentiment(market_news)

# Weighted combined score
combined_score = technical_score * 0.6 + fundamental_score * 0.4
```

### 2. Memory Storage System
```python
# Stores recommendations in memory for trend analysis
recommendation_history = deque(maxlen=1000)

# Generate consolidated reports
consolidated_report = generate_consolidated_report()
```

### 3. Support/Resistance Detection
```python
# Auto-calculate S/R levels using peak detection
support, resistance = calculate_support_resistance(price_data)

# Detect breakouts
breakout_signal = detect_breakout(current_price, support, resistance)
```

### 4. Multi-timeframe Analysis
```python
# Analyze trends across multiple timeframes
daily_trend = analyze_trend(daily_data)
weekly_trend = analyze_trend(weekly_data)  
monthly_trend = analyze_trend(monthly_data)
```

## 📊 Sample Output

```
🇮🇳 NIFTY COMBINED ANALYSIS SYSTEM
================================================================================
💰 NIFTY 50: ₹25,088.40
📊 Change: -232.25 (-0.92%)

🎯 COMBINED ANALYSIS:
   Technical Score: 45.0/100 (Weight: 60%)
   Fundamental Score: 100.0/100 (Weight: 40%)
   Combined Score: 67.0/100
   
💡 RECOMMENDATION: BUY 🟢
   Confidence: HIGH
   Risk Level: LOW

🎯 SUPPORT & RESISTANCE:
   Support: ₹24,679.40
   Resistance: ₹26,373.20
   🚨 Alert: APPROACHING RESISTANCE ₹26,373.20

📈 MULTI-TIMEFRAME TRENDS:
   DAILY:   BEARISH (35/100)
   WEEKLY:  BULLISH (65/100)  
   MONTHLY: STRONG BULLISH (85/100)
================================================================================
```

## 🔧 Configuration

### Adjust Weights
```python
# Modify technical vs fundamental weights
monitor = AdvancedMonitor(technical_weight=0.7, fundamental_weight=0.3)
```

### Change Intervals
```python
# Technical analysis: every 1 minute (as requested)
technical_interval = 60

# Fundamental analysis: every 5 minutes
fundamental_interval = 300

# Consolidated reports: every 15 minutes
consolidation_interval = 900
```

# Initialize with different providers
agent_ollama = IndianMarketAgent(LLMProvider.OLLAMA, model_name="llama2")
agent_hf = IndianMarketAgent(LLMProvider.HUGGINGFACE)

# Analyze specific news
news_text = "RBI announces interest rate hike"
sentiment = agent_ollama.llm_manager.analyze_sentiment(news_text)
prediction = agent_ollama.llm_manager.predict_market_impact(news_text, sentiment)

print(f"Sentiment: {sentiment}")
print(f"Prediction: {prediction}")
```

## Output Examples

### Console Output
```
🇮🇳 Indian Market Analysis Agent
==================================================
✅ Agent initialized successfully!

📰 Fetching latest market news...
📊 Analysis completed! Analyzed 25 articles
🎯 Overall Sentiment: Positive
📈 Market Prediction: Bullish
🔍 Confidence Score: 0.78/1.0

🔑 Key Events:
  • RBI maintains repo rate at 6.5%, inflation outlook stable
  • IT sector shows strong Q3 earnings growth
  • FII inflows continue for third consecutive week

💡 Recommendations:
  • Consider increasing equity exposure in fundamentally strong stocks
  • Monitor for entry points in IT and banking sectors
  • Maintain cautious optimism amid global uncertainties
```

### Generated Report
```markdown
# Indian Market Analysis Report
## Generated on: 2024-02-02T14:30:15

## Executive Summary
- **Overall Market Sentiment**: Positive
- **Market Prediction**: Bullish
- **Confidence Score**: 0.78/1.0
- **Articles Analyzed**: 25

## Key Events Identified
• RBI maintains repo rate at 6.5%, inflation outlook stable
• IT sector shows strong Q3 earnings growth
• FII inflows continue for third consecutive week

## Recommendations
• Consider increasing equity exposure in fundamentally strong stocks
• Monitor for entry points in growth sectors
• Pay special attention to IT sector developments
```

## News Sources

The agent scrapes news from major Indian financial sources:

- **Economic Times** - Top stories and market news
- **Business Standard** - Business and finance news
- **Moneycontrol** - Comprehensive market coverage
- **LiveMint** - Markets and economy
- **NDTV Business** - Business news and analysis
- **Financial Express** - Financial news
- **Business Today** - Business insights

## Analysis Features

### Sentiment Analysis
- **Financial Sentiment**: Uses FinBERT for financial text
- **Confidence Scoring**: Provides confidence levels
- **Market Impact Keywords**: Extracts relevant terms
- **Sector Identification**: Identifies affected sectors
- **Urgency Assessment**: Determines event urgency

### Market Prediction
- **Direction Prediction**: Bullish/Bearish/Neutral
- **Impact Magnitude**: High/Medium/Low impact assessment
- **Time Horizon**: Immediate to long-term impact
- **Sector Analysis**: Sector-specific predictions
- **Risk Assessment**: Identifies key risk factors
- **Recommendations**: Actionable investment advice

### Comprehensive Reports
- **Executive Summary**: Key findings overview
- **Detailed Analysis**: Article-by-article breakdown
- **Market Metrics**: Sentiment and direction breakdowns
- **Risk Factors**: Key risks to monitor
- **Investment Recommendations**: Strategic advice

## Model Information

### Supported LLM Providers

1. **Ollama** (Local LLMs)
   - Models: llama2, mistral, codellama, etc.
   - Pros: Private, fast, no API costs
   - Cons: Requires local setup

2. **HuggingFace** (Pre-trained models)
   - Models: FinBERT, RoBERTa, etc.
   - Pros: Specialized financial models
   - Cons: Limited generation capabilities

3. **OpenAI** (API-based)
   - Models: GPT-3.5, GPT-4
   - Pros: High quality, extensive capabilities
   - Cons: API costs, data privacy concerns

### Financial Models Used
- **ProsusAI/finbert**: Financial sentiment analysis
- **cardiffnlp/twitter-roberta-base-sentiment-latest**: General sentiment
- **microsoft/DialoGPT-medium**: Text generation

## File Structure

```
LangChain/
├── market_agent.py          # Main LangChain agent
├── hf_market_agent.py       # HuggingFace-only version
├── news_scraper.py          # News collection module
├── llm_manager.py           # LLM abstraction layer
├── config.py                # Configuration and utilities
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables
└── README.md               # This file
```

## Troubleshooting

### Common Issues

1. **Ollama Connection Error**:
   ```bash
   # Start Ollama service
   ollama serve
   
   # Check if model is installed
   ollama list
   
   # Install model if needed
   ollama pull llama2
   ```

2. **HuggingFace Model Download Issues**:
   ```bash
   # Clear cache and retry
   rm -rf ~/.cache/huggingface/
   python -c "from transformers import pipeline; pipeline('sentiment-analysis')"
   ```

3. **RSS Feed Access Issues**:
   - Check internet connection
   - Some feeds might be temporarily unavailable
   - The agent will continue with available sources

4. **Memory Issues**:
   - Reduce `max_articles` in config
   - Use smaller models (e.g., `llama2:7b` instead of `llama2:13b`)
   - Close other applications

### Performance Tips

1. **Optimize for Speed**:
   - Use local Ollama models
   - Reduce article count
   - Enable caching

2. **Optimize for Quality**:
   - Use larger models (llama2:13b, mistral:7b)
   - Increase confidence thresholds
   - Use OpenAI for critical analysis

3. **Memory Optimization**:
   - Use HuggingFace models for low-memory systems
   - Process articles in batches
   - Clear model cache regularly

## Advanced Usage

### Custom News Sources
```python
from news_scraper import RSSNewsSource

# Add custom source
custom_source = RSSNewsSource("Custom News", "https://example.com/rss")
scraper.sources.append(custom_source)
```

### Custom LLM Integration
```python
from llm_manager import BaseLLMManager

class CustomLLMManager(BaseLLMManager):
    def generate_response(self, prompt: str) -> str:
        # Implement your custom LLM logic
        return "Custom response"
```

### Batch Processing
```python
# Process multiple time periods
results = []
for hours in [6, 12, 24, 48]:
    result = agent.analyze_market(hours_back=hours)
    results.append(result)
```

## API Reference

### MarketAgent Class
- `__init__(llm_provider, **kwargs)`: Initialize agent
- `analyze_market(hours_back, detailed)`: Run analysis
- `generate_report(result, save_to_file)`: Create report

### LLMManager Classes
- `analyze_sentiment(text)`: Sentiment analysis
- `predict_market_impact(text, sentiment)`: Market prediction
- `generate_response(prompt)`: General text generation

### NewsScraper Class
- `get_market_news(hours_back, max_articles)`: Fetch news
- `fetch_news(keywords, limit)`: Filtered news search

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## License

This project is for educational and research purposes. Please check individual news source terms of service for scraping permissions.

## Disclaimer

This tool is for informational purposes only and should not be considered as financial advice. Always conduct your own research and consult with financial advisors before making investment decisions.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs for error details
3. Ensure all dependencies are properly installed
4. Verify LLM service is running (for Ollama)

## Future Enhancements

- [ ] Real-time market data integration
- [ ] Technical analysis indicators
- [ ] Portfolio impact assessment
- [ ] Multi-language news support
- [ ] Advanced risk modeling
- [ ] Backtesting capabilities
- [ ] Web interface
- [ ] API endpoints
- [ ] Database integration
- [ ] Alert system