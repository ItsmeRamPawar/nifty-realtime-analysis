"""
Real-time NIFTY chart analysis and movement prediction module.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
import asyncio
from typing import Dict, List, Any, Optional
import json
import ta
from ta import add_all_ta_features
from ta.utils import dropna
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests

logger = logging.getLogger(__name__)


class NiftyTechnicalAnalyzer:
    """Technical analysis for NIFTY real-time data"""
    
    def __init__(self):
        self.symbol = "^NSEI"  # Yahoo Finance symbol for NIFTY 50
        self.current_data = None
        self.last_update = None
        
    def get_realtime_data(self, period="6mo", interval="1d") -> Optional[pd.DataFrame]:
        """Get real-time NIFTY data from Yahoo Finance"""
        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period=period, interval=interval)
            
            if data.empty:
                logger.error("No data received from Yahoo Finance")
                return None
            
            # Add timestamp
            data['Timestamp'] = data.index
            self.current_data = data
            self.last_update = datetime.now()
            
            logger.info(f"Retrieved {len(data)} data points for NIFTY")
            logger.info(f"Data columns: {data.columns.tolist()}")
            logger.info(f"Latest price: {data['Close'].iloc[-1] if len(data) > 0 else 'N/A'}")
            
            return data
            
        except Exception as e:
            logger.error(f"Error fetching real-time data: {e}")
            return None
    
    def calculate_technical_indicators(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate comprehensive technical indicators"""
        
        if len(data) < 50:
            logger.warning("Insufficient data for technical analysis")
            return {'error': f'Insufficient data: {len(data)} rows. Need at least 50.'}
        
        try:
            # Clean data - only remove rows with all NaN values
            data = data.dropna(how='all')
            logger.info(f"After cleaning: {len(data)} rows")
            
            if len(data) < 50:
                return {'error': f'After cleaning, insufficient data: {len(data)} rows'}
            
            # Ensure data is sorted
            data = data.sort_index()
            
            # Basic indicators
            indicators = {
                'timestamp': datetime.now().isoformat(),
                'current_price': float(data['Close'].iloc[-1]),
                'previous_close': float(data['Close'].iloc[-2]) if len(data) > 1 else float(data['Close'].iloc[-1]),
                'price_change': 0,
                'price_change_percent': 0,
                'volume': int(data['Volume'].iloc[-1]) if 'Volume' in data.columns and len(data) > 0 else 0,
                'high_24h': float(data['High'].max()),
                'low_24h': float(data['Low'].min()),
            }
            
            # Calculate price changes
            if len(data) > 1:
                indicators['price_change'] = indicators['current_price'] - indicators['previous_close']
                if indicators['previous_close'] != 0:
                    indicators['price_change_percent'] = (indicators['price_change'] / indicators['previous_close']) * 100
            
            # Moving Averages - with safety checks
            try:
                sma_20 = ta.trend.sma_indicator(data['Close'], window=20)
                if len(sma_20) > 0 and not pd.isna(sma_20.iloc[-1]):
                    indicators['sma_20'] = float(sma_20.iloc[-1])
                
                sma_50 = ta.trend.sma_indicator(data['Close'], window=50)
                if len(sma_50) > 0 and not pd.isna(sma_50.iloc[-1]):
                    indicators['sma_50'] = float(sma_50.iloc[-1])
                
                ema_12 = ta.trend.ema_indicator(data['Close'], window=12)
                if len(ema_12) > 0 and not pd.isna(ema_12.iloc[-1]):
                    indicators['ema_12'] = float(ema_12.iloc[-1])
                
                ema_26 = ta.trend.ema_indicator(data['Close'], window=26)
                if len(ema_26) > 0 and not pd.isna(ema_26.iloc[-1]):
                    indicators['ema_26'] = float(ema_26.iloc[-1])
            except Exception as e:
                logger.warning(f"Moving averages calculation failed: {e}")
            
            # MACD - with safety checks
            try:
                macd = ta.trend.MACD(data['Close'])
                macd_line = macd.macd()
                macd_signal = macd.macd_signal()
                
                if len(macd_line) > 0 and not pd.isna(macd_line.iloc[-1]):
                    indicators['macd'] = float(macd_line.iloc[-1])
                if len(macd_signal) > 0 and not pd.isna(macd_signal.iloc[-1]):
                    indicators['macd_signal'] = float(macd_signal.iloc[-1])
                
                if 'macd' in indicators and 'macd_signal' in indicators:
                    indicators['macd_histogram'] = indicators['macd'] - indicators['macd_signal']
            except Exception as e:
                logger.warning(f"MACD calculation failed: {e}")
            
            # RSI - with safety checks
            try:
                rsi = ta.momentum.rsi(data['Close'], window=14)
                if len(rsi) > 0 and not pd.isna(rsi.iloc[-1]):
                    indicators['rsi'] = float(rsi.iloc[-1])
            except Exception as e:
                logger.warning(f"RSI calculation failed: {e}")
            
            # Bollinger Bands - with safety checks
            try:
                bb = ta.volatility.BollingerBands(data['Close'])
                bb_upper = bb.bollinger_hband()
                bb_middle = bb.bollinger_mavg()
                bb_lower = bb.bollinger_lband()
                
                if len(bb_upper) > 0 and not pd.isna(bb_upper.iloc[-1]):
                    indicators['bb_upper'] = float(bb_upper.iloc[-1])
                if len(bb_middle) > 0 and not pd.isna(bb_middle.iloc[-1]):
                    indicators['bb_middle'] = float(bb_middle.iloc[-1])
                if len(bb_lower) > 0 and not pd.isna(bb_lower.iloc[-1]):
                    indicators['bb_lower'] = float(bb_lower.iloc[-1])
            except Exception as e:
                logger.warning(f"Bollinger Bands calculation failed: {e}")
            
            # Support and Resistance levels
            try:
                recent_data = data.tail(50)
                indicators['support'] = float(recent_data['Low'].min())
                indicators['resistance'] = float(recent_data['High'].max())
            except Exception as e:
                logger.warning(f"Support/Resistance calculation failed: {e}")
            
            # Volatility
            try:
                volatility = data['Close'].pct_change().std() * np.sqrt(252) * 100
                if not pd.isna(volatility):
                    indicators['volatility'] = float(volatility)
            except Exception as e:
                logger.warning(f"Volatility calculation failed: {e}")
            
            # Volume analysis
            try:
                if 'Volume' in data.columns and len(data) > 20:
                    avg_volume = data['Volume'].tail(20).mean()
                    if avg_volume > 0 and not pd.isna(avg_volume):
                        indicators['volume_ratio'] = float(indicators['volume'] / avg_volume)
                    else:
                        indicators['volume_ratio'] = 1.0
                else:
                    indicators['volume_ratio'] = 1.0
            except Exception as e:
                logger.warning(f"Volume analysis failed: {e}")
                indicators['volume_ratio'] = 1.0
            
            logger.info(f"Successfully calculated {len(indicators)} technical indicators")
            return indicators
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return {'error': f'Technical analysis failed: {str(e)}'}
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return {}
    
    def analyze_trend(self, indicators: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze current market trend"""
        
        trend_analysis = {
            'trend_direction': 'neutral',
            'trend_strength': 'weak',
            'momentum': 'neutral',
            'signals': [],
            'confidence': 0.5
        }
        
        try:
            current_price = indicators['current_price']
            sma_20 = indicators['sma_20']
            sma_50 = indicators['sma_50']
            rsi = indicators['rsi']
            macd = indicators['macd']
            macd_signal = indicators['macd_signal']
            
            # Trend Direction Analysis
            bullish_signals = 0
            bearish_signals = 0
            
            # Moving Average Analysis
            if current_price > sma_20 > sma_50:
                bullish_signals += 2
                trend_analysis['signals'].append("Price above both SMA 20 and SMA 50 - Bullish")
            elif current_price < sma_20 < sma_50:
                bearish_signals += 2
                trend_analysis['signals'].append("Price below both SMA 20 and SMA 50 - Bearish")
            elif current_price > sma_20:
                bullish_signals += 1
                trend_analysis['signals'].append("Price above SMA 20 - Short-term bullish")
            else:
                bearish_signals += 1
                trend_analysis['signals'].append("Price below SMA 20 - Short-term bearish")
            
            # RSI Analysis
            if rsi > 70:
                bearish_signals += 1
                trend_analysis['signals'].append(f"RSI overbought at {rsi:.2f} - Potential reversal")
            elif rsi < 30:
                bullish_signals += 1
                trend_analysis['signals'].append(f"RSI oversold at {rsi:.2f} - Potential bounce")
            elif 40 <= rsi <= 60:
                trend_analysis['signals'].append(f"RSI neutral at {rsi:.2f}")
            
            # MACD Analysis
            if macd > macd_signal and macd > 0:
                bullish_signals += 1
                trend_analysis['signals'].append("MACD bullish crossover above zero")
            elif macd < macd_signal and macd < 0:
                bearish_signals += 1
                trend_analysis['signals'].append("MACD bearish crossover below zero")
            
            # Price Change Analysis
            price_change_percent = indicators['price_change_percent']
            if price_change_percent > 1:
                bullish_signals += 1
                trend_analysis['signals'].append(f"Strong positive momentum: +{price_change_percent:.2f}%")
            elif price_change_percent < -1:
                bearish_signals += 1
                trend_analysis['signals'].append(f"Strong negative momentum: {price_change_percent:.2f}%")
            
            # Determine overall trend
            total_signals = bullish_signals + bearish_signals
            if total_signals > 0:
                confidence = abs(bullish_signals - bearish_signals) / total_signals
                trend_analysis['confidence'] = min(0.95, max(0.1, confidence))
                
                if bullish_signals > bearish_signals:
                    trend_analysis['trend_direction'] = 'bullish'
                    if bullish_signals >= bearish_signals + 2:
                        trend_analysis['trend_strength'] = 'strong'
                    else:
                        trend_analysis['trend_strength'] = 'moderate'
                elif bearish_signals > bullish_signals:
                    trend_analysis['trend_direction'] = 'bearish'
                    if bearish_signals >= bullish_signals + 2:
                        trend_analysis['trend_strength'] = 'strong'
                    else:
                        trend_analysis['trend_strength'] = 'moderate'
            
            # Momentum analysis
            if indicators['price_change_percent'] > 0.5 and rsi > 50:
                trend_analysis['momentum'] = 'positive'
            elif indicators['price_change_percent'] < -0.5 and rsi < 50:
                trend_analysis['momentum'] = 'negative'
            
            return trend_analysis
            
        except Exception as e:
            logger.error(f"Error in trend analysis: {e}")
            return trend_analysis
    
    def generate_trading_signals(self, indicators: Dict[str, Any], trend_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate actionable trading signals"""
        
        signals = {
            'action': 'HOLD',
            'confidence': 0.5,
            'entry_price': indicators['current_price'],
            'target_price': 0,
            'stop_loss': 0,
            'risk_reward_ratio': 0,
            'reasoning': [],
            'time_frame': 'intraday',
            'position_size': 'small'
        }
        
        try:
            current_price = indicators['current_price']
            support = indicators['support']
            resistance = indicators['resistance']
            rsi = indicators['rsi']
            trend_direction = trend_analysis['trend_direction']
            trend_strength = trend_analysis['trend_strength']
            
            # Buy Signal Conditions
            buy_conditions = 0
            sell_conditions = 0
            
            # Technical Buy Signals
            if trend_direction == 'bullish' and trend_strength in ['moderate', 'strong']:
                buy_conditions += 2
                signals['reasoning'].append("Strong bullish trend confirmed")
            
            if rsi < 40 and trend_direction != 'bearish':
                buy_conditions += 1
                signals['reasoning'].append("RSI showing potential oversold bounce")
            
            if current_price > indicators['bb_lower'] and current_price < indicators['bb_middle']:
                buy_conditions += 1
                signals['reasoning'].append("Price in lower half of Bollinger Bands - potential entry")
            
            if indicators['macd'] > indicators['macd_signal'] and indicators['macd_histogram'] > 0:
                buy_conditions += 1
                signals['reasoning'].append("MACD showing bullish momentum")
            
            # Technical Sell Signals
            if trend_direction == 'bearish' and trend_strength in ['moderate', 'strong']:
                sell_conditions += 2
                signals['reasoning'].append("Strong bearish trend confirmed")
            
            if rsi > 70:
                sell_conditions += 1
                signals['reasoning'].append("RSI overbought - potential reversal")
            
            if current_price > indicators['bb_upper']:
                sell_conditions += 1
                signals['reasoning'].append("Price above upper Bollinger Band - overbought")
            
            if indicators['macd'] < indicators['macd_signal'] and indicators['macd_histogram'] < 0:
                sell_conditions += 1
                signals['reasoning'].append("MACD showing bearish momentum")
            
            # Generate final signal
            net_signal = buy_conditions - sell_conditions
            
            if net_signal >= 2:
                signals['action'] = 'BUY'
                signals['confidence'] = min(0.9, 0.5 + (net_signal * 0.1))
                signals['target_price'] = resistance * 0.98  # Target near resistance
                signals['stop_loss'] = support * 1.02  # Stop loss below support
                signals['position_size'] = 'moderate' if net_signal >= 3 else 'small'
            
            elif net_signal <= -2:
                signals['action'] = 'SELL'
                signals['confidence'] = min(0.9, 0.5 + (abs(net_signal) * 0.1))
                signals['target_price'] = support * 1.02  # Target near support
                signals['stop_loss'] = resistance * 0.98  # Stop loss above resistance
                signals['position_size'] = 'moderate' if abs(net_signal) >= 3 else 'small'
            
            else:
                signals['reasoning'].append("Mixed signals - recommend holding current position")
            
            # Calculate risk-reward ratio
            if signals['action'] in ['BUY', 'SELL']:
                potential_profit = abs(signals['target_price'] - current_price)
                potential_loss = abs(signals['stop_loss'] - current_price)
                
                if potential_loss > 0:
                    signals['risk_reward_ratio'] = round(potential_profit / potential_loss, 2)
            
            # Time frame recommendation
            if indicators['volatility'] > 20:
                signals['time_frame'] = 'short_term'
            elif trend_strength == 'strong':
                signals['time_frame'] = 'medium_term'
            else:
                signals['time_frame'] = 'intraday'
            
            return signals
            
        except Exception as e:
            logger.error(f"Error generating trading signals: {e}")
            return signals


class RealTimeNiftyAgent:
    """Real-time NIFTY analysis agent with combined technical and fundamental analysis"""
    
    def __init__(self, llm_manager=None):
        self.technical_analyzer = NiftyTechnicalAnalyzer()
        self.llm_manager = llm_manager
        self.monitoring = False
        
        # Import news scraper for fundamental analysis
        from news_scraper import IndianMarketNewsScraper
        self.news_scraper = IndianMarketNewsScraper()
        
        # Analysis weights (can be adjusted based on market conditions)
        self.technical_weight = 0.6  # 60% technical
        self.fundamental_weight = 0.4  # 40% fundamental
        
        # Cache for news to avoid frequent fetching
        self.cached_news = None
        self.news_cache_time = None
        self.news_cache_duration = 300  # 5 minutes cache
        
        logger.info("RealTimeNiftyAgent initialized with combined technical & fundamental analysis")
        
    def get_current_analysis(self) -> Dict[str, Any]:
        """Get current NIFTY analysis"""
        
        # Get real-time data
        data = self.technical_analyzer.get_realtime_data(period="5d", interval="1m")
        
        if data is None or data.empty:
            return {"error": "Unable to fetch real-time data"}
        
        # Calculate technical indicators
        indicators = self.technical_analyzer.calculate_technical_indicators(data)
        
        if not indicators:
            return {"error": "Unable to calculate technical indicators"}
        
        # Analyze trend
        trend_analysis = self.technical_analyzer.analyze_trend(indicators)
        
        # Generate trading signals
        trading_signals = self.technical_analyzer.generate_trading_signals(indicators, trend_analysis)
        
        # Combine all analysis
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'market_data': {
                'symbol': 'NIFTY 50',
                'current_price': indicators['current_price'],
                'change': indicators['price_change'],
                'change_percent': indicators['price_change_percent'],
                'volume': indicators['volume'],
                'high_24h': indicators['high_24h'],
                'low_24h': indicators['low_24h'],
            },
            'technical_indicators': indicators,
            'trend_analysis': trend_analysis,
            'trading_signals': trading_signals,
            'raw_data_points': len(data)
        }
        
        # Add LLM-based analysis if available
        if self.llm_manager:
            try:
                llm_analysis = self._get_llm_analysis(analysis)
                analysis['llm_insights'] = llm_analysis
            except Exception as e:
                logger.error(f"Error getting LLM analysis: {e}")
                analysis['llm_insights'] = {"error": str(e)}
        
        return analysis
    
    async def get_fundamental_analysis(self) -> Dict[str, Any]:
        """Get fundamental analysis based on recent news"""
        
        try:
            # Check cache first
            current_time = datetime.now()
            if (self.cached_news and self.news_cache_time and 
                (current_time - self.news_cache_time).seconds < self.news_cache_duration):
                logger.info("Using cached news data")
                return self._analyze_news_sentiment(self.cached_news)
            
            # Fetch fresh news
            logger.info("Fetching fresh news for fundamental analysis...")
            news_data = await self.news_scraper.get_all_news(hours_back=2)
            
            if not news_data:
                return {
                    'error': 'No news data available',
                    'sentiment_score': 0,
                    'impact_score': 0,
                    'confidence': 0
                }
            
            # Cache the news
            self.cached_news = news_data
            self.news_cache_time = current_time
            
            # Analyze news sentiment and impact
            return self._analyze_news_sentiment(news_data)
            
        except Exception as e:
            logger.error(f"Error in fundamental analysis: {e}")
            return {
                'error': str(e),
                'sentiment_score': 0,
                'impact_score': 0,
                'confidence': 0
            }
    
    def _analyze_news_sentiment(self, news_data: List[Dict]) -> Dict[str, Any]:
        """Analyze sentiment and market impact from news data"""
        
        if not news_data or not self.llm_manager:
            return {
                'sentiment_score': 0,
                'impact_score': 0,
                'confidence': 0,
                'key_events': [],
                'overall_sentiment': 'neutral'
            }
        
        try:
            sentiments = []
            impacts = []
            key_events = []
            high_impact_count = 0
            
            # Analyze each news article
            for article in news_data[:10]:  # Limit to recent 10 articles
                try:
                    # Get sentiment
                    text = f"{article['title']} {article.get('summary', '')}"
                    sentiment = self.llm_manager.analyze_sentiment(text)
                    
                    if isinstance(sentiment, dict):
                        sentiments.append(sentiment)
                        
                        # Get market impact
                        impact = self.llm_manager.predict_market_impact(text, sentiment)
                        if isinstance(impact, dict):
                            impacts.append(impact)
                            
                            # Track high impact events
                            if impact.get('magnitude') == 'high' or sentiment.get('urgency') == 'high':
                                high_impact_count += 1
                                key_events.append({
                                    'title': article['title'][:100],
                                    'sentiment': sentiment.get('sentiment', 'unknown'),
                                    'impact': impact.get('direction', 'unknown'),
                                    'confidence': impact.get('confidence', 0)
                                })
                                
                except Exception as e:
                    logger.warning(f"Error analyzing article: {e}")
                    continue
            
            # Calculate overall scores
            if sentiments:
                # Sentiment score (-100 to +100)
                positive_count = sum(1 for s in sentiments if s.get('sentiment') == 'positive')
                negative_count = sum(1 for s in sentiments if s.get('sentiment') == 'negative')
                total_count = len(sentiments)
                
                sentiment_score = ((positive_count - negative_count) / total_count) * 100
                
                # Impact score (0 to 100)
                avg_confidence = sum(s.get('confidence', 0) for s in sentiments) / total_count
                urgency_factor = sum(1 for s in sentiments if s.get('urgency') == 'high') / total_count
                impact_score = (avg_confidence + (urgency_factor * 50)) * (high_impact_count / max(total_count, 1))
                
                # Overall sentiment
                if sentiment_score > 20:
                    overall_sentiment = 'bullish'
                elif sentiment_score < -20:
                    overall_sentiment = 'bearish'
                else:
                    overall_sentiment = 'neutral'
                
                # Confidence based on sample size and agreement
                confidence = min(95, (total_count / 10) * 100) * (1 - abs(sentiment_score) / 200)
                
            else:
                sentiment_score = 0
                impact_score = 0
                overall_sentiment = 'neutral'
                confidence = 0
            
            return {
                'sentiment_score': round(sentiment_score, 2),
                'impact_score': round(impact_score, 2),
                'confidence': round(confidence, 2),
                'key_events': key_events[:5],
                'overall_sentiment': overall_sentiment,
                'articles_analyzed': len(sentiments),
                'high_impact_events': high_impact_count,
                'positive_ratio': positive_count / max(total_count, 1) if sentiments else 0,
                'negative_ratio': negative_count / max(total_count, 1) if sentiments else 0
            }
            
        except Exception as e:
            logger.error(f"Error in news sentiment analysis: {e}")
            return {
                'error': str(e),
                'sentiment_score': 0,
                'impact_score': 0,
                'confidence': 0
            }
    
    async def get_combined_analysis(self) -> Dict[str, Any]:
        """Get combined technical and fundamental analysis with weighted scoring"""
        
        logger.info("Performing combined technical and fundamental analysis...")
        
        # Get technical analysis
        technical_analysis = self.get_current_analysis()
        
        # Get fundamental analysis
        fundamental_analysis = await self.get_fundamental_analysis()
        
        if 'error' in technical_analysis:
            return technical_analysis
        
        try:
            # Extract technical scores
            tech_indicators = technical_analysis.get('technical_indicators', {})
            tech_trend = technical_analysis.get('trend_analysis', {})
            tech_signals = technical_analysis.get('trading_signals', {})
            
            # Technical score calculation (-100 to +100)
            tech_score = 0
            
            # RSI contribution
            rsi = tech_indicators.get('rsi', 50)
            if rsi > 70:
                tech_score -= (rsi - 70)  # Overbought penalty
            elif rsi < 30:
                tech_score += (30 - rsi)  # Oversold bonus
            
            # Trend contribution
            trend_dir = tech_trend.get('trend_direction', 'neutral')
            trend_conf = tech_trend.get('confidence', 0)
            
            if trend_dir == 'bullish':
                tech_score += trend_conf / 2
            elif trend_dir == 'bearish':
                tech_score -= trend_conf / 2
            
            # Trading signal contribution
            signal_action = tech_signals.get('action', 'HOLD')
            signal_conf = tech_signals.get('confidence', 0)
            
            if signal_action == 'BUY':
                tech_score += signal_conf / 3
            elif signal_action == 'SELL':
                tech_score -= signal_conf / 3
            
            # MACD contribution
            macd = tech_indicators.get('macd', 0)
            macd_signal = tech_indicators.get('macd_signal', 0)
            if macd > macd_signal:
                tech_score += 5
            else:
                tech_score -= 5
            
            # Price vs moving averages
            current_price = tech_indicators.get('current_price', 0)
            sma_20 = tech_indicators.get('sma_20', current_price)
            sma_50 = tech_indicators.get('sma_50', current_price)
            
            if current_price > sma_20 > sma_50:
                tech_score += 10  # Strong bullish
            elif current_price < sma_20 < sma_50:
                tech_score -= 10  # Strong bearish
            
            # Normalize technical score
            tech_score = max(-100, min(100, tech_score))
            
            # Extract fundamental scores
            fund_score = fundamental_analysis.get('sentiment_score', 0)
            fund_impact = fundamental_analysis.get('impact_score', 0)
            fund_confidence = fundamental_analysis.get('confidence', 0)
            
            # Combined weighted score
            combined_score = (tech_score * self.technical_weight + 
                            fund_score * self.fundamental_weight)
            
            # Overall recommendation
            if combined_score > 30:
                recommendation = 'STRONG BUY'
                confidence_level = 'high'
            elif combined_score > 10:
                recommendation = 'BUY'
                confidence_level = 'medium'
            elif combined_score > -10:
                recommendation = 'HOLD'
                confidence_level = 'medium'
            elif combined_score > -30:
                recommendation = 'SELL'
                confidence_level = 'medium'
            else:
                recommendation = 'STRONG SELL'
                confidence_level = 'high'
            
            # Risk assessment
            volatility = tech_indicators.get('volatility', 0)
            risk_level = 'high' if volatility > 30 else 'medium' if volatility > 15 else 'low'
            
            combined_analysis = {
                'timestamp': datetime.now().isoformat(),
                'combined_score': round(combined_score, 2),
                'recommendation': recommendation,
                'confidence_level': confidence_level,
                'risk_level': risk_level,
                
                # Component scores
                'technical_score': round(tech_score, 2),
                'fundamental_score': round(fund_score, 2),
                'technical_weight': self.technical_weight,
                'fundamental_weight': self.fundamental_weight,
                
                # Individual analyses
                'technical_analysis': technical_analysis,
                'fundamental_analysis': fundamental_analysis,
                
                # Key insights
                'key_insights': self._generate_key_insights(tech_score, fund_score, combined_score),
                'market_regime': self._determine_market_regime(tech_indicators, fundamental_analysis),
                'risk_factors': self._identify_risk_factors(technical_analysis, fundamental_analysis)
            }
            
            return combined_analysis
            
        except Exception as e:
            logger.error(f"Error in combined analysis: {e}")
            return {'error': f'Combined analysis failed: {str(e)}'}
    
    def _generate_key_insights(self, tech_score: float, fund_score: float, combined_score: float) -> List[str]:
        """Generate key insights from the analysis"""
        
        insights = []
        
        # Technical vs Fundamental alignment
        if abs(tech_score - fund_score) < 10:
            insights.append("✅ Technical and fundamental analysis are aligned")
        elif tech_score > fund_score + 20:
            insights.append("⚠️ Technical analysis is more bullish than fundamentals")
        elif fund_score > tech_score + 20:
            insights.append("⚠️ Fundamental analysis is more bullish than technicals")
        else:
            insights.append("📊 Mixed signals between technical and fundamental analysis")
        
        # Score interpretation
        if combined_score > 50:
            insights.append("🚀 Strong bullish momentum across both analyses")
        elif combined_score < -50:
            insights.append("🔻 Strong bearish momentum across both analyses")
        elif abs(combined_score) < 5:
            insights.append("⚖️ Market is in equilibrium with mixed signals")
        
        # Confidence assessment
        confidence_diff = abs(tech_score - fund_score)
        if confidence_diff > 40:
            insights.append("❗ High divergence - proceed with caution")
        elif confidence_diff < 10:
            insights.append("✨ High confidence - strong signal alignment")
        
        return insights
    
    def _determine_market_regime(self, tech_indicators: Dict, fund_analysis: Dict) -> str:
        """Determine current market regime"""
        
        rsi = tech_indicators.get('rsi', 50)
        volatility = tech_indicators.get('volatility', 0)
        volume_ratio = tech_indicators.get('volume_ratio', 1)
        news_impact = fund_analysis.get('impact_score', 0)
        
        if rsi > 70 and volatility > 25:
            return "Overheated Bull Market"
        elif rsi < 30 and volatility > 25:
            return "Oversold Bear Market"
        elif volatility < 10 and volume_ratio < 0.8:
            return "Low Volatility Consolidation"
        elif news_impact > 50 and volatility > 20:
            return "News-Driven Volatile Market"
        elif 40 <= rsi <= 60 and volatility < 15:
            return "Stable Trending Market"
        else:
            return "Mixed Regime Market"
    
    def _identify_risk_factors(self, tech_analysis: Dict, fund_analysis: Dict) -> List[str]:
        """Identify current risk factors"""
        
        risks = []
        tech_indicators = tech_analysis.get('technical_indicators', {})
        
        # Technical risks
        rsi = tech_indicators.get('rsi', 50)
        if rsi > 75:
            risks.append("🔴 Extremely overbought conditions")
        elif rsi < 25:
            risks.append("🔴 Extremely oversold conditions")
        
        volatility = tech_indicators.get('volatility', 0)
        if volatility > 30:
            risks.append("⚠️ High market volatility")
        
        volume_ratio = tech_indicators.get('volume_ratio', 1)
        if volume_ratio < 0.5:
            risks.append("📉 Low trading volume - liquidity concerns")
        elif volume_ratio > 2:
            risks.append("📈 Unusually high volume - potential reversal")
        
        # Fundamental risks
        high_impact_events = fund_analysis.get('high_impact_events', 0)
        if high_impact_events > 3:
            risks.append("📰 Multiple high-impact news events")
        
        negative_ratio = fund_analysis.get('negative_ratio', 0)
        if negative_ratio > 0.7:
            risks.append("📉 Predominantly negative news sentiment")
        
        if not risks:
            risks.append("✅ No major risk factors identified")
        
        return risks
    
    def _get_llm_analysis(self, technical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Get LLM-based market analysis"""
        
        # Prepare context for LLM
        context = f"""
        Real-time NIFTY 50 Analysis:
        
        Current Price: ₹{technical_analysis['market_data']['current_price']:.2f}
        Change: {technical_analysis['market_data']['change']:+.2f} ({technical_analysis['market_data']['change_percent']:+.2f}%)
        
        Technical Indicators:
        - RSI: {technical_analysis['technical_indicators']['rsi']:.2f}
        - MACD: {technical_analysis['technical_indicators']['macd']:.4f}
        - Support: ₹{technical_analysis['technical_indicators']['support']:.2f}
        - Resistance: ₹{technical_analysis['technical_indicators']['resistance']:.2f}
        
        Trend Analysis:
        - Direction: {technical_analysis['trend_analysis']['trend_direction'].title()}
        - Strength: {technical_analysis['trend_analysis']['trend_strength'].title()}
        - Confidence: {technical_analysis['trend_analysis']['confidence']:.2f}
        
        Trading Signal: {technical_analysis['trading_signals']['action']}
        Signal Confidence: {technical_analysis['trading_signals']['confidence']:.2f}
        """
        
        prompt = f"""
        Based on the following real-time NIFTY 50 analysis, provide:
        1. Market summary in simple terms
        2. Key factors driving current movement
        3. Short-term outlook (next 1-2 hours)
        4. Risk factors to watch
        5. Entry/exit recommendations for retail investors
        
        {context}
        
        Provide analysis in JSON format:
        {{
            "market_summary": "brief market summary",
            "key_drivers": ["factor1", "factor2"],
            "short_term_outlook": "outlook description",
            "risk_factors": ["risk1", "risk2"],
            "recommendations": ["recommendation1", "recommendation2"],
            "investor_sentiment": "bullish/bearish/neutral",
            "confidence_level": "high/medium/low"
        }}
        """
        
        try:
            response = self.llm_manager.generate_response(prompt)
            
            # Try to extract JSON
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {
                    "market_summary": response[:200],
                    "key_drivers": ["Technical analysis based"],
                    "short_term_outlook": "See trading signals for direction",
                    "risk_factors": ["Market volatility"],
                    "recommendations": ["Follow technical signals"],
                    "investor_sentiment": technical_analysis['trend_analysis']['trend_direction'],
                    "confidence_level": "medium"
                }
                
        except Exception as e:
            logger.error(f"Error in LLM analysis: {e}")
            return {"error": str(e)}
    
    async def start_combined_monitoring(self, tech_interval_seconds: int = 60, news_interval_minutes: int = 5, duration_minutes: int = 60):
        """Start real-time monitoring with both technical (every minute) and fundamental (every 5 minutes) analysis"""
        
        print(f"🚀 Starting Combined Technical & Fundamental Analysis Monitoring")
        print(f"   📈 Technical updates: Every {tech_interval_seconds} seconds")
        print(f"   📰 News updates: Every {news_interval_minutes} minutes")
        print(f"   ⏰ Duration: {duration_minutes} minutes")
        print("=" * 70)
        
        end_time = datetime.now() + timedelta(minutes=duration_minutes)
        update_count = 0
        last_news_update = datetime.now() - timedelta(minutes=news_interval_minutes)  # Force initial news fetch
        
        while datetime.now() < end_time:
            try:
                update_count += 1
                current_time = datetime.now()
                time_str = current_time.strftime("%H:%M:%S")
                
                print(f"\n⏰ Update #{update_count} at {time_str}")
                
                # Check if we need to update news
                time_since_news = (current_time - last_news_update).total_seconds() / 60
                
                if time_since_news >= news_interval_minutes:
                    print("   📰 Updating fundamental analysis with fresh news...")
                    combined_analysis = await self.get_combined_analysis()
                    last_news_update = current_time
                    
                    if 'error' not in combined_analysis:
                        self._display_combined_analysis(combined_analysis)
                    else:
                        print(f"   ❌ Combined analysis error: {combined_analysis['error']}")
                        # Fall back to technical only
                        tech_analysis = self.get_current_analysis()
                        if 'error' not in tech_analysis:
                            self._display_technical_only(tech_analysis)
                else:
                    # Technical analysis only for frequent updates
                    print("   📈 Technical analysis update...")
                    tech_analysis = self.get_current_analysis()
                    
                    if 'error' not in tech_analysis:
                        self._display_technical_only(tech_analysis)
                    else:
                        print(f"   ❌ Technical analysis error: {tech_analysis['error']}")
                
                # Wait for next update
                if datetime.now() < end_time:
                    await asyncio.sleep(tech_interval_seconds)
                    
            except Exception as e:
                logger.error(f"Error in combined monitoring: {e}")
                print(f"   ❌ Update error: {e}")
                await asyncio.sleep(tech_interval_seconds)
        
        print(f"\n✅ Combined monitoring completed after {duration_minutes} minutes ({update_count} updates)")
    
    def _display_combined_analysis(self, analysis: Dict[str, Any]):
        """Display combined technical and fundamental analysis"""
        
        combined_score = analysis.get('combined_score', 0)
        recommendation = analysis.get('recommendation', 'UNKNOWN')
        confidence_level = analysis.get('confidence_level', 'unknown')
        risk_level = analysis.get('risk_level', 'unknown')
        
        tech_analysis = analysis.get('technical_analysis', {})
        fund_analysis = analysis.get('fundamental_analysis', {})
        
        market_data = tech_analysis.get('market_data', {})
        tech_indicators = tech_analysis.get('technical_indicators', {})
        
        # Header with combined score
        score_emoji = \"🟢\" if combined_score > 10 else \"🔴\" if combined_score < -10 else \"🟡\"\n        confidence_emoji = \"💪\" if confidence_level == 'high' else \"👍\" if confidence_level == 'medium' else \"👌\"\n        risk_emoji = \"🔴\" if risk_level == 'high' else \"🟡\" if risk_level == 'medium' else \"🟢\"\n        \n        print(f\"\\n🎯 COMBINED ANALYSIS SCORE: {combined_score:.1f} {score_emoji}\")\n        print(f\"   📋 Recommendation: {recommendation} {confidence_emoji}\")\n        print(f\"   ⚠️  Risk Level: {risk_level.upper()} {risk_emoji}\")\n        \n        # Market data\n        price = market_data.get('current_price', 0)\n        change = market_data.get('change', 0)\n        change_pct = market_data.get('change_percent', 0)\n        \n        direction_emoji = \"🔴\" if change < 0 else \"🟢\" if change > 0 else \"⚫\"\n        print(f\"\\n💰 NIFTY: ₹{price:,.2f} {direction_emoji} ({change:+.2f}, {change_pct:+.2f}%)\")\n        \n        # Component scores\n        tech_score = analysis.get('technical_score', 0)\n        fund_score = analysis.get('fundamental_score', 0)\n        tech_weight = analysis.get('technical_weight', 0.6)\n        fund_weight = analysis.get('fundamental_weight', 0.4)\n        \n        tech_emoji = \"🟢\" if tech_score > 5 else \"🔴\" if tech_score < -5 else \"🟡\"\n        fund_emoji = \"🟢\" if fund_score > 5 else \"🔴\" if fund_score < -5 else \"🟡\"\n        \n        print(f\"\\n📊 COMPONENT ANALYSIS:\")\n        print(f\"   📈 Technical Score: {tech_score:.1f} {tech_emoji} (Weight: {tech_weight*100:.0f}%)\")\n        print(f\"   📰 Fundamental Score: {fund_score:.1f} {fund_emoji} (Weight: {fund_weight*100:.0f}%)\")\n        \n        # Key technical indicators\n        rsi = tech_indicators.get('rsi', 0)\n        support = tech_indicators.get('support', 0)\n        resistance = tech_indicators.get('resistance', 0)\n        \n        rsi_status = \"Overbought\" if rsi > 70 else \"Oversold\" if rsi < 30 else \"Normal\"\n        rsi_emoji = \"🔴\" if rsi > 70 or rsi < 30 else \"🟢\"\n        \n        print(f\"\\n📈 KEY TECHNICALS:\")\n        print(f\"   RSI: {rsi:.1f} ({rsi_status}) {rsi_emoji}\")\n        print(f\"   Support: ₹{support:,.2f} | Resistance: ₹{resistance:,.2f}\")\n        \n        # News summary\n        if 'error' not in fund_analysis:\n            articles_count = fund_analysis.get('articles_analyzed', 0)\n            sentiment = fund_analysis.get('overall_sentiment', 'unknown')\n            high_impact = fund_analysis.get('high_impact_events', 0)\n            \n            sentiment_emoji = \"🟢\" if sentiment == 'bullish' else \"🔴\" if sentiment == 'bearish' else \"🟡\"\n            \n            print(f\"\\n📰 NEWS ANALYSIS:\")\n            print(f\"   Articles: {articles_count} | Sentiment: {sentiment.upper()} {sentiment_emoji}\")\n            print(f\"   High Impact Events: {high_impact}\")\n            \n            # Key events\n            key_events = fund_analysis.get('key_events', [])\n            if key_events:\n                print(f\"\\n🚨 KEY EVENTS:\")\n                for i, event in enumerate(key_events[:3]):\n                    title = event.get('title', '')[:60]\n                    impact = event.get('impact', 'unknown')\n                    event_emoji = \"🟢\" if impact == 'bullish' else \"🔴\" if impact == 'bearish' else \"🟡\"\n                    print(f\"   {i+1}. {title}... {event_emoji}\")\n        \n        # Key insights\n        insights = analysis.get('key_insights', [])\n        if insights:\n            print(f\"\\n💡 KEY INSIGHTS:\")\n            for insight in insights[:3]:\n                print(f\"   • {insight}\")\n        \n        # Market regime\n        regime = analysis.get('market_regime', 'Unknown')\n        print(f\"\\n🏛️  Market Regime: {regime}\")\n        \n        # Risk factors\n        risks = analysis.get('risk_factors', [])\n        if risks:\n            print(f\"\\n⚠️  RISK FACTORS:\")\n            for risk in risks[:3]:\n                print(f\"   • {risk}\")\n    \n    def _display_technical_only(self, analysis: Dict[str, Any]):\n        \"\"\"Display technical-only analysis for frequent updates\"\"\"\n        \n        market_data = analysis.get('market_data', {})\n        indicators = analysis.get('technical_indicators', {})\n        trend = analysis.get('trend_analysis', {})\n        signals = analysis.get('trading_signals', {})\n        \n        # Price info\n        price = market_data.get('current_price', 0)\n        change = market_data.get('change', 0)\n        change_pct = market_data.get('change_percent', 0)\n        \n        direction_emoji = \"🔴\" if change < 0 else \"🟢\" if change > 0 else \"⚫\"\n        \n        print(f\"   💰 NIFTY: ₹{price:,.2f} {direction_emoji} ({change:+.2f}, {change_pct:+.2f}%)\")\n        \n        # Technical indicators\n        rsi = indicators.get('rsi', 0)\n        rsi_status = \"Overbought\" if rsi > 70 else \"Oversold\" if rsi < 30 else \"Normal\"\n        rsi_emoji = \"🔴\" if rsi > 70 or rsi < 30 else \"🟢\"\n        \n        # Trend and signals\n        trend_dir = trend.get('trend_direction', 'Unknown').upper()\n        trend_emoji = \"📈\" if trend_dir == 'BULLISH' else \"📉\" if trend_dir == 'BEARISH' else \"➡️\"\n        \n        action = signals.get('action', 'Unknown').upper()\n        action_emoji = \"🟢\" if action == 'BUY' else \"🔴\" if action == 'SELL' else \"🟡\"\n        \n        print(f\"   📊 RSI: {rsi:.1f} ({rsi_status}) {rsi_emoji} | Trend: {trend_dir} {trend_emoji}\")\n        print(f\"   🎯 Signal: {action} {action_emoji} ({signals.get('confidence', 0):.1f}%)\")\n    \n    async def start_monitoring(self, interval_seconds: int = 30, duration_minutes: int = 60):"
        """Start real-time monitoring of NIFTY with periodic updates"""
        
        print(f"🔄 Starting real-time NIFTY monitoring...")
        print(f"   Update interval: {interval_seconds} seconds")
        print(f"   Duration: {duration_minutes} minutes")
        print("-" * 50)
        
        end_time = datetime.now() + timedelta(minutes=duration_minutes)
        update_count = 0
        
        while datetime.now() < end_time:
            try:
                update_count += 1
                current_time = datetime.now().strftime("%H:%M:%S")
                
                print(f"\n⏰ Update #{update_count} at {current_time}")
                
                # Get fresh analysis
                analysis = self.get_current_analysis()
                
                if 'error' in analysis:
                    print(f"   ❌ Error: {analysis['error']}")
                else:
                    # Display key metrics
                    market_data = analysis.get('market_data', {})
                    indicators = analysis.get('technical_indicators', {})
                    trend = analysis.get('trend_analysis', {})
                    signals = analysis.get('trading_signals', {})
                    
                    price = market_data.get('current_price', 0)
                    change = market_data.get('change', 0)
                    change_pct = market_data.get('change_percent', 0)
                    rsi = indicators.get('rsi', 0)
                    
                    direction_emoji = "🔴" if change < 0 else "🟢" if change > 0 else "⚫"
                    trend_emoji = "📈" if trend.get('trend_direction') == 'bullish' else "📉" if trend.get('trend_direction') == 'bearish' else "➡️"
                    
                    print(f"   💰 NIFTY: ₹{price:,.2f} {direction_emoji} ({change:+.2f}, {change_pct:+.2f}%)")
                    print(f"   📊 RSI: {rsi:.1f} | Trend: {trend.get('trend_direction', 'Unknown').upper()} {trend_emoji}")
                    print(f"   🎯 Signal: {signals.get('action', 'Unknown').upper()} ({signals.get('confidence', 0):.1f}%)")
                
                # Wait for next update
                if datetime.now() < end_time:
                    await asyncio.sleep(interval_seconds)
                    
            except Exception as e:
                logger.error(f"Error in monitoring update: {e}")
                print(f"   ❌ Update error: {e}")
                await asyncio.sleep(interval_seconds)
        
        print(f"\n✅ Monitoring completed after {duration_minutes} minutes ({update_count} updates)")
    
    async def start_real_time_monitoring(self, interval_seconds: int = 30):
        """Start continuous real-time monitoring (runs indefinitely)"""
        
        print("🚀 Starting continuous NIFTY monitoring...")
        print("   Press Ctrl+C to stop")
        print("-" * 50)
        
        update_count = 0
        
        try:
            while True:
                update_count += 1
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                print(f"\n⏰ Update #{update_count} at {current_time}")
                
                # Get fresh analysis
                analysis = self.get_current_analysis()
                
                if 'error' in analysis:
                    print(f"   ❌ Error: {analysis['error']}")
                else:
                    # Display comprehensive data
                    self._display_monitoring_update(analysis)
                
                # Wait for next update
                await asyncio.sleep(interval_seconds)
                
        except KeyboardInterrupt:
            print(f"\n👋 Monitoring stopped by user after {update_count} updates")
        except Exception as e:
            logger.error(f"Error in continuous monitoring: {e}")
            print(f"❌ Monitoring failed: {e}")
    
    def _display_monitoring_update(self, analysis: Dict[str, Any]):
        """Display formatted monitoring update"""
        
        market_data = analysis.get('market_data', {})
        indicators = analysis.get('technical_indicators', {})
        trend = analysis.get('trend_analysis', {})
        signals = analysis.get('trading_signals', {})
        
        # Price info
        price = market_data.get('current_price', 0)
        change = market_data.get('change', 0)
        change_pct = market_data.get('change_percent', 0)
        volume = market_data.get('volume', 0)
        
        direction_emoji = "🔴" if change < 0 else "🟢" if change > 0 else "⚫"
        
        print(f"   💰 Price: ₹{price:,.2f} {direction_emoji} ({change:+.2f}, {change_pct:+.2f}%)")
        print(f"   📊 Volume: {volume:,}")
        
        # Technical indicators
        rsi = indicators.get('rsi', 0)
        support = indicators.get('support', 0)
        resistance = indicators.get('resistance', 0)
        
        rsi_status = "🔴 Overbought" if rsi > 70 else "🔴 Oversold" if rsi < 30 else "🟢 Normal"
        print(f"   🎯 RSI: {rsi:.1f} {rsi_status}")
        print(f"   📈 Support: ₹{support:,.2f} | Resistance: ₹{resistance:,.2f}")
        
        # Trend and signals
        trend_dir = trend.get('trend_direction', 'Unknown').upper()
        trend_emoji = "📈" if trend_dir == 'BULLISH' else "📉" if trend_dir == 'BEARISH' else "➡️"
        
        action = signals.get('action', 'Unknown').upper()
        action_emoji = "🟢" if action == 'BUY' else "🔴" if action == 'SELL' else "🟡"
        
        print(f"   📈 Trend: {trend_dir} {trend_emoji} ({trend.get('confidence', 0):.1f}%)")
        print(f"   🎯 Signal: {action} {action_emoji} ({signals.get('confidence', 0):.1f}%)")
        
        # Key alerts
        alerts = []
        if rsi > 70:
            alerts.append("RSI Overbought")
        elif rsi < 30:
            alerts.append("RSI Oversold")
        
        if change_pct > 2:
            alerts.append("Strong Upward Movement")
        elif change_pct < -2:
            alerts.append("Strong Downward Movement")
        
        if alerts:
            print(f"   🚨 Alerts: {', '.join(alerts)}")
    
    async def start_real_time_monitoring(self, interval_seconds: int = 60):
        """Start real-time monitoring with periodic updates"""
        
        self.monitoring = True
        logger.info("Starting real-time NIFTY monitoring...")
        
        try:
            while self.monitoring:
                print(f"\n{'='*60}")
                print(f"🇮🇳 REAL-TIME NIFTY 50 ANALYSIS - {datetime.now().strftime('%H:%M:%S')}")
                print(f"{'='*60}")
                
                analysis = self.get_current_analysis()
                
                if 'error' not in analysis:
                    self._print_analysis(analysis)
                else:
                    print(f"❌ Error: {analysis['error']}")
                
                print(f"\n⏰ Next update in {interval_seconds} seconds... (Press Ctrl+C to stop)")
                await asyncio.sleep(interval_seconds)
                
        except KeyboardInterrupt:
            print("\n\n⚠️ Monitoring stopped by user")
        except Exception as e:
            print(f"\n❌ Error in monitoring: {e}")
        finally:
            self.monitoring = False
    
    def stop_monitoring(self):
        """Stop real-time monitoring"""
        self.monitoring = False
    
    def _print_analysis(self, analysis: Dict[str, Any]):
        """Print formatted analysis"""
        
        market_data = analysis['market_data']
        indicators = analysis['technical_indicators']
        trend = analysis['trend_analysis']
        signals = analysis['trading_signals']
        
        # Market Data
        print(f"📊 MARKET DATA:")
        print(f"   Current Price: ₹{market_data['current_price']:.2f}")
        
        change_symbol = "📈" if market_data['change'] >= 0 else "📉"
        print(f"   Change: {change_symbol} {market_data['change']:+.2f} ({market_data['change_percent']:+.2f}%)")
        print(f"   Day Range: ₹{market_data['low_24h']:.2f} - ₹{market_data['high_24h']:.2f}")
        print(f"   Volume: {market_data['volume']:,}")
        
        # Technical Analysis
        print(f"\n🔍 TECHNICAL INDICATORS:")
        print(f"   RSI (14): {indicators['rsi']:.2f} {'(Overbought)' if indicators['rsi'] > 70 else '(Oversold)' if indicators['rsi'] < 30 else '(Neutral)'}")
        print(f"   MACD: {indicators['macd']:.4f} (Signal: {indicators['macd_signal']:.4f})")
        print(f"   Support: ₹{indicators['support']:.2f}")
        print(f"   Resistance: ₹{indicators['resistance']:.2f}")
        print(f"   20-SMA: ₹{indicators['sma_20']:.2f}")
        print(f"   50-SMA: ₹{indicators['sma_50']:.2f}")
        
        # Trend Analysis
        trend_emoji = {"bullish": "🐂", "bearish": "🐻", "neutral": "➡️"}
        strength_emoji = {"strong": "💪", "moderate": "👍", "weak": "👌"}
        
        print(f"\n📈 TREND ANALYSIS:")
        print(f"   Direction: {trend_emoji.get(trend['trend_direction'], '❓')} {trend['trend_direction'].title()}")
        print(f"   Strength: {strength_emoji.get(trend['trend_strength'], '❓')} {trend['trend_strength'].title()}")
        print(f"   Confidence: {trend['confidence']:.1%}")
        print(f"   Momentum: {trend['momentum'].title()}")
        
        # Trading Signals
        action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}
        
        print(f"\n🎯 TRADING SIGNALS:")
        print(f"   Action: {action_emoji.get(signals['action'], '❓')} {signals['action']}")
        print(f"   Confidence: {signals['confidence']:.1%}")
        
        if signals['action'] in ['BUY', 'SELL']:
            print(f"   Entry: ₹{signals['entry_price']:.2f}")
            print(f"   Target: ₹{signals['target_price']:.2f}")
            print(f"   Stop Loss: ₹{signals['stop_loss']:.2f}")
            print(f"   Risk:Reward = 1:{signals['risk_reward_ratio']}")
            print(f"   Position Size: {signals['position_size'].title()}")
            print(f"   Time Frame: {signals['time_frame'].replace('_', ' ').title()}")
        
        # Key Signals
        if trend['signals']:
            print(f"\n💡 KEY SIGNALS:")
            for signal in trend['signals'][:3]:
                print(f"   • {signal}")
        
        # LLM Insights
        if 'llm_insights' in analysis and 'error' not in analysis['llm_insights']:
            llm = analysis['llm_insights']
            print(f"\n🤖 AI INSIGHTS:")
            print(f"   Summary: {llm.get('market_summary', 'N/A')}")
            print(f"   Sentiment: {llm.get('investor_sentiment', 'N/A').title()}")
            
            if llm.get('recommendations'):
                print(f"   Recommendations:")
                for rec in llm['recommendations'][:2]:
                    print(f"   • {rec}")


def main():
    """Demo function for real-time NIFTY analysis"""
    
    print("🇮🇳 Real-Time NIFTY 50 Analysis Agent")
    print("=" * 50)
    
    try:
        # Try to initialize with Ollama LLM
        try:
            from llm_manager import OllamaLLMManager
            llm_manager = OllamaLLMManager(model_name="llama3.2:1b")
            print("✅ Ollama LLM integration enabled")
        except Exception as e:
            print(f"⚠️ Ollama not available: {e}")
            llm_manager = None
        
        # Initialize agent
        agent = RealTimeNiftyAgent(llm_manager=llm_manager)
        
        print("\n🔄 Fetching current NIFTY analysis...")
        analysis = agent.get_current_analysis()
        
        if 'error' in analysis:
            print(f"❌ Error: {analysis['error']}")
            return
        
        agent._print_analysis(analysis)
        
        # Ask user if they want real-time monitoring
        print(f"\n" + "="*50)
        choice = input("Start real-time monitoring? (y/n): ").lower().strip()
        
        if choice in ['y', 'yes']:
            print("\n🚀 Starting real-time monitoring...")
            print("Press Ctrl+C to stop monitoring")
            
            # Run async monitoring
            asyncio.run(agent.start_real_time_monitoring(interval_seconds=30))
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()