#!/usr/bin/env python3
"""
Clean version of Real-time NIFTY analysis with combined technical and fundamental analysis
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
from ta.utils import dropna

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
            return data
            
        except Exception as e:
            logger.error(f"Error fetching NIFTY data: {e}")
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
        """Get current NIFTY technical analysis"""
        
        # Get real-time data
        data = self.technical_analyzer.get_realtime_data(period="6mo", interval="1d")
        
        if data is None or data.empty:
            return {"error": "Unable to fetch real-time data"}
        
        # Calculate technical indicators
        indicators = self.technical_analyzer.calculate_technical_indicators(data)
        
        if 'error' in indicators:
            return {"error": indicators['error']}
        
        # Analyze trend
        trend_analysis = self._analyze_trend(indicators)
        
        # Generate trading signals
        trading_signals = self._generate_trading_signals(indicators, trend_analysis)
        
        # Compile analysis
        analysis = {
            'timestamp': indicators['timestamp'],
            'market_data': {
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
            positive_count = 0
            negative_count = 0
            
            # Analyze each news article
            for article in news_data[:10]:  # Limit to recent 10 articles
                try:
                    # Get sentiment
                    text = f"{article['title']} {article.get('summary', '')}"
                    sentiment = self.llm_manager.analyze_sentiment(text)
                    
                    if isinstance(sentiment, dict):
                        sentiments.append(sentiment)
                        
                        if sentiment.get('sentiment') == 'positive':
                            positive_count += 1
                        elif sentiment.get('sentiment') == 'negative':
                            negative_count += 1
                        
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
                total_count = len(sentiments)
                
                # Sentiment score (-100 to +100)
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
                total_count = 0
            
            return {
                'sentiment_score': round(sentiment_score, 2),
                'impact_score': round(impact_score, 2),
                'confidence': round(confidence, 2),
                'key_events': key_events[:5],
                'overall_sentiment': overall_sentiment,
                'articles_analyzed': total_count,
                'high_impact_events': high_impact_count,
                'positive_ratio': positive_count / max(total_count, 1) if total_count > 0 else 0,
                'negative_ratio': negative_count / max(total_count, 1) if total_count > 0 else 0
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
            insights.append("Technical and fundamental analysis are aligned")
        elif tech_score > fund_score + 20:
            insights.append("Technical analysis is more bullish than fundamentals")
        elif fund_score > tech_score + 20:
            insights.append("Fundamental analysis is more bullish than technicals")
        else:
            insights.append("Mixed signals between technical and fundamental analysis")
        
        # Score interpretation
        if combined_score > 50:
            insights.append("Strong bullish momentum across both analyses")
        elif combined_score < -50:
            insights.append("Strong bearish momentum across both analyses")
        elif abs(combined_score) < 5:
            insights.append("Market is in equilibrium with mixed signals")
        
        # Confidence assessment
        confidence_diff = abs(tech_score - fund_score)
        if confidence_diff > 40:
            insights.append("High divergence - proceed with caution")
        elif confidence_diff < 10:
            insights.append("High confidence - strong signal alignment")
        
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
            risks.append("Extremely overbought conditions")
        elif rsi < 25:
            risks.append("Extremely oversold conditions")
        
        volatility = tech_indicators.get('volatility', 0)
        if volatility > 30:
            risks.append("High market volatility")
        
        volume_ratio = tech_indicators.get('volume_ratio', 1)
        if volume_ratio < 0.5:
            risks.append("Low trading volume - liquidity concerns")
        elif volume_ratio > 2:
            risks.append("Unusually high volume - potential reversal")
        
        # Fundamental risks
        high_impact_events = fund_analysis.get('high_impact_events', 0)
        if high_impact_events > 3:
            risks.append("Multiple high-impact news events")
        
        negative_ratio = fund_analysis.get('negative_ratio', 0)
        if negative_ratio > 0.7:
            risks.append("Predominantly negative news sentiment")
        
        if not risks:
            risks.append("No major risk factors identified")
        
        return risks
    
    def _analyze_trend(self, indicators: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze market trend based on technical indicators"""
        
        try:
            signals = []
            trend_strength = 0
            
            current_price = indicators.get('current_price', 0)
            sma_20 = indicators.get('sma_20', current_price)
            sma_50 = indicators.get('sma_50', current_price)
            rsi = indicators.get('rsi', 50)
            macd = indicators.get('macd', 0)
            macd_signal = indicators.get('macd_signal', 0)
            
            # Price vs Moving Averages
            if current_price > sma_20 > sma_50:
                signals.append("Price above SMA 20 and 50 - Strong bullish")
                trend_strength += 3
            elif current_price > sma_20:
                signals.append("Price above SMA 20 - Short-term bullish")
                trend_strength += 1
            elif current_price < sma_20 < sma_50:
                signals.append("Price below SMA 20 and 50 - Strong bearish")
                trend_strength -= 3
            elif current_price < sma_20:
                signals.append("Price below SMA 20 - Short-term bearish")
                trend_strength -= 1
            
            # RSI Analysis
            if rsi > 70:
                signals.append(f"RSI overbought at {rsi:.2f}")
                trend_strength -= 1
            elif rsi < 30:
                signals.append(f"RSI oversold at {rsi:.2f}")
                trend_strength += 1
            else:
                signals.append(f"RSI neutral at {rsi:.2f}")
            
            # MACD Analysis
            if macd > macd_signal:
                signals.append("MACD bullish crossover")
                trend_strength += 1
            else:
                signals.append("MACD bearish crossover")
                trend_strength -= 1
            
            # Determine overall trend
            if trend_strength >= 2:
                trend_direction = "bullish"
                momentum = "strong"
            elif trend_strength >= 1:
                trend_direction = "bullish"
                momentum = "moderate"
            elif trend_strength <= -2:
                trend_direction = "bearish"
                momentum = "strong"
            elif trend_strength <= -1:
                trend_direction = "bearish"
                momentum = "moderate"
            else:
                trend_direction = "neutral"
                momentum = "weak"
            
            # Calculate confidence
            confidence = min(abs(trend_strength) * 20, 95)
            
            return {
                "trend_direction": trend_direction,
                "trend_strength": momentum,
                "confidence": confidence,
                "momentum": momentum,
                "signals": signals[:5]  # Limit to top 5 signals
            }
            
        except Exception as e:
            logger.error(f"Error in trend analysis: {e}")
            return {
                "trend_direction": "unknown",
                "trend_strength": "unknown",
                "confidence": 0,
                "momentum": "unknown",
                "signals": [f"Error in analysis: {str(e)}"]
            }
    
    def _generate_trading_signals(self, indicators: Dict[str, Any], trend_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate trading signals based on technical analysis"""
        
        try:
            current_price = indicators.get('current_price', 0)
            rsi = indicators.get('rsi', 50)
            support = indicators.get('support', current_price * 0.95)
            resistance = indicators.get('resistance', current_price * 1.05)
            trend_direction = trend_analysis.get('trend_direction', 'neutral')
            trend_confidence = trend_analysis.get('confidence', 0)
            
            # Signal generation logic
            signal_strength = 0
            reasoning = []
            
            # RSI-based signals
            if rsi < 30:
                signal_strength += 2
                reasoning.append("RSI oversold - potential buy signal")
            elif rsi > 70:
                signal_strength -= 2
                reasoning.append("RSI overbought - potential sell signal")
            
            # Trend-based signals
            if trend_direction == "bullish":
                signal_strength += 1
                reasoning.append("Bullish trend supports buying")
            elif trend_direction == "bearish":
                signal_strength -= 1
                reasoning.append("Bearish trend supports selling")
            
            # Support/Resistance signals
            if current_price <= support * 1.02:  # Near support
                signal_strength += 1
                reasoning.append("Price near support level")
            elif current_price >= resistance * 0.98:  # Near resistance
                signal_strength -= 1
                reasoning.append("Price near resistance level")
            
            # Determine action
            if signal_strength >= 2:
                action = "BUY"
                confidence = min(trend_confidence + 20, 90)
                entry_price = current_price
                target_price = resistance
                stop_loss = support
            elif signal_strength <= -2:
                action = "SELL"
                confidence = min(trend_confidence + 20, 90)
                entry_price = current_price
                target_price = support
                stop_loss = resistance
            else:
                action = "HOLD"
                confidence = max(50, trend_confidence)
                entry_price = current_price
                target_price = current_price
                stop_loss = current_price
            
            # Risk/Reward calculation
            if action in ["BUY", "SELL"]:
                risk = abs(entry_price - stop_loss)
                reward = abs(target_price - entry_price)
                risk_reward_ratio = reward / risk if risk > 0 else 0
            else:
                risk_reward_ratio = 0
            
            return {
                "action": action,
                "confidence": round(confidence, 1),
                "entry_price": round(entry_price, 2),
                "target_price": round(target_price, 2),
                "stop_loss": round(stop_loss, 2),
                "risk_reward_ratio": round(risk_reward_ratio, 2),
                "position_size": "1-2% of portfolio",
                "time_frame": "Short to medium term",
                "reasoning": reasoning[:3]  # Top 3 reasons
            }
            
        except Exception as e:
            logger.error(f"Error generating trading signals: {e}")
            return {
                "action": "HOLD",
                "confidence": 0,
                "entry_price": 0,
                "target_price": 0,
                "stop_loss": 0,
                "risk_reward_ratio": 0,
                "position_size": "No position",
                "time_frame": "Unknown",
                "reasoning": [f"Error in signal generation: {str(e)}"]
            }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    async def test():
        from llm_manager import LLMManagerFactory, LLMProvider
        llm_manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
        agent = RealTimeNiftyAgent(llm_manager)
        
        # Test combined analysis
        print("Testing combined analysis...")
        result = await agent.get_combined_analysis()
        print(f"Combined Score: {result.get('combined_score', 'Error')}")
        print(f"Recommendation: {result.get('recommendation', 'Error')}")
    
    asyncio.run(test())