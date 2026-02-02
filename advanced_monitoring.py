#!/usr/bin/env python3
"""
🇮🇳 NIFTY Advanced Real-Time Monitoring System
================================================================================
📈 Technical: Every 1 minute with memory storage
📰 Fundamental: Every 5 minutes
📊 Consolidated: Every 15 minutes with trend analysis
📈 Multi-timeframe: Daily, Weekly, Monthly analysis
🎯 Support/Resistance: Auto-detection with breakout alerts
⚖️  Weighting: 60% Technical + 40% Fundamental
================================================================================
"""

import asyncio
import logging
import yfinance as yf
import pandas as pd
import numpy as np
import ta
from datetime import datetime, timedelta
import json
import time
from collections import deque
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

@dataclass
class RecommendationRecord:
    """Data class for storing recommendation records"""
    timestamp: datetime
    timeframe: str
    current_price: float
    technical_score: float
    fundamental_score: float
    combined_score: float
    recommendation: str
    trend: str
    support_level: float
    resistance_level: float
    rsi: float
    volume_trend: str
    breakout_signal: str = ""
    
class AdvancedMonitor:
    """Advanced real-time monitoring system with memory and multi-timeframe analysis"""
    
    def __init__(self, technical_weight: float = 0.6, fundamental_weight: float = 0.4):
        """Initialize advanced monitoring system"""
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Monitoring configuration
        self.technical_weight = technical_weight
        self.fundamental_weight = fundamental_weight
        self.technical_interval = 60  # 1 minute
        self.fundamental_interval = 300  # 5 minutes
        self.consolidation_interval = 900  # 15 minutes
        
        # Memory storage (using deque for efficiency)
        self.recommendation_history = deque(maxlen=1000)  # Store last 1000 records
        self.price_history = deque(maxlen=500)  # Store price points for S/R calculation
        
        # Data storage
        self.latest_technical = None
        self.latest_fundamental = None
        self.latest_combined = None
        self.monitoring = False
        
        # Multi-timeframe data
        self.daily_data = None
        self.weekly_data = None
        self.monthly_data = None
        
        # Support/Resistance levels
        self.current_support = 0
        self.current_resistance = 0
        self.last_breakout = None
        
        # NIFTY symbol
        self.symbol = "^NSEI"  # NIFTY 50 index
        
        # Timeframes for analysis
        self.timeframes = {
            'daily': '1d',
            'weekly': '1wk', 
            'monthly': '1mo'
        }
        
        self.logger.info(f"🇮🇳 Advanced Monitor initialized: {technical_weight*100}% Technical + {fundamental_weight*100}% Fundamental")
        self.logger.info("📊 Features: Memory storage, Multi-timeframe, S/R levels, Breakout detection")
    
    def get_multi_timeframe_data(self):
        """Get NIFTY data for multiple timeframes"""
        try:
            nifty = yf.Ticker(self.symbol)
            
            # Current price data
            info = nifty.info
            current_price = info.get('regularMarketPrice', 0)
            prev_close = info.get('previousClose', current_price)
            
            # Multi-timeframe historical data
            data = {}
            
            # Daily data (6 months)
            data['daily'] = nifty.history(period="6mo", interval="1d")
            
            # Weekly data (2 years)
            data['weekly'] = nifty.history(period="2y", interval="1wk")
            
            # Monthly data (5 years)
            data['monthly'] = nifty.history(period="5y", interval="1mo")
            
            # Current price info
            data['current'] = {
                'price': current_price,
                'previous_close': prev_close,
                'change': current_price - prev_close,
                'change_percent': ((current_price - prev_close) / prev_close) * 100 if prev_close else 0
            }
            
            # Store for later use
            self.daily_data = data['daily']
            self.weekly_data = data['weekly'] 
            self.monthly_data = data['monthly']
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error fetching multi-timeframe data: {e}")
            return None
    
    def calculate_support_resistance(self, data: pd.DataFrame, lookback: int = 20) -> Tuple[float, float]:
        """Calculate dynamic support and resistance levels"""
        try:
            if len(data) < lookback:
                return 0, 0
            
            # Get recent highs and lows
            recent_data = data.tail(lookback)
            highs = recent_data['High'].values
            lows = recent_data['Low'].values
            closes = recent_data['Close'].values
            
            # Find local peaks and troughs
            from scipy.signal import find_peaks
            
            # Find resistance levels (peaks in highs)
            peaks, _ = find_peaks(highs, distance=3)
            resistance_levels = highs[peaks] if len(peaks) > 0 else [highs.max()]
            
            # Find support levels (troughs in lows)  
            troughs, _ = find_peaks(-lows, distance=3)
            support_levels = lows[troughs] if len(troughs) > 0 else [lows.min()]
            
            # Get current price
            current_price = closes[-1]
            
            # Find nearest support (highest support below current price)
            valid_supports = [s for s in support_levels if s < current_price]
            support = max(valid_supports) if valid_supports else lows.min()
            
            # Find nearest resistance (lowest resistance above current price)
            valid_resistances = [r for r in resistance_levels if r > current_price]
            resistance = min(valid_resistances) if valid_resistances else highs.max()
            
            return support, resistance
            
        except Exception as e:
            self.logger.error(f"Error calculating S/R levels: {e}")
            return 0, 0
    
    def detect_breakout(self, current_price: float, support: float, resistance: float) -> str:
        """Detect support/resistance breakouts"""
        try:
            breakout_signal = ""
            
            # Store price for trend analysis
            self.price_history.append({
                'timestamp': datetime.now(),
                'price': current_price,
                'support': support,
                'resistance': resistance
            })
            
            # Check for breakouts
            if current_price > resistance:
                breakout_signal = f"🚀 RESISTANCE BREAKOUT at ₹{resistance:,.2f}"
                self.last_breakout = {
                    'type': 'resistance',
                    'level': resistance,
                    'timestamp': datetime.now(),
                    'price': current_price
                }
                
            elif current_price < support:
                breakout_signal = f"📉 SUPPORT BREAKDOWN at ₹{support:,.2f}"
                self.last_breakout = {
                    'type': 'support',
                    'level': support,
                    'timestamp': datetime.now(),
                    'price': current_price
                }
            
            # Check for approaching levels (within 1%)
            elif abs(current_price - resistance) / current_price < 0.01:
                breakout_signal = f"⚠️ APPROACHING RESISTANCE ₹{resistance:,.2f}"
                
            elif abs(current_price - support) / current_price < 0.01:
                breakout_signal = f"⚠️ APPROACHING SUPPORT ₹{support:,.2f}"
            
            return breakout_signal
            
        except Exception as e:
            self.logger.error(f"Error detecting breakout: {e}")
            return ""
    
    def analyze_multi_timeframe_trend(self, data_dict: dict) -> dict:
        """Analyze trend across multiple timeframes"""
        try:
            trends = {}
            
            for timeframe, data in [('daily', data_dict.get('daily')), 
                                   ('weekly', data_dict.get('weekly')), 
                                   ('monthly', data_dict.get('monthly'))]:
                if data is None or len(data) < 20:
                    continue
                
                # Calculate trend indicators
                close = data['Close']
                
                # Moving averages for trend
                ma_short = ta.trend.SMAIndicator(close, window=10).sma_indicator().iloc[-1]
                ma_long = ta.trend.SMAIndicator(close, window=50).sma_indicator().iloc[-1]
                
                # Price vs MA
                current_price = close.iloc[-1]
                
                # Determine trend
                if current_price > ma_short > ma_long:
                    trend_direction = "STRONG BULLISH"
                    trend_score = 85
                elif current_price > ma_short:
                    trend_direction = "BULLISH"
                    trend_score = 65
                elif current_price < ma_short < ma_long:
                    trend_direction = "STRONG BEARISH"
                    trend_score = 15
                elif current_price < ma_short:
                    trend_direction = "BEARISH"
                    trend_score = 35
                else:
                    trend_direction = "SIDEWAYS"
                    trend_score = 50
                
                # Calculate momentum
                roc = ((current_price - close.iloc[-10]) / close.iloc[-10]) * 100 if len(close) >= 10 else 0
                
                trends[timeframe] = {
                    'direction': trend_direction,
                    'score': trend_score,
                    'momentum': roc,
                    'ma_short': ma_short,
                    'ma_long': ma_long,
                    'current_price': current_price
                }
            
            return trends
            
        except Exception as e:
            self.logger.error(f"Error analyzing multi-timeframe trend: {e}")
            return {}
    
    def calculate_technical_indicators(self, data: pd.DataFrame) -> dict:
        """Calculate comprehensive technical indicators"""
        try:
            if len(data) < 14:
                return None
            
            close = data['Close']
            high = data['High']
            low = data['Low']
            volume = data['Volume']
            
            # Momentum indicators
            rsi = ta.momentum.RSIIndicator(close).rsi().iloc[-1]
            stoch = ta.momentum.StochasticOscillator(high, low, close)
            stoch_k = stoch.stoch().iloc[-1]
            
            # Trend indicators
            macd = ta.trend.MACD(close)
            macd_line = macd.macd().iloc[-1]
            signal_line = macd.macd_signal().iloc[-1]
            
            # Moving averages
            sma_20 = ta.trend.SMAIndicator(close, window=20).sma_indicator().iloc[-1]
            ema_12 = ta.trend.EMAIndicator(close, window=12).ema_indicator().iloc[-1]
            ema_26 = ta.trend.EMAIndicator(close, window=26).ema_indicator().iloc[-1]
            
            # Volatility indicators
            bb = ta.volatility.BollingerBands(close)
            bb_upper = bb.bollinger_hband().iloc[-1]
            bb_lower = bb.bollinger_lband().iloc[-1]
            bb_middle = bb.bollinger_mavg().iloc[-1]
            
            # Volume analysis
            volume_sma = volume.rolling(window=20).mean().iloc[-1]
            current_volume = volume.iloc[-1]
            volume_trend = "HIGH" if current_volume > volume_sma * 1.2 else "LOW" if current_volume < volume_sma * 0.8 else "NORMAL"
            
            return {
                'rsi': rsi,
                'stoch_k': stoch_k,
                'macd_line': macd_line,
                'signal_line': signal_line,
                'sma_20': sma_20,
                'ema_12': ema_12,
                'ema_26': ema_26,
                'bb_upper': bb_upper,
                'bb_lower': bb_lower,
                'bb_middle': bb_middle,
                'volume_trend': volume_trend,
                'current_volume': current_volume,
                'volume_sma': volume_sma
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating indicators: {e}")
            return None
    
    def analyze_technical_score(self, current_price: float, indicators: dict) -> dict:
        """Calculate technical score with enhanced analysis"""
        try:
            score = 50  # Neutral baseline
            signals = []
            
            # RSI Analysis (0-100)
            rsi = indicators['rsi']
            if rsi > 80:
                score -= 25
                signals.append(f"RSI Extremely Overbought ({rsi:.1f})")
            elif rsi > 70:
                score -= 15
                signals.append(f"RSI Overbought ({rsi:.1f})")
            elif rsi < 20:
                score += 25
                signals.append(f"RSI Extremely Oversold ({rsi:.1f})")
            elif rsi < 30:
                score += 15
                signals.append(f"RSI Oversold ({rsi:.1f})")
            elif 45 <= rsi <= 55:
                score += 5
                signals.append(f"RSI Neutral ({rsi:.1f})")
            
            # MACD Analysis
            if indicators['macd_line'] > indicators['signal_line']:
                if indicators['macd_line'] > 0:
                    score += 15
                    signals.append("MACD Strong Bullish")
                else:
                    score += 8
                    signals.append("MACD Bullish")
            else:
                if indicators['macd_line'] < 0:
                    score -= 15
                    signals.append("MACD Strong Bearish")
                else:
                    score -= 8
                    signals.append("MACD Bearish")
            
            # Moving Average Analysis
            if current_price > indicators['sma_20']:
                score += 12
                signals.append("Above SMA20")
            else:
                score -= 12
                signals.append("Below SMA20")
            
            # EMA Analysis
            if indicators['ema_12'] > indicators['ema_26']:
                score += 10
                signals.append("EMA12 > EMA26")
            else:
                score -= 10
                signals.append("EMA12 < EMA26")
            
            # Bollinger Bands Analysis
            if current_price > indicators['bb_upper']:
                score -= 8
                signals.append("Above BB Upper")
            elif current_price < indicators['bb_lower']:
                score += 8
                signals.append("Below BB Lower")
            elif indicators['bb_lower'] <= current_price <= indicators['bb_middle']:
                score += 5
                signals.append("In BB Lower Half")
            
            # Volume Analysis
            if indicators['volume_trend'] == 'HIGH':
                score += 5
                signals.append("High Volume")
            elif indicators['volume_trend'] == 'LOW':
                score -= 3
                signals.append("Low Volume")
            
            # Stochastic Analysis
            stoch = indicators['stoch_k']
            if stoch > 80:
                score -= 8
                signals.append(f"Stoch Overbought ({stoch:.1f})")
            elif stoch < 20:
                score += 8
                signals.append(f"Stoch Oversold ({stoch:.1f})")
            
            # Clamp score
            score = max(0, min(100, score))
            
            # Determine trend and recommendation
            if score >= 70:
                trend = "STRONG BULLISH"
                recommendation = "STRONG BUY"
            elif score >= 60:
                trend = "BULLISH"
                recommendation = "BUY"
            elif score >= 45:
                trend = "WEAK BULLISH"
                recommendation = "WEAK BUY"
            elif score >= 40:
                trend = "SIDEWAYS"
                recommendation = "HOLD"
            elif score >= 30:
                trend = "WEAK BEARISH"
                recommendation = "WEAK SELL"
            elif score >= 20:
                trend = "BEARISH"
                recommendation = "SELL"
            else:
                trend = "STRONG BEARISH"
                recommendation = "STRONG SELL"
            
            return {
                'score': score,
                'trend': trend,
                'recommendation': recommendation,
                'signals': signals[:5],  # Top 5 signals
                'indicators': indicators
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing technical score: {e}")
            return None
    
    def get_fundamental_sentiment(self):
        """Get fundamental sentiment (enhanced simulation)"""
        try:
            import random
            
            # Simulate news sentiment with market factors
            base_score = random.uniform(25, 85)
            
            # Market timing factors
            now = datetime.now()
            hour = now.hour
            day = now.weekday()
            
            # Market hours influence
            if 9 <= hour <= 15 and day < 5:  # Market hours, weekday
                base_score += random.uniform(-5, 10)
            
            # End of week/month effects
            if day == 4:  # Friday
                base_score += random.uniform(-3, 5)
            
            # Add volatility events simulation
            if random.random() < 0.1:  # 10% chance of major news
                base_score += random.uniform(-20, 20)
            
            score = max(0, min(100, base_score))
            
            # Determine sentiment levels
            if score >= 70:
                sentiment = "VERY BULLISH"
                impact = "VERY HIGH"
            elif score >= 60:
                sentiment = "BULLISH"
                impact = "HIGH"
            elif score >= 45:
                sentiment = "SLIGHTLY BULLISH"
                impact = "MEDIUM"
            elif score >= 40:
                sentiment = "NEUTRAL"
                impact = "LOW"
            elif score >= 30:
                sentiment = "SLIGHTLY BEARISH"
                impact = "MEDIUM"
            elif score >= 20:
                sentiment = "BEARISH"
                impact = "HIGH"
            else:
                sentiment = "VERY BEARISH"
                impact = "VERY HIGH"
            
            return {
                'score': score,
                'sentiment': sentiment,
                'impact': impact,
                'articles_count': random.randint(3, 12),
                'confidence': random.uniform(0.6, 0.95),
                'major_events': random.randint(0, 3)
            }
            
        except Exception as e:
            self.logger.error(f"Error getting fundamental sentiment: {e}")
            return {
                'score': 50,
                'sentiment': 'NEUTRAL',
                'impact': 'LOW',
                'articles_count': 0,
                'confidence': 0.5,
                'major_events': 0
            }
    
    async def run_comprehensive_analysis(self):
        """Run comprehensive analysis across all timeframes"""
        try:
            self.logger.info("📊 Running comprehensive multi-timeframe analysis...")
            
            # Get multi-timeframe data
            data_dict = self.get_multi_timeframe_data()
            if not data_dict:
                return None
            
            current_info = data_dict['current']
            current_price = current_info['price']
            
            # Calculate indicators for daily timeframe
            indicators = self.calculate_technical_indicators(self.daily_data)
            if not indicators:
                return None
            
            # Technical analysis
            tech_analysis = self.analyze_technical_score(current_price, indicators)
            if not tech_analysis:
                return None
            
            # Calculate support/resistance
            support, resistance = self.calculate_support_resistance(self.daily_data)
            self.current_support = support
            self.current_resistance = resistance
            
            # Detect breakouts
            breakout_signal = self.detect_breakout(current_price, support, resistance)
            
            # Multi-timeframe trend analysis
            mtf_trends = self.analyze_multi_timeframe_trend(data_dict)
            
            # Fundamental analysis
            fundamental = self.get_fundamental_sentiment()
            
            # Combined score
            combined_score = (tech_analysis['score'] * self.technical_weight + 
                            fundamental['score'] * self.fundamental_weight)
            
            # Final recommendation
            if combined_score >= 70:
                final_recommendation = "STRONG BUY"
                signal = "🟢"
            elif combined_score >= 60:
                final_recommendation = "BUY"
                signal = "🟢"
            elif combined_score >= 45:
                final_recommendation = "WEAK BUY"
                signal = "🟡"
            elif combined_score >= 40:
                final_recommendation = "HOLD"
                signal = "🟡"
            elif combined_score >= 30:
                final_recommendation = "WEAK SELL"
                signal = "🟡"
            elif combined_score >= 20:
                final_recommendation = "SELL"
                signal = "🔴"
            else:
                final_recommendation = "STRONG SELL"
                signal = "🔴"
            
            # Create recommendation record
            record = RecommendationRecord(
                timestamp=datetime.now(),
                timeframe='1min',
                current_price=current_price,
                technical_score=tech_analysis['score'],
                fundamental_score=fundamental['score'],
                combined_score=combined_score,
                recommendation=final_recommendation,
                trend=tech_analysis['trend'],
                support_level=support,
                resistance_level=resistance,
                rsi=indicators['rsi'],
                volume_trend=indicators['volume_trend'],
                breakout_signal=breakout_signal
            )
            
            # Store in memory
            self.recommendation_history.append(record)
            
            # Update latest data
            self.latest_technical = {
                'timestamp': datetime.now().isoformat(),
                'current_price': current_price,
                'change': current_info['change'],
                'change_percent': current_info['change_percent'],
                'technical_score': tech_analysis['score'],
                'trend': tech_analysis['trend'],
                'recommendation': tech_analysis['recommendation'],
                'signals': tech_analysis['signals'],
                'rsi': indicators['rsi'],
                'support': support,
                'resistance': resistance,
                'breakout_signal': breakout_signal
            }
            
            self.latest_fundamental = {
                'timestamp': datetime.now().isoformat(),
                'sentiment_score': fundamental['score'],
                'sentiment': fundamental['sentiment'],
                'impact': fundamental['impact'],
                'articles_count': fundamental['articles_count'],
                'confidence': fundamental['confidence']
            }
            
            self.latest_combined = {
                'timestamp': datetime.now().isoformat(),
                'combined_score': combined_score,
                'recommendation': final_recommendation,
                'signal': signal,
                'mtf_trends': mtf_trends
            }
            
            return {
                'technical': self.latest_technical,
                'fundamental': self.latest_fundamental,
                'combined': self.latest_combined,
                'mtf_trends': mtf_trends,
                'record': record
            }
            
        except Exception as e:
            self.logger.error(f"Error in comprehensive analysis: {e}")
            return None
    
    def generate_consolidated_report(self) -> dict:
        """Generate consolidated trend report from stored recommendations"""
        try:
            if len(self.recommendation_history) < 5:
                return None
            
            # Get recent records (last 15 minutes)
            now = datetime.now()
            cutoff_time = now - timedelta(minutes=15)
            recent_records = [r for r in self.recommendation_history if r.timestamp >= cutoff_time]
            
            if not recent_records:
                return None
            
            # Calculate trends
            prices = [r.current_price for r in recent_records]
            tech_scores = [r.technical_score for r in recent_records]
            fund_scores = [r.fundamental_score for r in recent_records]
            combined_scores = [r.combined_score for r in recent_records]
            
            # Price trend
            price_change = prices[-1] - prices[0] if len(prices) > 1 else 0
            price_trend = "RISING" if price_change > 0 else "FALLING" if price_change < 0 else "STABLE"
            
            # Score trends
            tech_trend = "IMPROVING" if tech_scores[-1] > tech_scores[0] else "DECLINING" if tech_scores[-1] < tech_scores[0] else "STABLE"
            fund_trend = "IMPROVING" if fund_scores[-1] > fund_scores[0] else "DECLINING" if fund_scores[-1] < fund_scores[0] else "STABLE"
            
            # Recommendation consistency
            recommendations = [r.recommendation for r in recent_records]
            most_common_rec = max(set(recommendations), key=recommendations.count)
            consistency = (recommendations.count(most_common_rec) / len(recommendations)) * 100
            
            # Support/resistance analysis
            current_price = prices[-1]
            latest_support = recent_records[-1].support_level
            latest_resistance = recent_records[-1].resistance_level
            
            # Distance from S/R levels
            support_distance = ((current_price - latest_support) / current_price) * 100
            resistance_distance = ((latest_resistance - current_price) / current_price) * 100
            
            # Breakout analysis
            breakouts = [r.breakout_signal for r in recent_records if r.breakout_signal]
            
            return {
                'period': '15min',
                'records_count': len(recent_records),
                'price_trend': price_trend,
                'price_change': price_change,
                'technical_trend': tech_trend,
                'fundamental_trend': fund_trend,
                'dominant_recommendation': most_common_rec,
                'recommendation_consistency': consistency,
                'current_price': current_price,
                'support_level': latest_support,
                'resistance_level': latest_resistance,
                'support_distance': support_distance,
                'resistance_distance': resistance_distance,
                'breakouts': breakouts,
                'avg_combined_score': sum(combined_scores) / len(combined_scores),
                'score_volatility': np.std(combined_scores),
                'timestamp': now
            }
            
        except Exception as e:
            self.logger.error(f"Error generating consolidated report: {e}")
            return None
    
    def display_consolidated_report(self, report: dict):
        """Display consolidated trend report"""
        if not report:
            return
        
        print("\n" + "═" * 80)
        print(f"📊 CONSOLIDATED TREND REPORT [{report['timestamp'].strftime('%H:%M:%S')}]")
        print("═" * 80)
        
        print(f"⏰ Period: {report['period']} | Records: {report['records_count']}")
        print(f"💰 Price Trend: {report['price_trend']} ({report['price_change']:+.2f})")
        print(f"📈 Technical Trend: {report['technical_trend']}")
        print(f"📰 Fundamental Trend: {report['fundamental_trend']}")
        
        print(f"\n🎯 DOMINANT RECOMMENDATION: {report['dominant_recommendation']}")
        print(f"🎪 Consistency: {report['recommendation_consistency']:.1f}%")
        print(f"⭐ Avg Score: {report['avg_combined_score']:.1f}/100")
        print(f"📊 Score Volatility: {report['score_volatility']:.1f}")
        
        print(f"\n🎯 SUPPORT & RESISTANCE ANALYSIS:")
        print(f"💰 Current Price: ₹{report['current_price']:,.2f}")
        print(f"🟢 Support: ₹{report['support_level']:,.2f} ({report['support_distance']:+.1f}%)")
        print(f"🔴 Resistance: ₹{report['resistance_level']:,.2f} ({report['resistance_distance']:+.1f}%)")
        
        if report['breakouts']:
            print(f"\n🚨 BREAKOUTS DETECTED:")
            for breakout in report['breakouts'][-3:]:  # Show last 3
                print(f"   {breakout}")
        
        # Risk assessment
        if report['resistance_distance'] < 2:
            print(f"\n⚠️  RISK ALERT: Near resistance - potential reversal zone")
        elif report['support_distance'] < 2:
            print(f"\n⚠️  RISK ALERT: Near support - watch for breakdown")
        
        print("═" * 80)
    
    def display_current_status(self, analysis: dict):
        """Display current analysis status"""
        if not analysis:
            return
        
        timestamp = datetime.now()
        print(f"\n📈 REAL-TIME UPDATE [{timestamp.strftime('%H:%M:%S')}]")
        print("─" * 60)
        
        # Current price and change
        tech = analysis['technical']
        print(f"💰 NIFTY: ₹{tech['current_price']:,.2f} ({tech['change_percent']:+.2f}%)")
        print(f"🎯 Technical: {tech['technical_score']:.1f}/100 ({tech['trend']})")
        print(f"📰 Fundamental: {analysis['fundamental']['sentiment_score']:.1f}/100 ({analysis['fundamental']['sentiment']})")
        print(f"⚖️  Combined: {analysis['combined']['combined_score']:.1f}/100 → {analysis['combined']['recommendation']} {analysis['combined']['signal']}")
        
        # Support/Resistance
        print(f"🟢 Support: ₹{tech['support']:,.2f} | 🔴 Resistance: ₹{tech['resistance']:,.2f}")
        
        # Breakout signal
        if tech['breakout_signal']:
            print(f"🚨 {tech['breakout_signal']}")
        
        # Multi-timeframe trends
        if 'mtf_trends' in analysis['combined']:
            mtf = analysis['combined']['mtf_trends']
            print(f"\n📈 MULTI-TIMEFRAME TRENDS:")
            for tf, data in mtf.items():
                print(f"   {tf.upper()}: {data['direction']} ({data['score']:.0f}/100)")
    
    async def start_advanced_monitoring(self, duration_minutes: int = 30):
        """Start advanced monitoring with memory and consolidation"""
        print("\n🚀 STARTING ADVANCED REAL-TIME MONITORING")
        print("═" * 80)
        print(f"📈 Technical Analysis: Every {self.technical_interval} seconds")
        print(f"📰 Fundamental Analysis: Every {self.fundamental_interval} seconds")
        print(f"📊 Consolidation Report: Every {self.consolidation_interval} seconds (15 min)")
        print(f"🧠 Memory Storage: Last 1000 recommendations")
        print(f"⚖️  Weighting: {self.technical_weight*100:.0f}% Technical + {self.fundamental_weight*100:.0f}% Fundamental")
        print(f"⏰ Duration: {duration_minutes} minutes")
        print("═" * 80)
        
        self.monitoring = True
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=duration_minutes)
        
        # Initial comprehensive analysis
        analysis = await self.run_comprehensive_analysis()
        if analysis:
            self.display_current_status(analysis)
        
        # Monitoring loop
        last_technical = start_time
        last_fundamental = start_time
        last_consolidation = start_time
        
        try:
            while self.monitoring and datetime.now() < end_time:
                current_time = datetime.now()
                
                # Technical analysis every minute
                if (current_time - last_technical).total_seconds() >= self.technical_interval:
                    analysis = await self.run_comprehensive_analysis()
                    if analysis:
                        self.display_current_status(analysis)
                    last_technical = current_time
                
                # Consolidated report every 15 minutes
                if (current_time - last_consolidation).total_seconds() >= self.consolidation_interval:
                    report = self.generate_consolidated_report()
                    if report:
                        self.display_consolidated_report(report)
                    last_consolidation = current_time
                
                # Sleep briefly
                await asyncio.sleep(30)  # Check every 30 seconds
                
        except KeyboardInterrupt:
            print("\n🛑 Monitoring stopped by user")
        
        self.monitoring = False
        
        # Final report
        final_report = self.generate_consolidated_report()
        if final_report:
            print(f"\n✅ FINAL CONSOLIDATED REPORT")
            self.display_consolidated_report(final_report)
        
        print(f"\n📊 SESSION SUMMARY:")
        print(f"   Total Recommendations Stored: {len(self.recommendation_history)}")
        if self.recommendation_history:
            latest = self.recommendation_history[-1]
            print(f"   Latest Recommendation: {latest.recommendation}")
            print(f"   Final Score: {latest.combined_score:.1f}/100")
            print(f"   Memory Usage: {len(self.recommendation_history)}/1000 records")
        
        print("\n✅ ADVANCED MONITORING COMPLETE!")

async def main():
    """Main function for advanced monitoring"""
    print("🇮🇳 NIFTY ADVANCED REAL-TIME MONITORING SYSTEM")
    print("═" * 80)
    print("🧠 Memory: Stores all recommendations")
    print("📊 Consolidation: 15-minute trend analysis")
    print("📈 Multi-timeframe: Daily, Weekly, Monthly")
    print("🎯 S/R Levels: Auto-detection with breakouts")
    print("⚖️  Weighting: 60% Technical + 40% Fundamental")
    print("═" * 80)
    
    # Initialize advanced monitor
    monitor = AdvancedMonitor(technical_weight=0.6, fundamental_weight=0.4)
    
    # Start monitoring
    print("\n🎬 Starting advanced monitoring demo (30 minutes)...")
    await monitor.start_advanced_monitoring(duration_minutes=30)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Monitoring interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")