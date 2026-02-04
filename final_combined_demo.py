#!/usr/bin/env python3
"""
Final Demo: Continuous Combined Technical (60%) + Fundamental (40%) NIFTY Analysis
Runs every 2 minutes, tracks 15-minute trends, provides confidence-based recommendations
"""

import asyncio
import logging
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List, Any
import time
import json
import os
import numpy as np
from dataclasses import dataclass, asdict

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class PredictionRecord:
    """Record of a prediction made by the system"""
    timestamp: str
    price: float
    action: str
    confidence: float
    combined_score: float
    tech_score: float
    fundamental_score: float
    target_price: float
    predicted_direction: str
    timeframe: str = "2-minutes"  # How long to evaluate
    actual_outcome: str = "PENDING"
    accuracy: float = 0.0
    price_after_timeframe: float = 0.0
    evaluated: bool = False

class PredictionLearner:
    """Machine Learning component to learn from predictions and improve accuracy"""
    
    def __init__(self, data_file: str = "prediction_history.json"):
        self.data_file = data_file
        self.prediction_history: List[PredictionRecord] = []
        self.accuracy_weights = {
            'technical_weight': 0.6,
            'fundamental_weight': 0.4,
            'confidence_threshold': 0.6,
            'strong_buy_threshold': 70,
            'buy_threshold': 60,
            'sell_threshold': 40,
            'strong_sell_threshold': 30
        }
        self.load_history()
    
    def load_history(self):
        """Load prediction history from file"""
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                    self.prediction_history = [PredictionRecord(**record) for record in data.get('predictions', [])]
                    self.accuracy_weights = data.get('weights', self.accuracy_weights)
                    logger.info(f"Loaded {len(self.prediction_history)} prediction records")
        except Exception as e:
            logger.error(f"Error loading prediction history: {e}")
    
    def save_history(self):
        """Save prediction history to file"""
        try:
            data = {
                'predictions': [asdict(record) for record in self.prediction_history],
                'weights': self.accuracy_weights,
                'last_updated': datetime.now().isoformat()
            }
            with open(self.data_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving prediction history: {e}")
    
    def add_prediction(self, analysis: Dict[str, Any], recommendation: Dict[str, Any]):
        """Record a new prediction"""
        try:
            current_price = analysis.get('price', 0)
            prediction = PredictionRecord(
                timestamp=datetime.now().isoformat(),
                price=current_price,
                action=recommendation['action'],
                confidence=recommendation['confidence'],
                combined_score=analysis['combined_score'],
                tech_score=analysis['tech_score'],
                fundamental_score=analysis['fundamental_score'],
                target_price=current_price * (1.02 if recommendation['action'] in ['BUY', 'STRONG_BUY'] else 0.98),
                predicted_direction='UP' if recommendation['action'] in ['BUY', 'STRONG_BUY'] else 'DOWN' if recommendation['action'] in ['SELL', 'STRONG_SELL'] else 'SIDEWAYS'
            )
            
            self.prediction_history.append(prediction)
            
            # Keep only last 1000 predictions to manage memory
            if len(self.prediction_history) > 1000:
                self.prediction_history = self.prediction_history[-1000:]
            
            self.save_history()
            logger.info(f"Recorded prediction: {prediction.action} at ₹{prediction.price:.2f} with {prediction.confidence:.1%} confidence")
            
        except Exception as e:
            logger.error(f"Error recording prediction: {e}")
    
    def evaluate_predictions(self, current_price: float):
        """Evaluate past predictions and update accuracy"""
        updated_count = 0
        
        for prediction in self.prediction_history:
            if not prediction.evaluated:
                # Check if enough time has passed (2 minutes)
                pred_time = datetime.fromisoformat(prediction.timestamp)
                if datetime.now() - pred_time >= timedelta(minutes=2):
                    
                    # Determine actual outcome
                    price_change_pct = ((current_price - prediction.price) / prediction.price) * 100
                    
                    if abs(price_change_pct) < 0.1:  # Less than 0.1% change
                        actual_outcome = "SIDEWAYS"
                    elif price_change_pct > 0.1:
                        actual_outcome = "UP"
                    else:
                        actual_outcome = "DOWN"
                    
                    # Calculate accuracy
                    if prediction.predicted_direction == actual_outcome:
                        accuracy = 1.0
                    elif (prediction.predicted_direction == "SIDEWAYS" and abs(price_change_pct) < 0.2) or \
                         (prediction.predicted_direction != "SIDEWAYS" and actual_outcome != "SIDEWAYS"):
                        accuracy = 0.5  # Partial credit
                    else:
                        accuracy = 0.0
                    
                    # Update prediction record
                    prediction.actual_outcome = actual_outcome
                    prediction.accuracy = accuracy
                    prediction.price_after_timeframe = current_price
                    prediction.evaluated = True
                    
                    updated_count += 1
        
        if updated_count > 0:
            logger.info(f"Evaluated {updated_count} predictions")
            self.update_model_weights()
            self.save_history()
    
    def update_model_weights(self):
        """Update model weights based on prediction accuracy"""
        try:
            evaluated_predictions = [p for p in self.prediction_history if p.evaluated]
            
            if len(evaluated_predictions) < 10:
                return  # Need at least 10 predictions to start learning
            
            # Calculate accuracy by prediction type
            strong_buy_accuracy = np.mean([p.accuracy for p in evaluated_predictions if p.action == 'STRONG_BUY'])
            buy_accuracy = np.mean([p.accuracy for p in evaluated_predictions if p.action == 'BUY'])
            hold_accuracy = np.mean([p.accuracy for p in evaluated_predictions if p.action == 'HOLD'])
            sell_accuracy = np.mean([p.accuracy for p in evaluated_predictions if p.action == 'SELL'])
            strong_sell_accuracy = np.mean([p.accuracy for p in evaluated_predictions if p.action == 'STRONG_SELL'])
            
            # Calculate accuracy by score ranges
            high_score_predictions = [p for p in evaluated_predictions if p.combined_score > 60]
            low_score_predictions = [p for p in evaluated_predictions if p.combined_score < 40]
            
            high_score_accuracy = np.mean([p.accuracy for p in high_score_predictions]) if high_score_predictions else 0.5
            low_score_accuracy = np.mean([p.accuracy for p in low_score_predictions]) if low_score_predictions else 0.5
            
            # Adjust thresholds based on accuracy
            if high_score_accuracy < 0.6 and len(high_score_predictions) > 5:
                self.accuracy_weights['buy_threshold'] += 2  # Raise threshold for buy signals
                self.accuracy_weights['strong_buy_threshold'] += 3
            elif high_score_accuracy > 0.8 and len(high_score_predictions) > 5:
                self.accuracy_weights['buy_threshold'] = max(55, self.accuracy_weights['buy_threshold'] - 1)
                self.accuracy_weights['strong_buy_threshold'] = max(65, self.accuracy_weights['strong_buy_threshold'] - 2)
            
            if low_score_accuracy < 0.6 and len(low_score_predictions) > 5:
                self.accuracy_weights['sell_threshold'] -= 2  # Lower threshold for sell signals
                self.accuracy_weights['strong_sell_threshold'] -= 3
            elif low_score_accuracy > 0.8 and len(low_score_predictions) > 5:
                self.accuracy_weights['sell_threshold'] = min(45, self.accuracy_weights['sell_threshold'] + 1)
                self.accuracy_weights['strong_sell_threshold'] = min(35, self.accuracy_weights['strong_sell_threshold'] + 2)
            
            # Adjust technical vs fundamental weights
            tech_predictions = [p for p in evaluated_predictions if abs(p.tech_score - p.fundamental_score) > 20]
            if tech_predictions:
                tech_heavy = [p for p in tech_predictions if p.tech_score > p.fundamental_score]
                fund_heavy = [p for p in tech_predictions if p.fundamental_score > p.tech_score]
                
                tech_accuracy = np.mean([p.accuracy for p in tech_heavy]) if tech_heavy else 0.5
                fund_accuracy = np.mean([p.accuracy for p in fund_heavy]) if fund_heavy else 0.5
                
                # Gradually adjust weights based on which is more accurate
                if tech_accuracy > fund_accuracy + 0.1:
                    self.accuracy_weights['technical_weight'] = min(0.75, self.accuracy_weights['technical_weight'] + 0.02)
                    self.accuracy_weights['fundamental_weight'] = 1 - self.accuracy_weights['technical_weight']
                elif fund_accuracy > tech_accuracy + 0.1:
                    self.accuracy_weights['fundamental_weight'] = min(0.6, self.accuracy_weights['fundamental_weight'] + 0.02)
                    self.accuracy_weights['technical_weight'] = 1 - self.accuracy_weights['fundamental_weight']
            
            # Adjust confidence threshold
            recent_predictions = evaluated_predictions[-20:]  # Last 20 predictions
            if recent_predictions:
                avg_recent_accuracy = np.mean([p.accuracy for p in recent_predictions])
                if avg_recent_accuracy < 0.5:
                    self.accuracy_weights['confidence_threshold'] = min(0.8, self.accuracy_weights['confidence_threshold'] + 0.05)
                elif avg_recent_accuracy > 0.75:
                    self.accuracy_weights['confidence_threshold'] = max(0.4, self.accuracy_weights['confidence_threshold'] - 0.02)
            
            logger.info(f"Updated model weights based on {len(evaluated_predictions)} predictions")
            logger.info(f"Current weights: {self.accuracy_weights}")
            
        except Exception as e:
            logger.error(f"Error updating model weights: {e}")
    
    def get_accuracy_stats(self) -> Dict[str, Any]:
        """Get comprehensive accuracy statistics"""
        evaluated_predictions = [p for p in self.prediction_history if p.evaluated]
        
        if not evaluated_predictions:
            return {"total_predictions": 0, "message": "No evaluated predictions yet"}
        
        total_accuracy = np.mean([p.accuracy for p in evaluated_predictions])
        recent_accuracy = np.mean([p.accuracy for p in evaluated_predictions[-10:]]) if len(evaluated_predictions) >= 10 else total_accuracy
        
        action_stats = {}
        for action in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']:
            action_preds = [p for p in evaluated_predictions if p.action == action]
            action_stats[action] = {
                'count': len(action_preds),
                'accuracy': np.mean([p.accuracy for p in action_preds]) if action_preds else 0
            }
        
        return {
            'total_predictions': len(evaluated_predictions),
            'overall_accuracy': total_accuracy,
            'recent_accuracy': recent_accuracy,
            'action_accuracy': action_stats,
            'current_weights': self.accuracy_weights
        }
    
    def get_adjusted_recommendation(self, current_analysis: Dict[str, Any], base_recommendation: Dict[str, Any]) -> Dict[str, Any]:
        """Apply learned adjustments to the recommendation"""
        # Use learned weights instead of default ones
        tech_score = current_analysis['tech_score']
        fundamental_score = current_analysis['fundamental_score']
        
        # Recalculate combined score with learned weights
        adjusted_combined_score = (tech_score * self.accuracy_weights['technical_weight'] + 
                                 fundamental_score * self.accuracy_weights['fundamental_weight'])
        
        # Apply learned thresholds
        final_confidence = base_recommendation['confidence']
        
        # Determine action with learned thresholds
        if (final_confidence > self.accuracy_weights['confidence_threshold'] and 
            adjusted_combined_score > self.accuracy_weights['strong_buy_threshold']):
            action = "STRONG_BUY"
        elif (final_confidence > self.accuracy_weights['confidence_threshold'] and 
              adjusted_combined_score > self.accuracy_weights['buy_threshold']):
            action = "BUY"
        elif (final_confidence > self.accuracy_weights['confidence_threshold'] and 
              adjusted_combined_score < self.accuracy_weights['strong_sell_threshold']):
            action = "STRONG_SELL"
        elif (final_confidence > self.accuracy_weights['confidence_threshold'] and 
              adjusted_combined_score < self.accuracy_weights['sell_threshold']):
            action = "SELL"
        else:
            action = "HOLD"
        
        should_trade = (final_confidence > self.accuracy_weights['confidence_threshold'] and 
                       action in ["STRONG_BUY", "STRONG_SELL", "BUY", "SELL"])
        
        return {
            'action': action,
            'confidence': final_confidence,
            'adjusted_combined_score': adjusted_combined_score,
            'should_trade': should_trade,
            'learning_applied': True
        }

class TrendTracker:
    """Track trends over multiple timeframes for confidence scoring"""
    
    def __init__(self):
        self.analysis_history = deque(maxlen=50)  # Store last 50 analysis (25 minutes worth)
        self.recommendations = deque(maxlen=20)   # Store last 20 recommendations
        
    def add_analysis(self, analysis: Dict[str, Any]):
        """Add new analysis to history"""
        analysis['timestamp'] = datetime.now()
        self.analysis_history.append(analysis)
        
    def get_15min_trend(self) -> Dict[str, Any]:
        """Analyze trend over last 15 minutes"""
        if len(self.analysis_history) < 3:
            return {"trend": "INSUFFICIENT_DATA", "confidence": 0.0}
            
        # Get last 15 minutes of data
        cutoff_time = datetime.now() - timedelta(minutes=15)
        recent_analyses = [a for a in self.analysis_history if a['timestamp'] > cutoff_time]
        
        if len(recent_analyses) < 3:
            return {"trend": "INSUFFICIENT_DATA", "confidence": 0.0}
            
        # Analyze trend consistency
        scores = [a.get('combined_score', 50) for a in recent_analyses]
        directions = [a.get('recommendation', 'HOLD') for a in recent_analyses]
        
        # Calculate trend strength
        score_trend = "BULLISH" if scores[-1] > scores[0] else "BEARISH"
        direction_consistency = len(set(directions)) == 1  # All same direction
        
        # Calculate confidence based on consistency and strength
        score_change = abs(scores[-1] - scores[0])
        confidence = min(0.9, (score_change / 30.0) * 0.6 + (0.4 if direction_consistency else 0.1))
        
        return {
            "trend": score_trend,
            "confidence": confidence,
            "consistency": direction_consistency,
            "score_change": score_change,
            "recent_scores": scores[-5:],  # Last 5 scores
            "analysis_count": len(recent_analyses)
        }
        
    def get_confidence_recommendation(self, current_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Get recommendation with confidence based on trend analysis"""
        trend_data = self.get_15min_trend()
        current_score = current_analysis.get('combined_score', 50)
        
        # Base confidence from current analysis
        base_confidence = current_analysis.get('confidence', 0.5)
        
        # Adjust confidence based on trend consistency
        trend_confidence = trend_data.get('confidence', 0.0)
        
        # Combined confidence
        final_confidence = (base_confidence * 0.6) + (trend_confidence * 0.4)
        
        # Determine action based on score and confidence
        if final_confidence > 0.7 and current_score > 70:
            action = "STRONG_BUY"
        elif final_confidence > 0.7 and current_score < 30:
            action = "STRONG_SELL"
        elif final_confidence > 0.5 and current_score > 60:
            action = "BUY"
        elif final_confidence > 0.5 and current_score < 40:
            action = "SELL"
        else:
            action = "HOLD"
            
        return {
            "action": action,
            "confidence": final_confidence,
            "trend_data": trend_data,
            "current_score": current_score,
            "should_trade": final_confidence > 0.6 and action in ["STRONG_BUY", "STRONG_SELL", "BUY", "SELL"]
        }

async def continuous_market_monitoring():
    """Continuous monitoring with trend tracking and confidence-based recommendations"""
    
    print("🇮🇳 NIFTY CONTINUOUS MONITORING SYSTEM")
    print("=" * 80)
    print("🎯 System: 60% Technical + 40% Fundamental Analysis")
    print("⏰ Refresh: Every 2 minutes")
    print("📊 Trend Analysis: Last 15 minutes")
    print("🎯 Smart Recommendations: Confidence-based trading signals")
    print("=" * 80)
    
    # Initialize system
    print("\n🔧 Initializing Continuous Monitoring System...")
    
    try:
        from llm_manager import LLMManagerFactory, LLMProvider
        from news_scraper import IndianMarketNewsScraper
        from realtime_nifty_clean import RealTimeNiftyAgent
        
        llm_manager = LLMManagerFactory.create_manager(LLMProvider.OLLAMA)
        agent = RealTimeNiftyAgent(llm_manager)
        news_scraper = IndianMarketNewsScraper()
        trend_tracker = TrendTracker()
        prediction_learner = PredictionLearner()  # Initialize ML learning system
        
        print("✅ System initialized successfully!")
        
        # Display learning stats if available
        stats = prediction_learner.get_accuracy_stats()
        if stats['total_predictions'] > 0:
            print(f"📊 ML Learning Stats: {stats['total_predictions']} predictions, {stats['overall_accuracy']:.1%} accuracy")
            print(f"🎯 Recent Accuracy: {stats['recent_accuracy']:.1%}")
        print("🚀 Starting continuous monitoring...")
        print("=" * 80)
        
        cycle_count = 0
        last_news_fetch = None
        news_data = []
        
        while True:
            cycle_count += 1
            current_time = datetime.now()
            
            print(f"\n🔄 CYCLE {cycle_count} - {current_time.strftime('%H:%M:%S')}")
            print("-" * 60)
            
            try:
                # Step 0: Evaluate past predictions and learn
                prediction_learner.evaluate_predictions(market_data['current_price'] if 'market_data' in locals() and 'current_price' in market_data else 25800)
                
                # Step 1: Technical Analysis (every cycle)
                print("📈 Getting Technical Analysis...")
                tech_analysis = agent.get_current_analysis()
                
                if 'error' in tech_analysis:
                    print(f"❌ Technical analysis failed: {tech_analysis['error']}")
                    continue
                    
                market_data = tech_analysis['market_data']
                indicators = tech_analysis['technical_indicators']
                trend = tech_analysis['trend_analysis']
                
                # Display current market data
                print(f"💰 NIFTY 50: ₹{market_data['current_price']:,.2f}")
                print(f"📊 Change: {market_data['change']:+.2f} ({market_data['change_percent']:+.2f}%)")
                print(f"📈 RSI: {indicators.get('rsi', 0):.1f} | Support: ₹{indicators.get('support', 0):,.2f} | Resistance: ₹{indicators.get('resistance', 0):,.2f}")
                
                # Step 2: Fundamental Analysis (every 5 minutes or first run)
                should_fetch_news = (last_news_fetch is None or 
                                   (current_time - last_news_fetch).total_seconds() > 300)
                
                if should_fetch_news:
                    print("📰 Fetching Fresh News...")
                    try:
                        news_data = news_scraper.get_latest_news(max_articles=5, max_age_hours=6)
                        last_news_fetch = current_time
                        print(f"✅ Found {len(news_data)} articles")
                    except Exception as e:
                        print(f"⚠️  News fetch failed: {e}")
                        news_data = []
                else:
                    print(f"📰 Using cached news ({len(news_data)} articles)")
                
                # Analyze news sentiment
                if news_data:
                    print("🎭 Analyzing sentiment...")
                    fundamental_analysis = await agent.analyze_news_sentiment(news_data)
                else:
                    fundamental_analysis = {
                        'overall_sentiment': 'NEUTRAL',
                        'sentiment_score': 50.0,
                        'confidence': 0.3
                    }
                
                # Step 3: Combined Analysis
                tech_score = trend.get('score', 50)
                fundamental_score = fundamental_analysis.get('sentiment_score', 50)
                combined_score = tech_score * 0.6 + fundamental_score * 0.4
                
                # Create current analysis record
                current_analysis = {
                    'combined_score': combined_score,
                    'tech_score': tech_score,
                    'fundamental_score': fundamental_score,
                    'price': market_data['current_price'],
                    'recommendation': 'BUY' if combined_score > 60 else 'SELL' if combined_score < 40 else 'HOLD',
                    'confidence': (tech_analysis.get('confidence', 0.5) + fundamental_analysis.get('confidence', 0.5)) / 2
                }
                
                # Add to trend tracker
                trend_tracker.add_analysis(current_analysis)
                
                # Get confidence-based recommendation
                smart_recommendation = trend_tracker.get_confidence_recommendation(current_analysis)
                
                # Apply ML learning adjustments
                learned_recommendation = prediction_learner.get_adjusted_recommendation(current_analysis, smart_recommendation)
                
                # Record prediction for future learning (only if we're making a trade recommendation)
                if learned_recommendation['should_trade']:
                    prediction_learner.add_prediction(current_analysis, learned_recommendation)
                
                # Display results
                print("\n🎯 ANALYSIS RESULTS:")
                print(f"   Combined Score: {combined_score:.1f}/100")
                print(f"   Technical: {tech_score:.1f}/100 (60%)")
                print(f"   Fundamental: {fundamental_score:.1f}/100 (40%)")
                
                print(f"\n📊 TREND ANALYSIS (15-min window):")
                trend_data = smart_recommendation['trend_data']
                print(f"   Data Points: {trend_data.get('analysis_count', 0)}")
                print(f"   Trend: {trend_data.get('trend', 'UNKNOWN')}")
                print(f"   Consistency: {'YES' if trend_data.get('consistency', False) else 'NO'}")
                print(f"   Score Change: {trend_data.get('score_change', 0):.1f}")
                
                print(f"\n🎯 SMART RECOMMENDATION (ML-Enhanced):")
                action = learned_recommendation['action']
                confidence = learned_recommendation['confidence']
                should_trade = learned_recommendation['should_trade']
                adjusted_score = learned_recommendation.get('adjusted_combined_score', combined_score)
                
                # Color coding for recommendations
                if action in ['STRONG_BUY', 'BUY']:
                    emoji = '🟢'
                elif action in ['STRONG_SELL', 'SELL']:
                    emoji = '🔴'
                else:
                    emoji = '🟡'
                    
                print(f"   Action: {action} {emoji}")
                print(f"   Confidence: {confidence:.1%}")
                print(f"   ML-Adjusted Score: {adjusted_score:.1f}/100")
                print(f"   Trade Signal: {'🚀 YES' if should_trade else '⏸️  WAIT'}")
                
                # Show learning insights
                if learned_recommendation.get('learning_applied'):
                    weights = prediction_learner.accuracy_weights
                    print(f"\n🧠 ML LEARNING APPLIED:")
                    print(f"   Tech/Fund Weights: {weights['technical_weight']:.1%}/{weights['fundamental_weight']:.1%}")
                    print(f"   Confidence Threshold: {weights['confidence_threshold']:.1%}")
                    print(f"   Buy/Sell Thresholds: {weights['buy_threshold']:.0f}/{weights['sell_threshold']:.0f}")
                
                if should_trade:
                    print(f"\n💡 TRADING SUGGESTION:")
                    current_price = market_data['current_price']
                    if action in ['STRONG_BUY', 'BUY']:
                        target_multiplier = 1.025 if action == 'STRONG_BUY' else 1.02
                        stop_multiplier = 0.975 if action == 'STRONG_BUY' else 0.98
                        print(f"   📈 Consider BUYING near ₹{current_price:,.2f}")
                        print(f"   🎯 Target: ₹{current_price * target_multiplier:,.2f}")
                        print(f"   🛡️  Stop Loss: ₹{current_price * stop_multiplier:,.2f}")
                    elif action in ['STRONG_SELL', 'SELL']:
                        target_multiplier = 0.975 if action == 'STRONG_SELL' else 0.98
                        stop_multiplier = 1.025 if action == 'STRONG_SELL' else 1.02
                        print(f"   📉 Consider SELLING near ₹{current_price:,.2f}")
                        print(f"   🎯 Target: ₹{current_price * target_multiplier:,.2f}")
                        print(f"   🛡️  Stop Loss: ₹{current_price * stop_multiplier:,.2f}")
                    
                    print(f"   🤖 ML Confidence: {confidence:.1%} (Learned from past predictions)")
                
                # Display accuracy stats every 10 cycles
                if cycle_count % 10 == 0:
                    stats = prediction_learner.get_accuracy_stats()
                    if stats['total_predictions'] > 0:
                        print(f"\n📊 ML PERFORMANCE (Last 10 cycles):")
                        print(f"   Total Predictions: {stats['total_predictions']}")
                        print(f"   Overall Accuracy: {stats['overall_accuracy']:.1%}")
                        print(f"   Recent Accuracy: {stats['recent_accuracy']:.1%}")
                
                print(f"\n⏳ Next update in 2 minutes...")
                
            except Exception as e:
                logger.error(f"Cycle {cycle_count} failed: {e}")
                print(f"❌ Cycle failed: {e}")
            
            # Wait for 2 minutes before next cycle
            await asyncio.sleep(120)  # 2 minutes
            
    except KeyboardInterrupt:
        print("\n\n🛑 Monitoring stopped by user")
    except Exception as e:
        logger.error(f"System failed: {e}")
        print(f"❌ System failed: {e}")

if __name__ == "__main__":
    print("🚀 Starting NIFTY Continuous Monitoring...")
    print("Press Ctrl+C to stop")
    asyncio.run(continuous_market_monitoring())