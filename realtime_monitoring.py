#!/usr/bin/env python3
"""
🇮🇳 NIFTY Real-Time Monitoring System
================================================================================
📈 Technical: Every 1 minute (as requested)
📰 Fundamental: Every 5 minutes (news update)
⚖️  Weighting: 60% Technical + 40% Fundamental (customizable)
🤖 AI: LangChain + Ollama for intelligent insights
================================================================================
"""

import asyncio
import logging
from datetime import datetime, timedelta
import json
import os
from pathlib import Path

# Import our clean implementation
from realtime_nifty_clean import RealTimeNiftyAgent
from llm_manager import LLMManager
from news_scraper import IndianMarketNewsScraper

class RealTimeMonitor:
    """Real-time monitoring system for NIFTY with combined analysis"""
    
    def __init__(self, technical_weight: float = 0.6, fundamental_weight: float = 0.4):
        """Initialize monitoring system
        
        Args:
            technical_weight: Weight for technical analysis (default: 0.6 = 60%)
            fundamental_weight: Weight for fundamental analysis (default: 0.4 = 40%)
        """
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.llm_manager = LLMManager(model_name="llama3.2:1b")
        self.news_scraper = IndianMarketNewsScraper()
        self.nifty_agent = RealTimeNiftyAgent(
            llm_manager=self.llm_manager,
            news_scraper=self.news_scraper
        )
        
        # Monitoring configuration
        self.technical_weight = technical_weight
        self.fundamental_weight = fundamental_weight
        self.technical_interval = 60  # 1 minute (as requested)
        self.fundamental_interval = 300  # 5 minutes
        
        # Data storage
        self.latest_technical = None
        self.latest_fundamental = None
        self.latest_combined = None
        self.monitoring = False
        
        # Results history
        self.results_file = "monitoring_results.json"
        self.history = []
        
        self.logger.info(f"RealTime Monitor initialized with {technical_weight*100}% Technical + {fundamental_weight*100}% Fundamental")
    
    def _save_results(self, timestamp: str, data: dict):
        """Save monitoring results to file"""
        try:
            result = {
                "timestamp": timestamp,
                "data": data
            }
            self.history.append(result)
            
            # Keep only last 100 entries
            if len(self.history) > 100:
                self.history = self.history[-100:]
            
            with open(self.results_file, 'w') as f:
                json.dump(self.history, f, indent=2, default=str)
                
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
    
    async def _technical_analysis_loop(self):
        """Run technical analysis every 1 minute"""
        self.logger.info("🔄 Starting technical analysis loop (every 1 minute)")
        
        while self.monitoring:
            try:
                timestamp = datetime.now()
                self.logger.info(f"📈 Running technical analysis at {timestamp.strftime('%H:%M:%S')}")
                
                # Get technical analysis
                technical_result = await self.nifty_agent.get_technical_analysis()
                self.latest_technical = {
                    "timestamp": timestamp.isoformat(),
                    "data": technical_result
                }
                
                # If we have fundamental data, calculate combined score
                if self.latest_fundamental:
                    await self._update_combined_analysis(timestamp)
                
                # Display current status
                self._display_technical_update(technical_result, timestamp)
                
            except Exception as e:
                self.logger.error(f"Error in technical analysis loop: {e}")
            
            # Wait for next interval
            await asyncio.sleep(self.technical_interval)
    
    async def _fundamental_analysis_loop(self):
        """Run fundamental analysis every 5 minutes"""
        self.logger.info("🔄 Starting fundamental analysis loop (every 5 minutes)")
        
        while self.monitoring:
            try:
                timestamp = datetime.now()
                self.logger.info(f"📰 Running fundamental analysis at {timestamp.strftime('%H:%M:%S')}")
                
                # Get fundamental analysis
                fundamental_result = await self.nifty_agent._analyze_news_sentiment()
                self.latest_fundamental = {
                    "timestamp": timestamp.isoformat(),
                    "data": fundamental_result
                }
                
                # If we have technical data, calculate combined score
                if self.latest_technical:
                    await self._update_combined_analysis(timestamp)
                
                # Display current status
                self._display_fundamental_update(fundamental_result, timestamp)
                
            except Exception as e:
                self.logger.error(f"Error in fundamental analysis loop: {e}")
            
            # Wait for next interval
            await asyncio.sleep(self.fundamental_interval)
    
    async def _update_combined_analysis(self, timestamp: datetime):
        """Update combined analysis with latest data"""
        try:
            if not (self.latest_technical and self.latest_fundamental):
                return
            
            tech_data = self.latest_technical["data"]
            fund_data = self.latest_fundamental["data"]
            
            # Calculate combined score
            tech_score = tech_data.get("technical_score", 0)
            fund_score = fund_data.get("sentiment_score", 0)
            
            combined_score = (tech_score * self.technical_weight + 
                            fund_score * self.fundamental_weight)
            
            # Determine recommendation
            if combined_score >= 60:
                recommendation = "BUY"
                signal = "🟢"
            elif combined_score >= 40:
                recommendation = "HOLD"
                signal = "🟡"
            else:
                recommendation = "SELL"
                signal = "🔴"
            
            self.latest_combined = {
                "timestamp": timestamp.isoformat(),
                "combined_score": combined_score,
                "recommendation": recommendation,
                "signal": signal,
                "technical_score": tech_score,
                "fundamental_score": fund_score,
                "technical_weight": self.technical_weight,
                "fundamental_weight": self.fundamental_weight
            }
            
            # Save results
            self._save_results(timestamp.isoformat(), {
                "technical": tech_data,
                "fundamental": fund_data,
                "combined": self.latest_combined
            })
            
            # Display combined update
            self._display_combined_update(timestamp)
            
        except Exception as e:
            self.logger.error(f"Error updating combined analysis: {e}")
    
    def _display_technical_update(self, data: dict, timestamp: datetime):
        """Display technical analysis update"""
        print(f"\n📈 TECHNICAL UPDATE [{timestamp.strftime('%H:%M:%S')}]")
        print("─" * 50)
        print(f"💰 NIFTY: ₹{data.get('current_price', 'N/A'):.2f}")
        print(f"📊 Change: {data.get('change_percent', 0):.2f}%")
        print(f"🎯 RSI: {data.get('indicators', {}).get('rsi', 'N/A'):.1f}")
        print(f"📈 Trend: {data.get('trend_analysis', {}).get('direction', 'N/A')}")
        print(f"💡 Signal: {data.get('signal', 'N/A')}")
    
    def _display_fundamental_update(self, data: dict, timestamp: datetime):
        """Display fundamental analysis update"""
        print(f"\n📰 FUNDAMENTAL UPDATE [{timestamp.strftime('%H:%M:%S')}]")
        print("─" * 50)
        print(f"📄 Articles: {data.get('total_articles', 0)}")
        print(f"📊 Sentiment: {data.get('overall_sentiment', 'N/A')}")
        print(f"🎯 Score: {data.get('sentiment_score', 0):.1f}/100")
        print(f"🔥 High Impact: {data.get('high_impact_count', 0)} events")
    
    def _display_combined_update(self, timestamp: datetime):
        """Display combined analysis update"""
        if not self.latest_combined:
            return
        
        data = self.latest_combined
        print(f"\n🎯 COMBINED ANALYSIS [{timestamp.strftime('%H:%M:%S')}]")
        print("═" * 60)
        print(f"⚖️  Technical: {data['technical_score']:.1f} (Weight: {data['technical_weight']*100:.0f}%)")
        print(f"⚖️  Fundamental: {data['fundamental_score']:.1f} (Weight: {data['fundamental_weight']*100:.0f}%)")
        print(f"🎯 Combined Score: {data['combined_score']:.1f}/100")
        print(f"💡 Recommendation: {data['recommendation']} {data['signal']}")
        print("═" * 60)
    
    def _display_status(self):
        """Display current monitoring status"""
        print("\n🖥️  MONITORING STATUS")
        print("─" * 50)
        print(f"⚖️  Weights: {self.technical_weight*100:.0f}% Technical + {self.fundamental_weight*100:.0f}% Fundamental")
        print(f"🕐 Technical Interval: {self.technical_interval}s (every 1 minute)")
        print(f"🕐 Fundamental Interval: {self.fundamental_interval}s (every 5 minutes)")
        print(f"📊 Latest Combined: {self.latest_combined['recommendation'] if self.latest_combined else 'Pending'}")
        print(f"📈 Monitoring: {'🟢 ACTIVE' if self.monitoring else '🔴 STOPPED'}")
    
    async def start_monitoring(self, duration_minutes: int = None):
        """Start real-time monitoring
        
        Args:
            duration_minutes: How long to monitor (None = indefinite)
        """
        print("\n🚀 STARTING REAL-TIME MONITORING")
        print("═" * 80)
        print(f"📈 Technical Analysis: Every {self.technical_interval} seconds")
        print(f"📰 Fundamental Analysis: Every {self.fundamental_interval} seconds")
        print(f"⚖️  Weighting: {self.technical_weight*100:.0f}% Technical + {self.fundamental_weight*100:.0f}% Fundamental")
        if duration_minutes:
            print(f"⏰ Duration: {duration_minutes} minutes")
        else:
            print("⏰ Duration: Indefinite (Ctrl+C to stop)")
        print("═" * 80)
        
        self.monitoring = True
        
        try:
            # Start both monitoring loops
            tasks = [
                asyncio.create_task(self._technical_analysis_loop()),
                asyncio.create_task(self._fundamental_analysis_loop())
            ]
            
            if duration_minutes:
                # Run for specified duration
                await asyncio.wait_for(
                    asyncio.gather(*tasks),
                    timeout=duration_minutes * 60
                )
            else:
                # Run indefinitely
                await asyncio.gather(*tasks)
                
        except asyncio.TimeoutError:
            self.logger.info(f"Monitoring completed after {duration_minutes} minutes")
        except KeyboardInterrupt:
            self.logger.info("Monitoring stopped by user")
        finally:
            self.monitoring = False
            # Cancel all tasks
            for task in tasks:
                task.cancel()
            
            print("\n✅ MONITORING STOPPED")
            self._display_status()
    
    def update_weights(self, technical_weight: float, fundamental_weight: float):
        """Update analysis weights
        
        Args:
            technical_weight: New technical weight (0.0 to 1.0)
            fundamental_weight: New fundamental weight (0.0 to 1.0)
        """
        if abs(technical_weight + fundamental_weight - 1.0) > 0.01:
            raise ValueError("Weights must sum to 1.0")
        
        self.technical_weight = technical_weight
        self.fundamental_weight = fundamental_weight
        self.logger.info(f"Updated weights: {technical_weight*100:.0f}% Technical + {fundamental_weight*100:.0f}% Fundamental")

async def main():
    """Main function with demo monitoring"""
    print("🇮🇳 NIFTY REAL-TIME MONITORING SYSTEM")
    print("═" * 80)
    print("🎯 Technical: Every 1 minute (as requested)")
    print("🎯 Fundamental: Every 5 minutes")
    print("🎯 Combined: 60% Technical + 40% Fundamental")
    print("═" * 80)
    
    # Initialize monitor
    monitor = RealTimeMonitor(technical_weight=0.6, fundamental_weight=0.4)
    
    # Demo options
    print("\n📋 MONITORING OPTIONS:")
    print("1. Start 5-minute demo")
    print("2. Start 15-minute monitoring")
    print("3. Start indefinite monitoring (Ctrl+C to stop)")
    print("4. Change weights and start monitoring")
    
    choice = input("\n🎯 Select option (1-4): ").strip()
    
    try:
        if choice == "1":
            print("\n🎬 Starting 5-minute demo...")
            await monitor.start_monitoring(duration_minutes=5)
        elif choice == "2":
            print("\n📊 Starting 15-minute monitoring...")
            await monitor.start_monitoring(duration_minutes=15)
        elif choice == "3":
            print("\n♾️  Starting indefinite monitoring...")
            await monitor.start_monitoring()
        elif choice == "4":
            tech_weight = float(input("🎯 Enter technical weight (0.0-1.0): "))
            fund_weight = 1.0 - tech_weight
            print(f"⚖️  Weights set to {tech_weight*100:.0f}% Technical + {fund_weight*100:.0f}% Fundamental")
            monitor.update_weights(tech_weight, fund_weight)
            duration = input("⏰ Duration in minutes (or 'inf' for indefinite): ").strip()
            if duration.lower() == 'inf':
                await monitor.start_monitoring()
            else:
                await monitor.start_monitoring(duration_minutes=int(duration))
        else:
            print("❌ Invalid option selected")
            return
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n✅ MONITORING SESSION COMPLETE!")
    print(f"📄 Results saved to: {monitor.results_file}")

if __name__ == "__main__":
    asyncio.run(main())