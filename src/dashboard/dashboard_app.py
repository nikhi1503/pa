"""
Streamlit dashboard for the crypto trading system.
"""

import asyncio
import logging
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
from datetime import datetime, timedelta
import json

from ..utils.config import Config


class DashboardApp:
    """Streamlit dashboard application."""
    
    def __init__(self, config: Config):
        """Initialize dashboard app."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.api_base_url = f"http://localhost:{config.get('api.port', 8000)}"
        
    async def start(self) -> None:
        """Start the dashboard application."""
        try:
            port = self.config.get('dashboard.port', 8501)
            self.logger.info(f"Dashboard will be available at http://localhost:{port}")
            
            # In production, this would start Streamlit programmatically
            # For now, we'll create the dashboard file structure
            await self._create_dashboard_files()
            
        except Exception as e:
            self.logger.error(f"Failed to start dashboard: {e}")
            raise
            
    async def _create_dashboard_files(self) -> None:
        """Create Streamlit dashboard files."""
        # Create main dashboard file
        dashboard_content = self._get_dashboard_content()
        
        with open("dashboard_main.py", "w") as f:
            f.write(dashboard_content)
            
        self.logger.info("Dashboard files created - Run 'streamlit run dashboard_main.py'")
        
    def _get_dashboard_content(self) -> str:
        """Get Streamlit dashboard content."""
        return '''
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
from datetime import datetime, timedelta
import json
import time

# Page configuration
st.set_page_config(
    page_title="Crypto Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:8000"

@st.cache_data(ttl=30)
def fetch_api_data(endpoint):
    """Fetch data from API with caching."""
    try:
        response = requests.get(f"{API_BASE_URL}{endpoint}", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

def main():
    """Main dashboard function."""
    st.title("🚀 Crypto Trading System Dashboard")
    st.markdown("Real-time cryptocurrency trading with AI-powered ensemble predictions")
    
    # Sidebar
    with st.sidebar:
        st.header("System Status")
        
        # Health check
        health_data = fetch_api_data("/health")
        if health_data:
            st.success("✅ System Online")
            st.json(health_data)
        else:
            st.error("❌ System Offline")
            
        # Refresh button
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()
            
        # Settings
        st.header("Settings")
        auto_refresh = st.checkbox("Auto Refresh (30s)", value=True)
        show_predictions = st.checkbox("Show Predictions", value=True)
        
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Portfolio", "Prices", "Predictions", "Models", "Trades"])
    
    with tab1:
        st.header("📊 Portfolio Overview")
        
        # Portfolio metrics
        portfolio_data = fetch_api_data("/portfolio")
        if portfolio_data:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Portfolio Value",
                    f"${portfolio_data.get('portfolio_value', 0):.2f}",
                    f"{portfolio_data.get('daily_pnl', 0):.2f}"
                )
                
            with col2:
                st.metric(
                    "Available Balance",
                    f"${portfolio_data.get('available_balance', 0):.2f}"
                )
                
            with col3:
                st.metric(
                    "Total P&L",
                    f"${portfolio_data.get('total_pnl', 0):.2f}"
                )
                
            with col4:
                st.metric(
                    "Open Positions",
                    portfolio_data.get('open_positions', 0)
                )
            
            # Positions table
            st.subheader("Current Positions")
            positions = portfolio_data.get('positions', {})
            if positions:
                df_positions = pd.DataFrame.from_dict(positions, orient='index')
                df_positions.index.name = 'Symbol'
                st.dataframe(df_positions, use_container_width=True)
            else:
                st.info("No open positions")
                
        else:
            st.error("Unable to fetch portfolio data")
    
    with tab2:
        st.header("💰 Real-time Prices")
        
        # Price data
        prices_data = fetch_api_data("/prices")
        if prices_data:
            # Create price cards
            cols = st.columns(3)
            for i, (symbol, price_info) in enumerate(prices_data.items()):
                with cols[i % 3]:
                    price = price_info.get('price', 0)
                    st.metric(
                        symbol,
                        f"${price:.4f}",
                        f"{price_info.get('volume', 0):.0f}"
                    )
            
            # Price chart
            st.subheader("Price Chart")
            selected_symbol = st.selectbox("Select Symbol", list(prices_data.keys()))
            
            if selected_symbol:
                # Fetch historical data
                historical_data = fetch_api_data(f"/historical/{selected_symbol}?periods=100")
                if historical_data and historical_data.get('data'):
                    df = pd.DataFrame(historical_data['data'])
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    
                    # Create candlestick chart
                    fig = go.Figure(data=go.Candlestick(
                        x=df['timestamp'],
                        open=df['open'],
                        high=df['high'],
                        low=df['low'],
                        close=df['close'],
                        name=selected_symbol
                    ))
                    
                    fig.update_layout(
                        title=f"{selected_symbol} Price Chart",
                        xaxis_title="Time",
                        yaxis_title="Price",
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
        else:
            st.error("Unable to fetch price data")
    
    with tab3:
        st.header("🤖 AI Predictions")
        
        if show_predictions:
            # Get predictions for all symbols
            st.subheader("Ensemble Predictions")
            
            prediction_data = []
            prices_data = fetch_api_data("/prices")
            if prices_data:
                for symbol in prices_data.keys():
                    pred_data = fetch_api_data(f"/predictions/{symbol}")
                    if pred_data and pred_data.get('status') == 'success':
                        prediction_data.append({
                            'Symbol': symbol,
                            'Prediction': pred_data.get('ensemble_prediction', 0),
                            'Confidence': pred_data.get('confidence', 0),
                            'Models': pred_data.get('model_count', 0)
                        })
            
            if prediction_data:
                df_predictions = pd.DataFrame(prediction_data)
                st.dataframe(df_predictions, use_container_width=True)
                
                # Prediction visualization
                fig = px.bar(
                    df_predictions,
                    x='Symbol',
                    y='Prediction',
                    color='Confidence',
                    title="Ensemble Predictions by Symbol"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No predictions available")
        else:
            st.info("Predictions display disabled")
    
    with tab4:
        st.header("🧠 Model Status")
        
        # Model status
        model_status = fetch_api_data("/models/status")
        if model_status:
            st.subheader("Ensemble Status")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Meta Model", "Trained" if model_status.get('meta_model_trained') else "Not Trained")
            with col2:
                st.metric("Training Status", "Active" if model_status.get('is_training') else "Idle")
            
            # Individual models
            st.subheader("Individual Models")
            models = model_status.get('models', {})
            
            model_df_data = []
            for model_name, model_info in models.items():
                model_df_data.append({
                    'Model': model_name,
                    'Trained': model_info.get('is_trained', False),
                    'Training Score': f"{model_info.get('training_score', 0):.4f}",
                    'Validation Score': f"{model_info.get('validation_score', 0):.4f}",
                    'Features': model_info.get('feature_count', 0)
                })
            
            if model_df_data:
                df_models = pd.DataFrame(model_df_data)
                st.dataframe(df_models, use_container_width=True)
            
            # Retrain button
            if st.button("🔄 Retrain Models"):
                with st.spinner("Initiating model retraining..."):
                    result = requests.post(f"{API_BASE_URL}/models/retrain")
                    if result.status_code == 200:
                        st.success("Retraining initiated!")
                    else:
                        st.error("Failed to initiate retraining")
        else:
            st.error("Unable to fetch model status")
    
    with tab5:
        st.header("📝 Trade History")
        
        # Trade history
        trades_data = fetch_api_data("/trades/history")
        if trades_data:
            if trades_data:
                df_trades = pd.DataFrame(trades_data)
                st.dataframe(df_trades, use_container_width=True)
                
                # Trade statistics
                if len(df_trades) > 0:
                    st.subheader("Trade Statistics")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Trades", len(df_trades))
                    with col2:
                        buy_count = len(df_trades[df_trades['side'] == 'buy'])
                        st.metric("Buy Orders", buy_count)
                    with col3:
                        sell_count = len(df_trades[df_trades['side'] == 'sell'])
                        st.metric("Sell Orders", sell_count)
            else:
                st.info("No trade history available")
        else:
            st.error("Unable to fetch trade history")
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(30)
        st.rerun()

if __name__ == "__main__":
    main()
'''
        
    async def shutdown(self) -> None:
        """Shutdown dashboard."""
        self.logger.info("Dashboard shutdown complete")
        