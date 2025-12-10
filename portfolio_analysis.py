import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import datetime
import os

# --- CONFIGURATION ---
companies = {
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Mahindra & Mahindra": "M&M.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Infosys": "INFY.NS"
}

period_years = 1
start_date = datetime.date.today() - datetime.timedelta(days=period_years * 365)
end_date = datetime.date.today()

# Output folder
output_dir = "Portfolio_Analysis_Results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- 1. DATA FETCHING & PREPARATION ---
print("Fetching data for portfolio analysis...")

# Dictionary to store individual dataframes
stock_data = {}
# DataFrame to store just the Closing prices (for correlation/returns)
close_prices = pd.DataFrame()

for name, ticker in companies.items():
    print(f"  Downloading {name}...")
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
    
    # Cleaning
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    
    # Calculate MACD for individual storage
    df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['Hist'] = df['MACD'] - df['Signal']
    
    # Calculate Relative Volume (RVOL)
    df['Vol_SMA20'] = df['Volume'].rolling(window=20).mean()
    df['RVOL'] = df['Volume'] / df['Vol_SMA20']
    
    stock_data[name] = df
    close_prices[name] = df['Close']

# Drop NaN values created by indicators/download sync
close_prices.dropna(inplace=True)

# --- 2. COMPARATIVE ANALYSIS ---

def plot_normalized_performance():
    """Comparison 1: Normalized Price Growth (Rebased to 100)"""
    print("Generating Normalized Performance Chart...")
    
    # Formula: (Price / Start_Price) * 100
    normalized = (close_prices / close_prices.iloc[0]) * 100
    
    plt.figure(figsize=(12, 7))
    for col in normalized.columns:
        plt.plot(normalized.index, normalized[col], label=col, linewidth=2)
        
    plt.title(f'Portfolio Normalized Performance (Base=100) - {period_years} Year(s)', fontsize=16)
    plt.axhline(100, color='black', linestyle='--', alpha=0.5)
    plt.xlabel('Date')
    plt.ylabel('Rebased Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/01_normalized_performance.jpg", dpi=300)
    plt.close()

def plot_correlation_matrix():
    """Comparison 2: Correlation Heatmap"""
    print("Generating Correlation Matrix...")
    
    # Calculate daily percentage returns
    daily_returns = close_prices.pct_change().dropna()
    
    # Correlation matrix
    corr_matrix = daily_returns.corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, square=True, fmt=".2f")
    plt.title('Portfolio Correlation Matrix (Daily Returns)', fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/02_correlation_matrix.jpg", dpi=300)
    plt.close()


def plot_macd_grid():
    """Comparison 3: Stacked MACD Comparison"""
    print("Generating MACD Grid...")
    
    num_stocks = len(stock_data)
    fig, axes = plt.subplots(num_stocks, 1, figsize=(10, num_stocks * 2.5), sharex=True)
    
    for i, (name, df) in enumerate(stock_data.items()):
        # Get recent data (last 6 months for clearer view)
        recent = df.tail(126) 
        
        # Colors for Histogram
        hist_colors = ['green' if x >= 0 else 'red' for x in recent['Hist']]
        
        axes[i].bar(recent.index, recent['Hist'], color=hist_colors, alpha=0.6, label='MACD Hist')
        axes[i].plot(recent.index, recent['MACD'], color='blue', linewidth=1.5, label='MACD Line')
        axes[i].plot(recent.index, recent['Signal'], color='orange', linewidth=1.5, label='Signal Line')
        
        axes[i].set_title(name, fontsize=12, loc='left', pad=2)
        axes[i].grid(True, alpha=0.3)
        if i == 0: axes[i].legend(loc='upper left', fontsize='small')
    
    plt.xlabel('Date')
    plt.suptitle('Comparative MACD Trends (Last 6 Months)', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/04_comparative_macd.jpg", dpi=300)
    plt.close()

def plot_volume_activity():
    """Comparison 4: Relative Volume (RVOL) Heatmap"""
    print("Generating Volume Activity Heatmap...")
    
    # Extract RVOL for all companies
    rvol_df = pd.DataFrame()
    for name, df in stock_data.items():
        rvol_df[name] = df['RVOL']
    
    # Look at last 10 trading days
    recent_rvol = rvol_df.tail(10).transpose()
    
    # Format dates for x-axis
    cols = [d.strftime('%m-%d') for d in recent_rvol.columns]
    recent_rvol.columns = cols
    
    plt.figure(figsize=(10, 5))
    # Values > 1.0 mean higher than average volume. 
    # Center map at 1.0 (white), Red = High Vol, Blue = Low Vol
    sns.heatmap(recent_rvol, cmap="RdBu_r", center=1.0, annot=True, fmt=".1f", linewidths=0.5)
    
    plt.title('Relative Volume Ratio (Last 10 Days)\n(> 1.0 = Above Average Volume)', fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/05_volume_heatmap.jpg", dpi=300)
    plt.close()

# --- 3. EXECUTION ---

plot_normalized_performance()
plot_correlation_matrix()
plot_macd_grid()
plot_volume_activity()

print(f"\nAnalysis Complete. Check the '{output_dir}' folder for images.")

# --- ADD THIS TO YOUR IMPORTS ---
import matplotlib.colors as mcolors

# --- HELPER FUNCTION FOR RSI CALCULATION ---
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    # Use exponential moving average (standard RSI method)
    avg_gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    avg_loss = -delta.clip(upper=0).ewm(alpha=1/period, adjust=False).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# --- NEW FUNCTION FOR RSI HEATMAP ---
def plot_rsi_heatmap(stock_data_dict, output_folder):
    print("Generating RSI Heatmap...")
    
    rsi_df = pd.DataFrame()
    
    # Calculate RSI for each stock
    for name, df in stock_data_dict.items():
        # Ensure we don't modify the original dataframe in the loop blindly
        temp_rsi = calculate_rsi(df['Close'])
        rsi_df[name] = temp_rsi

    # Take the last 20 trading days for the heatmap
    recent_rsi = rsi_df.tail(20).transpose()
    
    # Format dates for x-axis to be readable
    cols = [d.strftime('%m-%d') for d in recent_rsi.columns]
    recent_rsi.columns = cols
    
    plt.figure(figsize=(12, 6))
    
    # CUSTOM COLOR MAP
    # Red = Overbought (>70)
    # Yellow = Neutral (50)
    # Green = Oversold (<30)
    # We create a custom diverging palette
    cmap = sns.diverging_palette(145, 10, s=100, l=50, n=20, as_cmap=True) 
    # (Green-ish for low, Red-ish for high)
    
    # Create Heatmap
    # vmin=20, vmax=80 focuses the color contrast on the important zones
    ax = sns.heatmap(recent_rsi, cmap=cmap, annot=True, fmt=".0f", 
                     linewidths=0.5, vmin=25, vmax=75, center=50)
    
    plt.title('Portfolio RSI Heatmap (Last 20 Days)\n>70: Overbought (Risk) | <30: Oversold (Opportunity)', fontsize=14)
    plt.tight_layout()
    
    save_path = f"{output_folder}/06_rsi_heatmap.jpg"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  [Saved] {save_path}")

# --- EXECUTION ---
# Assuming 'stock_data' is the dictionary you created in the previous code 
# containing the dataframes for each company.

# If you are running this as a standalone snippet, ensure 'stock_data' exists.
# If running inside the main script, just add this line at the end:

if 'stock_data' in locals():
    plot_rsi_heatmap(stock_data, output_dir)
else:
    print("Error: 'stock_data' dictionary not found. Run the data download step first.")