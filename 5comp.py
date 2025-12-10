import matplotlib
# Force non-interactive backend to prevent Tkinter errors
matplotlib.use('Agg') 

import yfinance as yf
import datetime
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import pandas as pd
import mplfinance as mpf
import numpy as np
import os

# --- CONFIGURATION ---
companies = {
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Mahindra & Mahindra": "M&M.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Infosys": "INFY.NS"
}

period_years = 2
days_back = period_years * 365
end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(days=days_back)

# --- COLOR PALETTE ---
COLORS = {
    'price':      '#0000FF',  # Blue
    'trend_line': '#800080',  # Purple

    # Moving Average Periods (General)
    'p10':        '#1E90FF',  
    'p12':        '#9400D3',  
    'p26':        '#FF8C00',  
    'p60':        '#B22222',  
    
    # Bollinger Bands
    'bb_mid':     '#00008B',  
    'bb_outer':   '#228B22',  
    
    # Volume & MACD
    'vol_sma':    '#800080',  
    'obv':        '#008080',  
    'macd_line':  '#0000FF',  
    'signal_line':'#FF4500',  
    
    # RSI 
    'rsi_line':   '#8A2BE2',  
    'rsi_bounds': '#708090',  
}

# --- HELPER FUNCTIONS ---
def calculate_rsi(series, period=14):
    """ Calculate RSI using Wilder's Smoothing Method """
    delta = series.diff()
    
    # Separate gains and losses
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)

    # Calculate Exponential Moving Average (Wilder's method uses alpha=1/period)
    avg_gain = gain.ewm(com=period-1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period-1, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def lwma(series, window):
    weights = np.arange(1, window + 1)
    sum_weights = weights.sum()
    def _lwma(x):
        if len(x) == window:
            return (x * weights).sum() / sum_weights
        return np.nan
    return series.rolling(window=window).apply(_lwma, raw=False)

def save_df_as_image(df, filename, title):
    if df.empty: return
    safe_filename = filename.replace("&", "and")
    fig, ax = plt.subplots(figsize=(12, (len(df.index) / 8) + 2))
    ax.axis('off')
    row_labels = [i.strftime('%Y-%m-%d') if isinstance(i, (datetime.date, pd.Timestamp)) else str(i) for i in df.index]
    table = ax.table(cellText=df.round(2).values, colLabels=df.columns, rowLabels=row_labels, 
                     loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    ax.set_title(title, fontsize=14, loc='center', pad=20)
    plt.tight_layout()
    try:
        plt.savefig(safe_filename, format='jpg', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] Table: {safe_filename}")
    except Exception as e:
        print(f"  [Error] saving table: {e}")

def add_custom_legend(ax, labels_colors, loc='best'):
    handles = []
    for label, color_def in labels_colors.items():
        linestyle = '-'
        color = color_def
        if '--' in color_def:
            color = color_def.replace('--', '')
            linestyle = '--'
        line = mlines.Line2D([], [], color=color, linewidth=2, linestyle=linestyle, label=label)
        handles.append(line)
    ax.legend(handles=handles, loc=loc, frameon=True, fancybox=True, shadow=True, framealpha=0.9, facecolor='white', fontsize='medium')

def process_company(company_name, ticker):
    print(f"\n{'='*60}")
    print(f"Processing: {company_name} ({ticker})")
    print(f"{'='*60}")

    # --- 1. DATA DOWNLOAD ---
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")
        return

    # --- 2. DATA CLEANING ---
    if isinstance(data.columns, pd.MultiIndex):
        try: data.columns = data.columns.droplevel(1)
        except: pass
    if data.columns.name == 'Price': data.columns.name = None

    columns_to_process = ['Open', 'High', 'Low', 'Close', 'Volume']
    existing_columns = [col for col in columns_to_process if col in data.columns]
    if not existing_columns: return

    for col in existing_columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    data.dropna(subset=existing_columns, inplace=True)
    if data.empty: return

    # --- 3. INDICATOR CALCULATIONS ---
    if 'Close' in data.columns:
        
        # A. Moving Averages
        periods = [10, 12, 26, 60]
        for w in periods:
            data[f'SMA_{w}'] = data['Close'].rolling(window=w).mean()
            data[f'EMA_{w}'] = data['Close'].ewm(span=w, adjust=False).mean()
            data[f'LWMA_{w}'] = lwma(data['Close'], window=w)
        
        # B. Bollinger Bands
        bb_win = 20
        std_dev = data['Close'].rolling(window=bb_win).std()
        
        # SMA BB
        data['BB_SMA_Mid'] = data['Close'].rolling(window=bb_win).mean()
        data['BB_SMA_Up'] = data['BB_SMA_Mid'] + (std_dev * 2)
        data['BB_SMA_Lo'] = data['BB_SMA_Mid'] - (std_dev * 2)
        
        # EMA BB
        data['BB_EMA_Mid'] = data['Close'].ewm(span=bb_win, adjust=False).mean()
        data['BB_EMA_Up'] = data['BB_EMA_Mid'] + (std_dev * 2)
        data['BB_EMA_Lo'] = data['BB_EMA_Mid'] - (std_dev * 2)
        
        # LWMA BB
        data['BB_LWMA_Mid'] = lwma(data['Close'], window=bb_win)
        data['BB_LWMA_Up'] = data['BB_LWMA_Mid'] + (std_dev * 2)
        data['BB_LWMA_Lo'] = data['BB_LWMA_Mid'] - (std_dev * 2)

        # C. MACD
        data['EMA_12_MACD'] = data['Close'].ewm(span=12, adjust=False).mean()
        data['EMA_26_MACD'] = data['Close'].ewm(span=26, adjust=False).mean()
        data['MACD_Line'] = data['EMA_12_MACD'] - data['EMA_26_MACD']
        data['Signal_Line'] = data['MACD_Line'].ewm(span=9, adjust=False).mean()
        data['MACD_Hist'] = data['MACD_Line'] - data['Signal_Line']

        # D. MACD BB
        macd_bb_win = 20
        macd_std = data['MACD_Line'].rolling(window=macd_bb_win).std()
        data['MACD_BB_SMA'] = data['MACD_Line'].rolling(window=macd_bb_win).mean()
        data['MACD_BB_Up'] = data['MACD_BB_SMA'] + (macd_std * 2)
        data['MACD_BB_Lo'] = data['MACD_BB_SMA'] - (macd_std * 2)

        # E. Volume
        if 'Volume' in data.columns:
            data['Vol_SMA_20'] = data['Volume'].rolling(window=20).mean()
            data['OBV'] = (np.sign(data['Close'].diff()) * data['Volume']).fillna(0).cumsum()

        # F. TREND LINE
        # 1. Trend Line (Numpy)
        data['Date_Ord'] = np.arange(len(data))
        slope, intercept = np.polyfit(data['Date_Ord'], data['Close'], 1)
        data['Trend_Line'] = (slope * data['Date_Ord']) + intercept
        
        # G. RSI (14 Period)
        data['RSI_14'] = calculate_rsi(data['Close'], period=14)
        # Create constant columns for plotting lines at 70 and 30
        data['RSI_70'] = 70
        data['RSI_30'] = 30

    fname_ticker = ticker.replace("&", "and")

    # --- 4. GRAPH GENERATION ---
    print("  Generating Graphs...")
    
    mc = mpf.make_marketcolors(up='g', down='r', inherit=True)
    s = mpf.make_mpf_style(marketcolors=mc)

    # ------------------------------------------------------------------
    # GRAPH 1: DAILY CLOSING PRICE (Simple Line + Trend)
    # ------------------------------------------------------------------
    apds_main = [
        mpf.make_addplot(data['Trend_Line'], color=COLORS['trend_line'], width=2)
    ]

    fig, axes = mpf.plot(data, type='line', style=s, volume=False,
                         linecolor=COLORS['price'],
                         addplot=apds_main,
                         title=f'{ticker} Daily Closing Price',
                         ylabel='Closing Price (INR)',
                         returnfig=True, figsize=(15, 8))
    
    add_custom_legend(axes[0], {
        'Closing Price': COLORS['price'],
        'Trend Line': COLORS['trend_line']
    }, loc='upper left')

    fig.savefig(f'{fname_ticker}_01_Daily_Price.jpg', bbox_inches='tight')
    plt.close(fig)
    print(f"  [Saved] {fname_ticker}_01_Daily_Price.jpg")

    # ------------------------------------------------------------------
    # GRAPH 2: SMA Analysis
    # ------------------------------------------------------------------
    apds_sma = [
        mpf.make_addplot(data['SMA_10'], color=COLORS['p10'], width=1.5),
        mpf.make_addplot(data['SMA_12'], color=COLORS['p12'], width=1.5),
        mpf.make_addplot(data['SMA_26'], color=COLORS['p26'], width=1.5),
        mpf.make_addplot(data['SMA_60'], color=COLORS['p60'], width=1.5)
    ]
    fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_sma,
                         title=f'{company_name} - SMA Analysis', returnfig=True, figsize=(12, 8))
    add_custom_legend(axes[0], {'SMA 10': COLORS['p10'], 'SMA 12': COLORS['p12'], 'SMA 26': COLORS['p26'], 'SMA 60': COLORS['p60']})
    fig.savefig(f'{fname_ticker}_02_SMA_All.jpg', bbox_inches='tight')
    plt.close(fig)
    print(f"  [Saved] {fname_ticker}_02_SMA_All.jpg")

    # ------------------------------------------------------------------
    # GRAPH 3: EMA Analysis
    # ------------------------------------------------------------------
    apds_ema = [
        mpf.make_addplot(data['EMA_10'], color=COLORS['p10'], width=1.5),
        mpf.make_addplot(data['EMA_12'], color=COLORS['p12'], width=1.5),
        mpf.make_addplot(data['EMA_26'], color=COLORS['p26'], width=1.5),
        mpf.make_addplot(data['EMA_60'], color=COLORS['p60'], width=1.5)
    ]
    fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_ema,
                         title=f'{company_name} - EMA Analysis', returnfig=True, figsize=(12, 8))
    add_custom_legend(axes[0], {'EMA 10': COLORS['p10'], 'EMA 12': COLORS['p12'], 'EMA 26': COLORS['p26'], 'EMA 60': COLORS['p60']})
    fig.savefig(f'{fname_ticker}_03_EMA_All.jpg', bbox_inches='tight')
    plt.close(fig)
    print(f"  [Saved] {fname_ticker}_03_EMA_All.jpg")

    # ------------------------------------------------------------------
    # GRAPH 4: LWMA Analysis
    # ------------------------------------------------------------------
    apds_lwma = [
        mpf.make_addplot(data['LWMA_10'], color=COLORS['p10'], width=1.5),
        mpf.make_addplot(data['LWMA_12'], color=COLORS['p12'], width=1.5),
        mpf.make_addplot(data['LWMA_26'], color=COLORS['p26'], width=1.5),
        mpf.make_addplot(data['LWMA_60'], color=COLORS['p60'], width=1.5)
    ]
    fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_lwma,
                         title=f'{company_name} - LWMA Analysis', returnfig=True, figsize=(12, 8))
    add_custom_legend(axes[0], {'LWMA 10': COLORS['p10'], 'LWMA 12': COLORS['p12'], 'LWMA 26': COLORS['p26'], 'LWMA 60': COLORS['p60']})
    fig.savefig(f'{fname_ticker}_04_LWMA_All.jpg', bbox_inches='tight')
    plt.close(fig)
    print(f"  [Saved] {fname_ticker}_04_LWMA_All.jpg")

    # ------------------------------------------------------------------
    # GRAPH 5, 6, 7: Bollinger Bands (Price)
    # ------------------------------------------------------------------
    # 5. SMA BB
    if 'BB_SMA_Mid' in data.columns:
        apds = [
            mpf.make_addplot(data['BB_SMA_Up'], color=COLORS['bb_outer'], width=0.8, linestyle='--'),
            mpf.make_addplot(data['BB_SMA_Lo'], color=COLORS['bb_outer'], width=0.8, linestyle='--'),
            mpf.make_addplot(data['BB_SMA_Mid'], color=COLORS['bb_mid'], width=1.5)
        ]
        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds, title=f'{company_name} - BB (SMA)', returnfig=True, figsize=(12, 8))
        add_custom_legend(axes[0], {'BB Up/Low': COLORS['bb_outer']+'--', 'BB Mid': COLORS['bb_mid']})
        fig.savefig(f'{fname_ticker}_05_BB_SMA.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_05_BB_SMA.jpg")

    # 6. EMA BB
    if 'BB_EMA_Mid' in data.columns:
        apds = [
            mpf.make_addplot(data['BB_EMA_Up'], color=COLORS['bb_outer'], width=0.8, linestyle='--'),
            mpf.make_addplot(data['BB_EMA_Lo'], color=COLORS['bb_outer'], width=0.8, linestyle='--'),
            mpf.make_addplot(data['BB_EMA_Mid'], color=COLORS['bb_mid'], width=1.5)
        ]
        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds, title=f'{company_name} - BB (EMA)', returnfig=True, figsize=(12, 8))
        add_custom_legend(axes[0], {'BB Up/Low': COLORS['bb_outer']+'--', 'BB Mid': COLORS['bb_mid']})
        fig.savefig(f'{fname_ticker}_06_BB_EMA.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_06_BB_EMA.jpg")

    # 7. LWMA BB
    if 'BB_LWMA_Mid' in data.columns:
        apds = [
            mpf.make_addplot(data['BB_LWMA_Up'], color=COLORS['bb_outer'], width=0.8, linestyle='--'),
            mpf.make_addplot(data['BB_LWMA_Lo'], color=COLORS['bb_outer'], width=0.8, linestyle='--'),
            mpf.make_addplot(data['BB_LWMA_Mid'], color=COLORS['bb_mid'], width=1.5)
        ]
        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds, title=f'{company_name} - BB (LWMA)', returnfig=True, figsize=(12, 8))
        add_custom_legend(axes[0], {'BB Up/Low': COLORS['bb_outer']+'--', 'BB Mid': COLORS['bb_mid']})
        fig.savefig(f'{fname_ticker}_07_BB_LWMA.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_07_BB_LWMA.jpg")

    # ------------------------------------------------------------------
    # GRAPH 8: MACD Analysis (Standard)
    # ------------------------------------------------------------------
    if 'MACD_Line' in data.columns:
        hist_colors = ['g' if v >= 0 else 'r' for v in data['MACD_Hist']]
        apds_macd = [
            mpf.make_addplot(data['MACD_Line'], panel=1, color=COLORS['macd_line'], width=1.5, ylabel='MACD'),
            mpf.make_addplot(data['Signal_Line'], panel=1, color=COLORS['signal_line'], width=1.5),
            mpf.make_addplot(data['MACD_Hist'], panel=1, type='bar', color=hist_colors, alpha=0.5)
        ]
        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_macd,
                             title=f'{company_name} - MACD', returnfig=True, panel_ratios=(2, 1), figsize=(12, 8))
        add_custom_legend(axes[2], {'MACD': COLORS['macd_line'], 'Signal': COLORS['signal_line']})
        fig.savefig(f'{fname_ticker}_08_MACD.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_08_MACD.jpg")

    # ------------------------------------------------------------------
    # GRAPH 9: Volume Analysis
    # ------------------------------------------------------------------
    if 'OBV' in data.columns:
        apds_vol = [
            mpf.make_addplot(data['Vol_SMA_20'], panel=1, color=COLORS['vol_sma'], width=1.5),
            mpf.make_addplot(data['OBV'], panel=2, color=COLORS['obv'], width=1.5, ylabel='OBV')
        ]
        fig, axes = mpf.plot(data, type='candle', style=s, volume=True, addplot=apds_vol,
                             title=f'{company_name} - Volume + OBV', returnfig=True, panel_ratios=(2, 1, 1), figsize=(12, 9))
        add_custom_legend(axes[2], {'Vol SMA (20)': COLORS['vol_sma']})
        add_custom_legend(axes[4], {'OBV': COLORS['obv']})
        fig.savefig(f'{fname_ticker}_09_Volume_Analysis.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_09_Volume_Analysis.jpg")

    # ------------------------------------------------------------------
    # GRAPH 10: MACD BOLLINGER BANDS
    # ------------------------------------------------------------------
    if 'MACD_BB_SMA' in data.columns:
        apds_macd_bb = [
            mpf.make_addplot(data['MACD_BB_Up'], panel=1, color=COLORS['bb_outer'], linestyle='--', width=1.0),
            mpf.make_addplot(data['MACD_BB_Lo'], panel=1, color=COLORS['bb_outer'], linestyle='--', width=1.0),
            mpf.make_addplot(data['MACD_BB_SMA'], panel=1, color=COLORS['bb_mid'], width=1.5),
            mpf.make_addplot(data['MACD_Line'], panel=1, color=COLORS['macd_line'], width=1.5, ylabel='MACD + BB')
        ]
        
        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_macd_bb,
                             title=f'{company_name} - MACD Bollinger Bands',
                             returnfig=True, panel_ratios=(2, 1), figsize=(12, 8))
        
        add_custom_legend(axes[2], {
            'MACD Line': COLORS['macd_line'],
            'BB Bounds': COLORS['bb_outer'] + '--',
            'BB Basis (MACD SMA)': COLORS['bb_mid']
        })
        
        fig.savefig(f'{fname_ticker}_10_MACD_BB.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_10_MACD_BB.jpg")

    # ------------------------------------------------------------------
    # GRAPH 11: 60-Period MA Comparison (SMA vs EMA vs LWMA)
    # ------------------------------------------------------------------
    if all(k in data.columns for k in ['SMA_60', 'EMA_60', 'LWMA_60']):
        # Define high-contrast colors for comparison
        c_sma = '#1E90FF'  # DodgerBlue
        c_ema = '#FF8C00'  # DarkOrange
        c_lwma = '#FF00FF' # Magenta
        
        apds_compare = [
            mpf.make_addplot(data['SMA_60'], color=c_sma, width=2.0),
            mpf.make_addplot(data['EMA_60'], color=c_ema, width=2.0),
            mpf.make_addplot(data['LWMA_60'], color=c_lwma, width=2.0)
        ]
        
        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_compare,
                             title=f'{company_name} - 60-Period MA Comparison (Lag Analysis)',
                             returnfig=True, figsize=(12, 8))
        
        add_custom_legend(axes[0], {
            'SMA 60 (Lagging)': c_sma,
            'EMA 60 (Faster)': c_ema,
            'LWMA 60 (Fastest)': c_lwma
        })
        
        fig.savefig(f'{fname_ticker}_11_MA_Comparison_60.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_11_MA_Comparison_60.jpg")
        
        
    # ------------------------------------------------------------------
    # GRAPH 12: RSI Analysis (Price + RSI)
    # ------------------------------------------------------------------
    if 'RSI_14' in data.columns:
        apds_rsi = [
            # Plot RSI Line
            mpf.make_addplot(data['RSI_14'], panel=1, color=COLORS['rsi_line'], width=1.5, ylabel='RSI (14)'),
            # Plot Upper Bound (70)
            mpf.make_addplot(data['RSI_70'], panel=1, color=COLORS['rsi_bounds'], linestyle='--', width=1.0),
            # Plot Lower Bound (30)
            mpf.make_addplot(data['RSI_30'], panel=1, color=COLORS['rsi_bounds'], linestyle='--', width=1.0)
        ]

        fig, axes = mpf.plot(data, type='candle', style=s, volume=False, addplot=apds_rsi,
                             title=f'{company_name} - RSI Analysis',
                             returnfig=True, panel_ratios=(2, 1), figsize=(12, 8))
        
        add_custom_legend(axes[2], {
            'RSI (14)': COLORS['rsi_line'],
            'Bounds (70/30)': COLORS['rsi_bounds'] + '--'
        })

        fig.savefig(f'{fname_ticker}_12_RSI.jpg', bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] {fname_ticker}_12_RSI.jpg")

    # --- 5. TABLE GENERATION ---
    print("  Generating Tables...")
    summary_cols = ['Close', 'Trend_Line', 'MACD_Line', 'OBV']
    if all(c in data.columns for c in summary_cols):
        save_df_as_image(data[summary_cols].tail(20), f'{fname_ticker}_Summary_Table.jpg', f'{company_name} Summary')

    plt.close('all') 

# --- MAIN EXECUTION LOOP ---
for name, ticker_symbol in companies.items():
    process_company(name, ticker_symbol)

print("\nAll companies processed successfully.")