# -*- coding: utf-8 -*-
"""
动量策略实现模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta

class MomentumStrategy:
    def __init__(self, momentum_period=20, holding_period=10, top_n=10):
        """
        初始化动量策略
        
        Parameters:
        -----------
        momentum_period : int
            动量计算周期
        holding_period : int
            持有周期
        top_n : int
            每期选择前N只股票
        """
        self.momentum_period = momentum_period
        self.holding_period = holding_period
        self.top_n = top_n
        
    def calculate_momentum(self, price_data: pd.Series) -> float:
        """
        计算动量因子
        """
        if len(price_data) < self.momentum_period + 1:
            return np.nan
        
        current_price = price_data.iloc[-1]
        past_price = price_data.iloc[-self.momentum_period-1]
        
        if past_price == 0 or np.isnan(current_price) or np.isnan(past_price):
            return np.nan
            
        return current_price / past_price - 1
    
    def generate_signals(self, stock_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        生成交易信号
        """
        all_signals = []
        
        # 获取所有有效日期
        all_dates = []
        for data in stock_data.values():
            all_dates.extend(data['date'].tolist())
        
        all_dates = sorted(set(all_dates))
        
        # 只选择交易日（避免周末）
        trading_dates = [date for date in all_dates if date.weekday() < 5]
        
        print(f"总交易日数: {len(trading_dates)}")
        
        # 按调仓周期选择调仓日
        rebalance_dates = trading_dates[::self.holding_period]
        
        for current_date in rebalance_dates:
            date_str = current_date.strftime('%Y-%m-%d')
            
            # 计算每只股票在当前日期的动量
            momentums = {}
            
            for code, data in stock_data.items():
                # 找到当前日期之前的数据
                hist_data = data[data['date'] <= current_date]
                if len(hist_data) < self.momentum_period + 1:
                    continue
                
                # 计算动量
                momentum = self.calculate_momentum(hist_data['close'])
                
                if not np.isnan(momentum):
                    momentums[code] = momentum
            
            # 选择动量最强的top_n只股票
            if len(momentums) >= self.top_n:
                sorted_stocks = sorted(momentums.items(), key=lambda x: x[1], reverse=True)
                selected_stocks = sorted_stocks[:self.top_n]
                
                for code, momentum in selected_stocks:
                    all_signals.append({
                        'date': current_date,
                        'code': code,
                        'momentum': momentum,
                        'signal': 1  # 买入信号
                    })
        
        signals_df = pd.DataFrame(all_signals)
        return signals_df
    
    def backtest(self, stock_data: Dict[str, pd.DataFrame], signals_df: pd.DataFrame) -> pd.DataFrame:
        """
        策略回测
        """
        if signals_df.empty:
            print("警告: 无交易信号")
            return pd.DataFrame()
            
        # 创建持仓记录
        holdings = []
        current_positions = {}
        
        # 获取所有调仓日期
        rebalance_dates = sorted(signals_df['date'].unique())
        
        # 获取所有交易日
        all_trading_days = []
        for data in stock_data.values():
            all_trading_days.extend(data['date'].tolist())
        all_trading_days = sorted(set(all_trading_days))
        
        print(f"回测期间: {all_trading_days[0]} 至 {all_trading_days[-1]}")
        
        current_rebalance_idx = 0
        
        for i, current_date in enumerate(all_trading_days):
            # 检查是否是调仓日
            if (current_rebalance_idx < len(rebalance_dates) and 
                current_date >= rebalance_dates[current_rebalance_idx]):
                
                # 清空当前持仓
                current_positions = {}
                
                # 获取当前调仓日的信号
                daily_signals = signals_df[signals_df['date'] == rebalance_dates[current_rebalance_idx]]
                
                # 等权重分配
                if len(daily_signals) > 0:
                    weight = 1.0 / len(daily_signals)
                    
                    for _, signal in daily_signals.iterrows():
                        code = signal['code']
                        current_positions[code] = weight
                
                current_rebalance_idx += 1
            
            # 计算当日组合收益率
            daily_return = 0
            valid_positions = 0
            
            for code, weight in current_positions.items():
                if code in stock_data:
                    stock_df = stock_data[code]
                    price_data_today = stock_df[stock_df['date'] == current_date]
                    
                    if not price_data_today.empty:
                        # 找到下一个交易日
                        if i + 1 < len(all_trading_days):
                            next_date = all_trading_days[i + 1]
                            price_data_next = stock_df[stock_df['date'] == next_date]
                            
                            if not price_data_next.empty:
                                current_price = price_data_today['close'].iloc[0]
                                next_price = price_data_next['close'].iloc[0]
                                
                                if current_price > 0 and not np.isnan(current_price) and not np.isnan(next_price):
                                    stock_return = (next_price - current_price) / current_price
                                    daily_return += weight * stock_return
                                    valid_positions += 1
            
            holdings.append({
                'date': current_date,
                'portfolio_return': daily_return,
                'position_count': len(current_positions),
                'valid_trades': valid_positions
            })
        
        portfolio_returns = pd.DataFrame(holdings)
        if not portfolio_returns.empty:
            portfolio_returns['cumulative_return'] = (1 + portfolio_returns['portfolio_return']).cumprod() - 1
        
        return portfolio_returns