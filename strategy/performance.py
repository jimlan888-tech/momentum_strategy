# -*- coding: utf-8 -*-
"""
策略性能分析模块
"""
import pandas as pd
import numpy as np
from typing import Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
import platform
import os

class PerformanceAnalyzer:
    def __init__(self):
        # 设置中文字体
        self._set_chinese_font()
        
        # 更新matplotlib样式设置
        try:
            plt.style.use('seaborn-v0_8')
        except:
            plt.style.use('seaborn')
        sns.set_palette("husl")
    
    def _set_chinese_font(self):
        """设置中文字体"""
        # 获取系统类型
        system = platform.system()
        
        if system == 'Windows':
            # Windows系统
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        elif system == 'Darwin':
            # macOS系统
            plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
        else:
            # Linux系统
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'WenQuanYi Micro Hei']
            plt.rcParams['axes.unicode_minus'] = False
        
        # 设置其他字体参数
        plt.rcParams['font.size'] = 10
        print(f"字体设置完成，系统: {system}")
    
    def calculate_metrics(self, strategy_returns: pd.Series, benchmark_returns: pd.Series) -> dict:
        """
        计算策略性能指标
        """
        # 确保数据对齐
        aligned_data = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
        strategy_aligned = aligned_data.iloc[:, 0]
        benchmark_aligned = aligned_data.iloc[:, 1]
        
        if len(strategy_aligned) == 0:
            return {}
        
        # 年化收益率
        total_days = len(strategy_aligned)
        annual_return_strategy = (1 + strategy_aligned).prod() ** (252 / total_days) - 1
        annual_return_benchmark = (1 + benchmark_aligned).prod() ** (252 / total_days) - 1
        
        # 年化波动率
        annual_volatility_strategy = strategy_aligned.std() * np.sqrt(252)
        annual_volatility_benchmark = benchmark_aligned.std() * np.sqrt(252)
        
        # 夏普比率
        risk_free_rate = 0.03  # 假设无风险利率3%
        sharpe_strategy = (annual_return_strategy - risk_free_rate) / annual_volatility_strategy if annual_volatility_strategy != 0 else 0
        sharpe_benchmark = (annual_return_benchmark - risk_free_rate) / annual_volatility_benchmark if annual_volatility_benchmark != 0 else 0
        
        # 最大回撤
        cumulative_strategy = (1 + strategy_aligned).cumprod()
        cumulative_benchmark = (1 + benchmark_aligned).cumprod()
        
        max_drawdown_strategy = self._calculate_max_drawdown(cumulative_strategy)
        max_drawdown_benchmark = self._calculate_max_drawdown(cumulative_benchmark)
        
        # 胜率
        win_rate_strategy = (strategy_aligned > 0).mean()
        win_rate_benchmark = (benchmark_aligned > 0).mean()
        
        # Calmar比率
        calmar_strategy = annual_return_strategy / abs(max_drawdown_strategy) if max_drawdown_strategy != 0 else 0
        calmar_benchmark = annual_return_benchmark / abs(max_drawdown_benchmark) if max_drawdown_benchmark != 0 else 0
        
        metrics = {
            '年化收益率_策略': annual_return_strategy,
            '年化收益率_基准': annual_return_benchmark,
            '年化波动率_策略': annual_volatility_strategy,
            '年化波动率_基准': annual_volatility_benchmark,
            '夏普比率_策略': sharpe_strategy,
            '夏普比率_基准': sharpe_benchmark,
            '最大回撤_策略': max_drawdown_strategy,
            '最大回撤_基准': max_drawdown_benchmark,
            '胜率_策略': win_rate_strategy,
            '胜率_基准': win_rate_benchmark,
            'Calmar比率_策略': calmar_strategy,
            'Calmar比率_基准': calmar_benchmark,
            '超额收益': annual_return_strategy - annual_return_benchmark
        }
        
        return metrics
    
    def _calculate_max_drawdown(self, cumulative_returns: pd.Series) -> float:
        """计算最大回撤"""
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown.min()
    
    def plot_performance(self, strategy_returns: pd.Series, benchmark_returns: pd.Series, 
                        cumulative_strategy: pd.Series, cumulative_benchmark: pd.Series):
        """
        绘制性能图表
        """
        if len(strategy_returns) == 0:
            print("无数据可绘制")
            return
            
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('白酒食品饮料动量策略性能分析', fontsize=16, fontweight='bold')
        
        # 累计收益率对比
        axes[0, 0].plot(cumulative_strategy.index, cumulative_strategy.values, 
                       label='动量策略', linewidth=2)
        axes[0, 0].plot(cumulative_benchmark.index, cumulative_benchmark.values, 
                       label='沪深300', linewidth=2, linestyle='--')
        axes[0, 0].set_title('累计收益率对比', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('累计收益率', fontsize=10)
        axes[0, 0].legend(fontsize=9)
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 收益率分布
        axes[0, 1].hist(strategy_returns, bins=50, alpha=0.7, label='动量策略', density=True, color='blue')
        axes[0, 1].hist(benchmark_returns, bins=50, alpha=0.7, label='沪深300', density=True, color='orange')
        axes[0, 1].set_title('收益率分布对比', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('日收益率', fontsize=10)
        axes[0, 1].set_ylabel('密度', fontsize=10)
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 回撤曲线
        strategy_drawdown = self._calculate_drawdown_series(cumulative_strategy)
        benchmark_drawdown = self._calculate_drawdown_series(cumulative_benchmark)
        
        axes[1, 0].fill_between(strategy_drawdown.index, strategy_drawdown.values, 0, 
                               alpha=0.7, label='策略回撤', color='red')
        axes[1, 0].fill_between(benchmark_drawdown.index, benchmark_drawdown.values, 0, 
                               alpha=0.7, label='基准回撤', color='gray')
        axes[1, 0].set_title('回撤对比', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('回撤', fontsize=10)
        axes[1, 0].set_xlabel('日期', fontsize=10)
        axes[1, 0].legend(fontsize=9)
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 月度收益率热力图
        try:
            monthly_returns = self._calculate_monthly_returns(strategy_returns)
            if not monthly_returns.empty:
                # 确保热力图的标签是中文
                monthly_returns.index = [f'{i}月' for i in range(1, 13)]
                sns.heatmap(monthly_returns, annot=True, fmt='.2%', cmap='RdYlGn', 
                           center=0, ax=axes[1, 1], cbar_kws={'label': '收益率'})
                axes[1, 1].set_title('月度收益率热力图(%)', fontsize=12, fontweight='bold')
                # 设置热力图标签为中文
                for text in axes[1, 1].texts:
                    text.set_fontsize(8)
            else:
                self._create_empty_plot(axes[1, 1], '月度收益率热力图\n(数据不足)')
        except Exception as e:
            print(f"生成热力图时出错: {e}")
            self._create_empty_plot(axes[1, 1], '月度收益率热力图\n(生成失败)')
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.94)
        plt.show()
    
    def _create_empty_plot(self, ax, title):
        """创建空图表"""
        ax.text(0.5, 0.5, title, ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _calculate_drawdown_series(self, cumulative_returns: pd.Series) -> pd.Series:
        """计算回撤序列"""
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown
    
    def _calculate_monthly_returns(self, returns: pd.Series) -> pd.DataFrame:
        """计算月度收益率"""
        # 确保索引是datetime类型
        if not isinstance(returns.index, pd.DatetimeIndex):
            returns.index = pd.to_datetime(returns.index)
        
        # 创建年份和月份的MultiIndex
        returns_df = returns.reset_index()
        returns_df.columns = ['date', 'return']
        returns_df['year'] = returns_df['date'].dt.year
        returns_df['month'] = returns_df['date'].dt.month
        
        # 计算月度收益率
        monthly_returns = returns_df.groupby(['year', 'month'])['return'].apply(
            lambda x: (1 + x).prod() - 1
        )
        
        if len(monthly_returns) == 0:
            return pd.DataFrame()
        
        # 重新组织数据格式
        monthly_returns = monthly_returns.unstack(level=0)
        
        # 确保有12个月的数据
        all_months = range(1, 13)
        monthly_returns = monthly_returns.reindex(all_months)
        monthly_returns.index = [f'{i}月' for i in all_months]
        
        return monthly_returns
    
    def generate_report(self, metrics: dict, stock_data: dict, signals_df: pd.DataFrame):
        """
        生成详细分析报告
        """
        print("=" * 60)
        print("           白酒食品饮料动量策略分析报告")
        print("=" * 60)
        
        if not metrics:
            print("无有效性能指标数据")
            return
            
        print(f"\n1. 策略基本信息:")
        print(f"   - 股票数量: {len(stock_data)}")
        if not signals_df.empty:
            print(f"   - 回测期间: {signals_df['date'].min().strftime('%Y-%m-%d')} 至 {signals_df['date'].max().strftime('%Y-%m-%d')}")
            print(f"   - 交易信号数量: {len(signals_df)}")
        
        print(f"\n2. 性能指标对比:")
        print(f"   - 年化收益率: 策略 {metrics['年化收益率_策略']:.2%} vs 基准 {metrics['年化收益率_基准']:.2%}")
        print(f"   - 年化波动率: 策略 {metrics['年化波动率_策略']:.2%} vs 基准 {metrics['年化波动率_基准']:.2%}")
        print(f"   - 夏普比率: 策略 {metrics['夏普比率_策略']:.2f} vs 基准 {metrics['夏普比率_基准']:.2f}")
        print(f"   - 最大回撤: 策略 {metrics['最大回撤_策略']:.2%} vs 基准 {metrics['最大回撤_基准']:.2%}")
        print(f"   - 胜率: 策略 {metrics['胜率_策略']:.2%} vs 基准 {metrics['胜率_基准']:.2%}")
        print(f"   - 超额收益: {metrics['超额收益']:.2%}")
        
        print(f"\n3. 策略评价:")
        if metrics['超额收益'] > 0:
            print("   ✅ 策略表现优于基准指数")
        else:
            print("   ❌ 策略表现未跑赢基准指数")
            
        if metrics['夏普比率_策略'] > metrics['夏普比率_基准']:
            print("   ✅ 策略风险调整后收益优于基准")
        else:
            print("   ❌ 策略风险调整后收益未优于基准")
            
        if metrics['最大回撤_策略'] < metrics['最大回撤_基准']:
            print("   ✅ 策略风险控制优于基准")
        else:
            print("   ❌ 策略风险控制未优于基准")