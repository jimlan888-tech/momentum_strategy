# -*- coding: utf-8 -*-
"""
主执行文件 - 白酒食品饮料动量策略回测
"""
import pandas as pd
import numpy as np
import warnings
import os
import sys

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

warnings.filterwarnings('ignore')

# 现在可以正确导入模块了
from data.data_loader import DataLoader
from data.stock_list import WHITE_WINE_FOOD_STOCKS
from strategy.momentum import MomentumStrategy
from strategy.performance import PerformanceAnalyzer, PerformanceAnalyzerEN
from config import DATA_CONFIG, STRATEGY_CONFIG, BENCHMARK

# 设置是否使用中文图表
USE_CHINESE = True

def main():
    print("开始执行白酒食品饮料动量策略回测...")
    print("=" * 50)
    
    try:
        # 初始化数据加载器
        print("1. 初始化数据加载器...")
        data_loader = DataLoader()
        
        # 获取股票数据
        print("2. 获取股票数据...")
        stock_data = data_loader.get_multiple_stocks_data(
            WHITE_WINE_FOOD_STOCKS,
            DATA_CONFIG['start_date'],
            DATA_CONFIG['end_date'],
            DATA_CONFIG['adjust_type']
        )
        
        if not stock_data:
            print("错误: 未能获取任何股票数据")
            return
        
        print(f"成功获取 {len(stock_data)} 只股票数据")
        
        # 获取基准数据
        print("3. 获取沪深300基准数据...")
        benchmark_data = data_loader.get_index_data(
            BENCHMARK,
            DATA_CONFIG['start_date'],
            DATA_CONFIG['end_date']
        )
        
        if benchmark_data is None:
            print("错误: 未能获取基准数据")
            return
        
        # 初始化动量策略
        print("4. 初始化动量策略...")
        strategy = MomentumStrategy(
            momentum_period=STRATEGY_CONFIG['momentum_period'],
            holding_period=STRATEGY_CONFIG['holding_period'],
            top_n=STRATEGY_CONFIG['top_n']
        )
        
        # 生成交易信号
        print("5. 生成交易信号...")
        signals_df = strategy.generate_signals(stock_data)
        
        if signals_df.empty:
            print("错误: 未能生成交易信号")
            return
            
        print(f"生成 {len(signals_df)} 个交易信号")
        
        # 执行回测
        print("6. 执行策略回测...")
        portfolio_returns = strategy.backtest(stock_data, signals_df)
        
        if portfolio_returns.empty:
            print("错误: 回测失败")
            return
        
        # 准备基准收益率数据
        benchmark_data = benchmark_data.sort_values('date')
        benchmark_data['return'] = benchmark_data['close'].pct_change()
        benchmark_returns = benchmark_data.set_index('date')['return'].dropna()
        
        # 准备策略收益率数据
        strategy_returns = portfolio_returns.set_index('date')['portfolio_return'].dropna()
        
        # 对齐数据
        common_index = strategy_returns.index.intersection(benchmark_returns.index)
        if len(common_index) == 0:
            print("错误: 策略收益率和基准收益率无重叠日期")
            return
            
        strategy_aligned = strategy_returns.loc[common_index]
        benchmark_aligned = benchmark_returns.loc[common_index]
        
        returns_comparison = pd.DataFrame({
            'strategy_return': strategy_aligned,
            'benchmark_return': benchmark_aligned
        }).dropna()
        
        print(f"有效回测期间: {returns_comparison.index.min()} 至 {returns_comparison.index.max()}")
        print(f"有效交易日数: {len(returns_comparison)}")
        
        # 性能分析
        print("7. 进行性能分析...")
        
        # 根据设置选择分析器
        if USE_CHINESE:
            analyzer = PerformanceAnalyzer()
        else:
            analyzer = PerformanceAnalyzerEN()
        
        # 计算累计收益率
        cumulative_strategy = (1 + returns_comparison['strategy_return']).cumprod() - 1
        cumulative_benchmark = (1 + returns_comparison['benchmark_return']).cumprod() - 1
        
        # 计算性能指标
        metrics = analyzer.calculate_metrics(
            returns_comparison['strategy_return'],
            returns_comparison['benchmark_return']
        )
        
        # 生成报告和图表
        if USE_CHINESE:
            analyzer.generate_report(metrics, stock_data, signals_df)
            analyzer.plot_performance(
                returns_comparison['strategy_return'],
                returns_comparison['benchmark_return'],
                cumulative_strategy,
                cumulative_benchmark
            )
        else:
            analyzer.plot_performance_en(
                returns_comparison['strategy_return'],
                returns_comparison['benchmark_return'],
                cumulative_strategy,
                cumulative_benchmark
            )
        
        # 保存结果
        print("8. 保存结果...")
        results = {
            'signals': signals_df,
            'portfolio_returns': portfolio_returns,
            'returns_comparison': returns_comparison,
            'metrics': metrics
        }
        
        # 输出部分交易信号
        print(f"\n前10个交易信号:")
        print(signals_df.head(10).to_string(index=False))
        
        return results
        
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

class PerformanceAnalyzerEN:
    """英文版本的性能分析器"""
    def __init__(self):
        # 使用英文，避免中文问题
        try:
            plt.style.use('seaborn-v0_8')
        except:
            plt.style.use('seaborn')
        sns.set_palette("husl")
        
        # 设置英文字体
        plt.rcParams['font.family'] = 'DejaVu Sans'
    
    def calculate_metrics(self, strategy_returns: pd.Series, benchmark_returns: pd.Series) -> dict:
        """
        计算策略性能指标 - 英文版本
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
        risk_free_rate = 0.03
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
            'Annual Return_Strategy': annual_return_strategy,
            'Annual Return_Benchmark': annual_return_benchmark,
            'Annual Volatility_Strategy': annual_volatility_strategy,
            'Annual Volatility_Benchmark': annual_volatility_benchmark,
            'Sharpe Ratio_Strategy': sharpe_strategy,
            'Sharpe Ratio_Benchmark': sharpe_benchmark,
            'Max Drawdown_Strategy': max_drawdown_strategy,
            'Max Drawdown_Benchmark': max_drawdown_benchmark,
            'Win Rate_Strategy': win_rate_strategy,
            'Win Rate_Benchmark': win_rate_benchmark,
            'Calmar Ratio_Strategy': calmar_strategy,
            'Calmar Ratio_Benchmark': calmar_benchmark,
            'Excess Return': annual_return_strategy - annual_return_benchmark
        }
        
        return metrics
    
    def _calculate_max_drawdown(self, cumulative_returns: pd.Series) -> float:
        """计算最大回撤"""
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown.min()
    
    def plot_performance_en(self, strategy_returns: pd.Series, benchmark_returns: pd.Series, 
                           cumulative_strategy: pd.Series, cumulative_benchmark: pd.Series):
        """
        绘制性能图表 - 英文版本
        """
        if len(strategy_returns) == 0:
            print("No data to plot")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('White Wine & Food Momentum Strategy Performance', fontsize=16, fontweight='bold')
        
        # Cumulative Returns
        axes[0, 0].plot(cumulative_strategy.index, cumulative_strategy.values, 
                       label='Momentum Strategy', linewidth=2)
        axes[0, 0].plot(cumulative_benchmark.index, cumulative_benchmark.values, 
                       label='CSI 300', linewidth=2, linestyle='--')
        axes[0, 0].set_title('Cumulative Returns Comparison')
        axes[0, 0].set_ylabel('Cumulative Returns')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Returns Distribution
        axes[0, 1].hist(strategy_returns, bins=50, alpha=0.7, label='Strategy', density=True)
        axes[0, 1].hist(benchmark_returns, bins=50, alpha=0.7, label='Benchmark', density=True)
        axes[0, 1].set_title('Returns Distribution')
        axes[0, 1].set_xlabel('Daily Returns')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Drawdown
        strategy_drawdown = self._calculate_drawdown_series(cumulative_strategy)
        benchmark_drawdown = self._calculate_drawdown_series(cumulative_benchmark)
        
        axes[1, 0].fill_between(strategy_drawdown.index, strategy_drawdown.values, 0, 
                               alpha=0.7, label='Strategy Drawdown')
        axes[1, 0].fill_between(benchmark_drawdown.index, benchmark_drawdown.values, 0, 
                               alpha=0.7, label='Benchmark Drawdown')
        axes[1, 0].set_title('Drawdown Comparison')
        axes[1, 0].set_ylabel('Drawdown')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Monthly Returns Heatmap
        try:
            monthly_returns = self._calculate_monthly_returns(strategy_returns)
            if not monthly_returns.empty:
                sns.heatmap(monthly_returns, annot=True, fmt='.2%', cmap='RdYlGn', 
                           center=0, ax=axes[1, 1], cbar_kws={'label': 'Returns'})
                axes[1, 1].set_title('Monthly Returns Heatmap (%)')
            else:
                self._create_empty_plot_en(axes[1, 1], 'Monthly Returns Heatmap\n(Insufficient Data)')
        except Exception as e:
            print(f"Heatmap error: {e}")
            self._create_empty_plot_en(axes[1, 1], 'Monthly Returns Heatmap\n(Generation Failed)')
        
        plt.tight_layout()
        plt.show()
    
    def _create_empty_plot_en(self, ax, title):
        """创建空图表 - 英文版本"""
        ax.text(0.5, 0.5, title, ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _calculate_drawdown_series(self, cumulative_returns: pd.Series) -> pd.Series:
        """计算回撤序列"""
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown
    
    def _calculate_monthly_returns(self, returns: pd.Series) -> pd.DataFrame:
        """计算月度收益率"""
        if not isinstance(returns.index, pd.DatetimeIndex):
            returns.index = pd.to_datetime(returns.index)
        
        returns_df = returns.reset_index()
        returns_df.columns = ['date', 'return']
        returns_df['year'] = returns_df['date'].dt.year
        returns_df['month'] = returns_df['date'].dt.month
        
        monthly_returns = returns_df.groupby(['year', 'month'])['return'].apply(
            lambda x: (1 + x).prod() - 1
        )
        
        if len(monthly_returns) == 0:
            return pd.DataFrame()
        
        monthly_returns = monthly_returns.unstack(level=0)
        all_months = range(1, 13)
        monthly_returns = monthly_returns.reindex(all_months)
        monthly_returns.index = [f'Month {i}' for i in all_months]
        
        return monthly_returns
    
if __name__ == "__main__":
    results = main()