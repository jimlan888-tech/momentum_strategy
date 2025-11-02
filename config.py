# -*- coding: utf-8 -*-
"""
配置文件 - 白酒食品饮料动量策略
"""

# 数据配置
DATA_CONFIG = {
    'start_date': '2018-01-01',
    'end_date': '2024-12-31',
    'adjust_type': 'post',  # 后复权
    'frequency': 'd'  # 日线数据
}

# 策略参数
STRATEGY_CONFIG = {
    'momentum_period': 20,  # 动量计算周期
    'holding_period': 10,   # 持有周期
    'top_n': 10,           # 每期选择前N只股票
    'lookback_period': 252  # 回看期(一年交易日)
}

# 基准指数
BENCHMARK = 'sh.000300'  # 沪深300