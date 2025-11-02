# -*- coding: utf-8 -*-
"""
数据加载模块 - 使用baostock获取股票数据
"""
import baostock as bs
import pandas as pd
import numpy as np
import time
from datetime import datetime
import os

class DataLoader:
    def __init__(self):
        self.lg = None
        self._login()
    
    def _login(self):
        """登录baostock"""
        try:
            self.lg = bs.login()
            if self.lg.error_code != '0':
                raise Exception(f"登录失败: {self.lg.error_msg}")
            print("baostock登录成功")
        except Exception as e:
            print(f"登录异常: {str(e)}")
            raise
    
    def _logout(self):
        """登出baostock"""
        if self.lg:
            try:
                bs.logout()
                print("baostock登出成功")
            except:
                pass
    
    def __del__(self):
        self._logout()
    
    def get_stock_data(self, code, start_date, end_date, adjust_type='post'):
        """
        获取单只股票数据
        """
        try:
            # 获取复权数据
            if adjust_type == 'post':
                adjust_flag = '2'  # 后复权
            elif adjust_type == 'pre':
                adjust_flag = '1'  # 前复权
            else:
                adjust_flag = '3'  # 不复权
            
            rs = bs.query_history_k_data_plus(
                code,
                "date,code,open,high,low,close,volume,amount,turn",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag=adjust_flag
            )
            
            if rs.error_code != '0':
                print(f"获取{code}数据失败: {rs.error_msg}")
                return None
            
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if not data_list:
                print(f"{code} 无数据")
                return None
                
            df = pd.DataFrame(data_list, columns=rs.fields)
            
            # 数据类型转换
            numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn']
            for col in numeric_columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            # 检查数据质量
            if len(df) < 10:
                print(f"{code} 数据量不足")
                return None
                
            return df
            
        except Exception as e:
            print(f"获取{code}数据时出错: {str(e)}")
            return None
    
    def get_multiple_stocks_data(self, codes, start_date, end_date, adjust_type='post'):
        """
        获取多只股票数据
        """
        all_data = {}
        failed_codes = []
        
        for i, code in enumerate(codes):
            print(f"正在获取 {code} 的数据 ({i+1}/{len(codes)})...")
            data = self.get_stock_data(code, start_date, end_date, adjust_type)
            if data is not None and not data.empty:
                all_data[code] = data
            else:
                failed_codes.append(code)
            time.sleep(0.2)  # 避免请求过于频繁
        
        if failed_codes:
            print(f"以下股票数据获取失败: {failed_codes}")
        
        print(f"成功获取 {len(all_data)} 只股票数据")
        return all_data
    
    def get_index_data(self, code, start_date, end_date):
        """
        获取指数数据
        """
        try:
            rs = bs.query_history_k_data_plus(
                code,
                "date,code,close",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="3"  # 指数不复权
            )
            
            if rs.error_code != '0':
                print(f"获取指数{code}数据失败: {rs.error_msg}")
                return None
            
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if not data_list:
                print(f"指数{code}无数据")
                return None
                
            df = pd.DataFrame(data_list, columns=rs.fields)
            df['close'] = pd.to_numeric(df['close'], errors='coerce')
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            return df
            
        except Exception as e:
            print(f"获取指数{code}数据时出错: {str(e)}")
            return None