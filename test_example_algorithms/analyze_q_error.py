import csv
import re
import psycopg2
import os
import matplotlib.pyplot as plt

# ================= 配置区域 =================
DB_CONFIG = {
    "database": "imdbload",
    "user": "pilotscope",
    "password": "pilotscope",
    "host": "localhost",
    "port": "5432"
}

INPUT_FILE = "/home/pilotscope/PilotScopeCore/test_example_algorithms/cardinality_analysis.csv"
OUTPUT_FILE = "/home/pilotscope/PilotScopeCore/test_example_algorithms/cardinality_analysis_with_true.csv"

# 图片保存路径
PLOT_FILE_Q_ERROR = "/home/pilotscope/PilotScopeCore/test_example_algorithms/q_error_comparison.png" 
PLOT_FILE_VALUES = "/home/pilotscope/PilotScopeCore/test_example_algorithms/cardinality_value_comparison.png"
# ===========================================

def clean_sql_comment(sql):
    """去除 SQL 字符串中的 /* ... */ 注释"""
    pattern = r"/\*.*?\*/"
    cleaned_sql = re.sub(pattern, "", sql, flags=re.S)
    return cleaned_sql.strip()

def get_true_cardinality(cursor, sql):
    """执行 SQL 并返回结果"""
    try:
        cursor.execute(sql)
        result = cursor.fetchone()
        if result:
            return result[0]
        return 0
    except Exception as e:
        print(f"Error executing SQL: {sql[:50]}... \nError: {e}")
        cursor.connection.rollback()
        return -1

def calculate_q_error(estimate, actual):
    """计算 Q-Error"""
    est_val = max(float(estimate), 1.0)
    act_val = max(float(actual), 1.0)
    q_error = max(est_val / act_val, act_val / est_val)
    return q_error

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"错误: 找不到文件 {INPUT_FILE}")
        return

    print(f"正在连接数据库: {DB_CONFIG['host']}:{DB_CONFIG['port']} / {DB_CONFIG['database']} ...")
    
    # --- 数据收集列表 ---
    # 1. 用于 Q-Error 对比图
    q_errors_original = []
    q_errors_new = []
    
    # 2. 用于 具体数值 对比图 (新增)
    val_origs = []
    val_news = []
    val_trues = []
    
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        print("数据库连接成功！开始处理数据...")
        
        with open(INPUT_FILE, mode='r', encoding='utf-8') as f_in, \
             open(OUTPUT_FILE, mode='w', encoding='utf-8', newline='') as f_out:
            
            reader = csv.reader(f_in)
            writer = csv.writer(f_out)
            
            header = next(reader, None)
            if header:
                new_header = ['original_card', 'new_card', 'true_card', 'q_error_orig', 'q_error_new', 'subquery']
                writer.writerow(new_header)
            
            count = 0
            for row in reader:
                if len(row) < 3: continue
                
                try:
                    original_card = float(row[0])
                    new_card = float(row[1])
                    raw_sql = row[2]
                    real_sql = clean_sql_comment(raw_sql)
                    true_card = get_true_cardinality(cursor, real_sql)
                    
                    if true_card != -1:
                        # 计算误差
                        q_err_orig = calculate_q_error(original_card, true_card)
                        q_err_new = calculate_q_error(new_card, true_card)
                        
                        # --- 收集数据 ---
                        # Q-Errors
                        q_errors_original.append(q_err_orig)
                        q_errors_new.append(q_err_new)
                        
                        # Values (新增)
                        val_origs.append(original_card)
                        val_news.append(new_card)
                        val_trues.append(true_card)
                        
                        writer.writerow([original_card, new_card, true_card, q_err_orig, q_err_new, raw_sql])
                    else:
                        writer.writerow([original_card, new_card, -1, -1, -1, raw_sql])

                except ValueError:
                    continue
                
                count += 1
                if count % 10 == 0:
                    print(f"已处理 {count} 行...", end='\r')

        print(f"\n数据处理完成！CSV 已保存至: {OUTPUT_FILE}")

        # ================== 画图 1: Q-Error 对比 ==================
        if len(q_errors_original) > 0:
            print("正在绘制图表 1: Q-Error 对比...")
            plt.figure(figsize=(12, 6))
            plt.plot(q_errors_original, label='Original Est Q-Error', color='blue', alpha=0.5, linewidth=1)
            plt.plot(q_errors_new, label='New Model Q-Error', color='red', alpha=0.5, linewidth=1)
            plt.title('Q-Error Comparison (Lower is Better)')
            plt.xlabel('Query Index')
            plt.ylabel('Q-Error (Log Scale)')
            plt.yscale('log') # 误差通常跨度大，用对数坐标
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(PLOT_FILE_Q_ERROR)
            print(f"  -> 保存至: {PLOT_FILE_Q_ERROR}")
            
            # ================== 画图 2: 具体数值对比 (新增) ==================
            print("正在绘制图表 2: 真实值 vs 预测值对比...")
            plt.figure(figsize=(12, 6)) # 创建新画布，防止重叠
            
            # 画真实值 (作为基准线，用黑色实线)
            plt.plot(val_trues, label='True Cardinality', color='black', alpha=0.8, linewidth=1.5, zorder=10)
            
            # 画原始估算 (蓝色虚线)
            plt.plot(val_origs, label='Original Estimate', color='blue', alpha=0.5, linestyle='--', linewidth=1)
            
            # 画新模型估算 (红色虚线)
            plt.plot(val_news, label='New Model Estimate', color='red', alpha=0.5, linestyle='--', linewidth=1)
            
            plt.title('Cardinality Value Comparison (True vs Predicted)')
            plt.xlabel('Query Index')
            plt.ylabel('Cardinality (Rows) - Log Scale')
            
            # 关键：基数通常从1到几百万，必须用Log坐标才能看清
            plt.yscale('log') 
            
            plt.legend()
            plt.grid(True, which="both", alpha=0.2)
            plt.savefig(PLOT_FILE_VALUES)
            print(f"  -> 保存至: {PLOT_FILE_VALUES}")

            # 打印简单统计
            avg_orig = sum(q_errors_original) / len(q_errors_original)
            avg_new = sum(q_errors_new) / len(q_errors_new)
            print(f"统计摘要:\n  - Mean Q-Error (Original): {avg_orig:.4f}\n  - Mean Q-Error (New Model): {avg_new:.4f}")

    except Exception as e:
        print(f"\n处理过程中发生错误: {e}")
    finally:
        if conn:
            cursor.close()
            conn.close()
            print("数据库连接已关闭。")

if __name__ == "__main__":
    main()