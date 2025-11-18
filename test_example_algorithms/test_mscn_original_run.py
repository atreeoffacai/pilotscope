import csv
import time
import psycopg2
from psycopg2 import sql

# ========== 配置区域 ==========
PG_HOST = "localhost"
PG_PORT = 5432
PG_DATABASE = "stats_tiny"
PG_USER = "pilotscope"
PG_PASSWORD = "pilotscope"

QUERIES_FILE_PATH = "/home/pilotscope/PilotScopeCore/pilotscope/Dataset/StatsTiny/stats_test_time2int.txt"      # 你的SQL查询文件路径
OUTPUT_CSV_PATH = "/home/pilotscope/PilotScopeCore/test_example_algorithms/stats_tiny_ori_run.csv"    # 输出的CSV文件路径
# ==============================

def main():
    # 读取所有查询
    try:
        with open(QUERIES_FILE_PATH, 'r', encoding='utf-8') as f:
            queries = [line.strip() for line in f if line.strip() and not line.startswith('--')]
    except FileNotFoundError:
        print(f"错误：未找到查询文件 {QUERIES_FILE_PATH}")
        return

    if not queries:
        print("警告：查询文件为空或没有有效查询。")
        return

    # 连接数据库
    try:
        conn = psycopg2.connect(
            host=PG_HOST,
            port=PG_PORT,
            database=PG_DATABASE,
            user=PG_USER,
            password=PG_PASSWORD
        )
        conn.autocommit = True  # 避免事务影响性能计时
    except Exception as e:
        print(f"数据库连接失败: {e}")
        return

    results = []

    cursor = conn.cursor()
    for idx, query in enumerate(queries, start=1):
        try:
            start_time = time.perf_counter()
            cursor.execute(query)
            # 如果是 SELECT，可以 fetchall，但为了通用性（避免内存爆炸），只执行不取结果
            # 如果你确定结果集小，可以取消下一行注释：
            rows = cursor.fetchall()  # 获取所有结果
            end_time = time.perf_counter()
            elapsed = end_time - start_time

            # 打印查询结果
            if rows:
                print(f"查询 {idx} 返回 {len(rows)} 行结果:")
                for row in rows[:5]:  # 只打印前5行，避免刷屏
                    print(row)
                if len(rows) > 5:
                    print(f"... (还有 {len(rows) - 5} 行未显示)")
            else:
                print(f"查询 {idx} 返回 0 行结果。")

            results.append((idx, elapsed))
            print(f"查询 {idx} 执行完成，耗时: {elapsed:.6f} 秒")
        except Exception as e:
            print(f"查询 {idx} 执行出错: {e}")
            results.append((idx, -1))  # 用 -1 表示错误

    cursor.close()
    conn.close()

    # 写入 CSV
    try:
        with open(OUTPUT_CSV_PATH, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['序号', '执行时间(秒)'])  # 表头
            writer.writerows(results)
        print(f"结果已保存到 {OUTPUT_CSV_PATH}")
    except Exception as e:
        print(f"写入 CSV 失败: {e}")

if __name__ == "__main__":
    main()