# 导入系统模块，用于操作 Python 解释器的运行环境
import sys
# 将上级目录加入 Python 模块搜索路径，以便导入项目中的自定义模块
sys.path.append("/home/pilotscope/PilotScopeCore")
# 导入单元测试框架
import unittest
# 从项目模块中导入用于安全退出 PilotScope 的函数
from pilotscope.Common.Util import pilotscope_exit
# 导入配置类：PilotConfig 是通用配置基类，PostgreSQLConfig 是针对 PostgreSQL 数据库的配置
from pilotscope.PilotConfig import PilotConfig, PostgreSQLConfig
# 从示例工具模块中导入加载测试 SQL 的函数
from algorithm_examples.utils import load_test_sql
# 导入 MSCN 算法的预设调度器构建函数
from algorithm_examples.Mscn.MscnPresetScheduler import get_mscn_preset_scheduler
# 导入获取时间统计图像保存路径的函数
from algorithm_examples.ExampleConfig import get_time_statistic_img_path
# 导入绘图工具类，用于绘制柱状图等
from pilotscope.Common.Drawer import Drawer
# 导入时间统计工具类，用于记录算法各阶段耗时
from pilotscope.Common.TimeStatistic import TimeStatistic
import csv
import time
import json
import os

# 定义一个单元测试类，用于测试 MSCN（多集合卷积网络）算法
class MscnTest(unittest.TestCase):

    # setUp 方法在每个测试方法执行前自动调用，用于初始化测试环境
    def setUp(self):
        # 下面的是 PostgreSQLConfig ，注意和 PilotConfig 的区别，PostgreSQLConfig继承自PilotConfig：class PostgreSQLConfig(PilotConfig):
        # 创建 PostgreSQL 配置对象
        self.config: PilotConfig = PostgreSQLConfig()
        # 设置要连接的数据库名称
        self.config.db = "imdbload"
        # 设置单条 SQL 执行的最大超时时间（单位：毫秒）
        self.config.sql_execution_timeout = 300000  # 5 分钟
        # 设置单次请求（如训练或推理）的最大超时时间（单位：毫秒）
        self.config.once_request_timeout = 300000  # 5 分钟
        # 设置是否需要重新收集训练数据
        self.config.need_collect_training_data = False
        # 指定当前测试的算法名称为 "mscn"
        self.algo = "mscn"
        # 定义配置文件路径 (你可以改成绝对路径，例如 "/home/pilotscope/idx_config.json")
        self.config.idx_config_file_path = "/home/pilotscope/PilotScopeCore/test_example_algorithms/idx_config.json"
        
        # 设置默认值 (如果文件不存在或读取失败，使用这些值)
        default_start_idx = 0
        
        if os.path.exists(self.config.idx_config_file_path):
            try:
                with open(self.config.idx_config_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    # 使用 .get(key, default) 方法，安全地获取值
                    self.config.start_sql_idx = data.get("start_sql_idx", default_start_idx)
                    self.config.start_subsql_idx = data.get("start_subsql_idx", default_start_idx)
                    
                    print(f"已从文件加载配置: SQL_IDX={self.config.start_sql_idx}, SUBSQL_IDX={self.config.start_subsql_idx}")
            except Exception as e:
                print(f"加载配置文件出错: {self.config.idx_config_file_path}")
                sys.exit(1)  # 出现错误时退出程序
        else:
            print(f"配置文件不存在: {self.config.idx_config_file_path}")
            sys.exit(1)  # 出现错误时退出程序


    # 测试 MSCN 算法的核心逻辑
    def test_mscn(self):
        self.config.is_test = True
        csv_path = f"/home/pilotscope/PilotScopeCore/test_example_algorithms/Graduation-Pilotscope_{self.config.db}.csv"
        try:
            # 获取 MSCN 的预设调度器，启用数据收集和模型训练功能
            scheduler = get_mscn_preset_scheduler(
                self.config,
                enable_collection=True,   # 启用运行时数据收集（如查询计划、真实执行时间等）
                enable_training=True      # 启用模型训练
            )
            print("开始测试 SQL 查询...")

            # 从指定数据库加载测试用的 SQL 列表 
            sqls = load_test_sql(self.config.db)
            with open(csv_path, mode='w', newline='') as csvfile: # overwrite 覆盖写
                writer = csv.writer(csvfile)
                writer.writerow(['sql_id', 'sql', 'execution_time_sec'])

                # 遍历每一条 SQL 进行执行和性能统计,这里的变量 sql 是一个string类型的语句
                for i, sql in enumerate(sqls):
                    # 每处理 10 条 SQL 打印一次进度信息
                    if i % 10 == 0:
                        print("当前处理第 {} 条 SQL，总共 {} 条".format(i, len(sqls)))

                    # 开始记录 MSCN 算法处理当前 SQL 的耗时
                    TimeStatistic.start('Mscn')
                    try:
                        start_time = time.time()
                        # 使用调度器执行当前 SQL（可能包括预测、优化、执行等步骤）
                        scheduler.execute(sql)
                        elapsed_time = time.time() - start_time
                        writer.writerow([i, f"{elapsed_time:.6f}", sql])
                    except Exception as e:
                        writer.writerow([i, f"{0.0:.6f}", sql])
                    # 结束记录耗时
                    TimeStatistic.end('Mscn')


            # 获取所有记录的累计耗时数据（字典：阶段名 -> 总耗时）
            name_2_value = TimeStatistic.get_sum_data()

            # 将耗时数据绘制成柱状图，并保存到指定路径
            Drawer.draw_bar(
                name_2_value,
                get_time_statistic_img_path(self.algo, self.config.db),  # 图像保存路径
                is_rotation=False  # 是否旋转 x 轴标签（此处不旋转）
            )

        finally:
            # 无论测试是否成功，都确保 PilotScope 正常退出（释放资源、关闭连接等）
            pilotscope_exit()

# 如果该脚本被直接运行，则启动单元测试
if __name__ == '__main__':
    unittest.main()
