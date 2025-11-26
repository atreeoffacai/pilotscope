from pandas import DataFrame
from datetime import datetime
import json
import numpy as np

from algorithm_examples.Mscn.source.mscn_model import MscnModel
from algorithm_examples.Mscn.source.mscn_model import CLASS_VALUES
from algorithm_examples.Mscn.source.mscn_utils import load_tokens, parse_queries, load_schema
from algorithm_examples.utils import load_training_sql
from pilotscope.DBController.BaseDBController import BaseDBController
from pilotscope.DBInteractor.PilotDataInteractor import PilotDataInteractor
from pilotscope.DataManager.DataManager import DataManager
from pilotscope.PilotConfig import PilotConfig
from pilotscope.PilotEvent import PretrainingModelEvent
from pilotscope.PilotModel import PilotModel
from pilotscope.PilotTransData import PilotTransData


class MscnPretrainingModelEvent(PretrainingModelEvent):

    def __init__(self, config: PilotConfig, bind_pilot_model: PilotModel, data_saving_table, enable_collection=True,
                 enable_training=True, training_data_file=None, num_collection = -1, num_training = -1, num_epoch = 100):
        super().__init__(config, bind_pilot_model, data_saving_table, enable_collection, enable_training)
        self.sqls = []
        self.config.once_request_timeout = 60
        self.config.sql_execution_timeout = 60
        self.pilot_data_interactor = PilotDataInteractor(self.config)
        self.training_data_file = training_data_file
        self.num_collection = num_collection
        self.num_training = num_training
        self.num_epoch = num_epoch

    # 该函数返回的数据会被保存到 self.data_saving_table 指定的表中，如果这个表不存在就会重新构建，
    # 构建的表的列名和返回的数据的列名一致
    def iterative_data_collection(self, db_controller: BaseDBController, train_data_manager: DataManager, i:int, sql:str):
        '''该函数返回的数据会被保存到 self.data_saving_table 指定的表中，如果这个表不存在就会重新构建，
        构建的表的列名和返回的数据的列名一致。
        '''
        column_2_value_list = []
        self.pilot_data_interactor.pull_subquery_card()
        main_data: PilotTransData = self.pilot_data_interactor.execute(sql)
        if main_data is None:
            return column_2_value_list, True
        total_subqueries = len(main_data.subquery_2_card.keys())
        for sub_sql_i, sub_sql in enumerate(main_data.subquery_2_card.keys()): # 好像有一个脏数据，谨防 column_2_value_list为空的时候就进行存储的情况
            if self.config.is_test == False and sub_sql_i <= self.config.start_subsql_idx and i == self.config.start_sql_idx:
                continue
            # if sub_sql_i <= 3200 and i == 71:
            #     continue
            estCard = float(main_data.subquery_2_card[sub_sql]) + 1 # 防止 除数 为 0
            self.pilot_data_interactor.pull_record()
            data: PilotTransData = self.pilot_data_interactor.execute(sub_sql)
            if data is None:
                print(f"skip a subquery because of execution error.")
                continue
            else:
                print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, continue data for subquery. {sub_sql_i} / {total_subqueries}, current sql index: {i}", end="\r")
                config_data = {
                    "start_sql_idx": i,
                    "start_subsql_idx": sub_sql_i
                }
            if (not data.records is None):
                trueCard = float(data.records.values[0][0]) + 1
                q_errors = [max(v * estCard / trueCard, trueCard / (v * estCard)) for v in CLASS_VALUES]
                best_idx = q_errors.index(min(q_errors))
                scale_factor = CLASS_VALUES[best_idx]
                if scale_factor == 0:
                    print("warning: scale_factor is 0")
                class_idx_label = best_idx  # 这就是你要的 label
                # sf : scale factor
                column_2_value = {"query": sub_sql, "card" : trueCard, "estCard" : estCard, "mscn_predefine_sf": scale_factor, "class_idx_label": class_idx_label}
            column_2_value_list.append(column_2_value)
            if (sub_sql_i != 0 and sub_sql_i % 100 == 0) or (sub_sql_i == total_subqueries -1):
                print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, persist subquery records.")

                # 我们每收集 100 个子查询的数据就存储一次，防止数据丢失，也防止占用内存过多
                table = self.data_saving_table # 这个table是用来保存我们之前收集的数据的，下面我们要把我们的数据存在 table 中
                train_data_manager.save_data_batch(table, column_2_value_list)
                column_2_value_list = []
                with open(self.config.idx_config_file_path, 'w', encoding='utf-8') as f:
                    json.dump(config_data, f, ensure_ascii=False, indent=4)
                print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, subquery results have been persisted.")
        return column_2_value_list, True

    def custom_model_training(self, bind_pilot_model, db_controller: BaseDBController,
                              data_manager: DataManager):
        print("start to train model in {}".format(MscnPretrainingModelEvent))
        if not self.training_data_file is None:
            tokens, labels = load_tokens(self.training_data_file, self.training_data_file + ".token")
            schema = load_schema(self.pilot_data_interactor.db_controller, custom_model_training=True)
            model = MscnModel()
            model.fit(tokens, labels + 1, schema)
        else:
            data: DataFrame = data_manager.read_all(self.data_saving_table) # 从关系表data_saving_table里读取之前收集的数据
            if self.num_training > 0:
                data = data[:self.num_training]
            print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, Train mscn on {data.shape[0]} sql-scale_factor pairs")
            print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, queries parsing...")
            tables, joins, predicates = parse_queries(data["query"].values, is_test=False) # 获取某一列数据
            print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, queries parse finished. schema loading...")
            schema = load_schema(self.pilot_data_interactor.db_controller, custom_model_training=True)
            print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, schema loading finished. model initializing...")
            model = MscnModel()
            print(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, model initializing finished. model fitting...")
            # lables 应该是一个 <class 'numpy.ndarray'>
            labels = []
            cards = data["card"].values
            estCards = data["estCard"].values
            assert len(cards) == len(estCards)
            for i in range(len(cards)):
                trueCard = float(cards[i])
                estCard = float(estCards[i])
                q_errors = [max(v * estCard / trueCard, trueCard / (v * estCard)) for v in CLASS_VALUES]
                best_idx = q_errors.index(min(q_errors))
                scale_factor = CLASS_VALUES[best_idx]
                labels.append(scale_factor)
            labels = np.array(labels)
            
            model.fit((tables, joins, predicates), labels, schema, num_epochs = self.num_epoch)
        return model
