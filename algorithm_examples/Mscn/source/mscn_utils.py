import os
import csv
import math
import time
import torch
import numpy as np
import pickle
from algorithm_examples.Mscn.source.data import make_dataset, normalize_labels, get_all_column_names, get_set_encoding, get_all_table_names, get_all_operators, get_all_joins, chunks, normalize_data

from sqlglot import parse_one, exp
from sqlglot.tokens import Tokenizer
import sys
from pilotscope.DBController.PostgreSQLController import PostgreSQLController
from pilotscope.Factory.DBControllerFectory import DBControllerFactory
from pilotscope.PilotConfig import PilotConfig, PostgreSQLConfig

class QueryMetaData():
    def __init__(self, queryString, replace_alias=True) -> None:
        self.raw = queryString
        self.expression = parse_one(self.raw)
        self.tables = []
        self.table_alias = []
        self.names_to_alias = {}
        self.alias_to_names = {}
        self._parse_table()
        self.replace_alias = replace_alias
        self.sql_without_alias = self.raw
        self.expression_origin = self.expression
        if self.replace_alias:
            self._replace_table_alias()
        self.conditions = [] # Element Type: sqlglot.expressions.EQ. If need str type, use sql() method 
        self.joins = []      # Element Type: sqlglot.expressions.EQ. If need str type, use sql() method 
        self._parse_predicates()
        
    def _parse_table(self):
        for table in self.expression.find_all(exp.Table, bfs=False):
            self.tables.append(table.name)
            if table.alias:
                self.table_alias.append(table.alias)
                self.names_to_alias[table.name] = table.alias
                self.alias_to_names[table.alias] = table.name
                
    def _replace_table_alias(self):
        for k, v in self.alias_to_names.items():
            # print(k, v)
            self.sql_without_alias = self.sql_without_alias.replace(k+'.', v+'.')
        self.expression = parse_one(self.sql_without_alias)
        while self.expression.find(exp.TableAlias):
            self.expression.find(exp.TableAlias).pop()
        # print(self.expression)
    
    def _parse_predicates(self):
        for pre in self.expression.find_all(exp.Predicate, bfs=False):
            columns = list(pre.find_all(exp.Column, bfs=False))
            if len(columns)== 1:
                self.conditions.append(pre)
            elif len(columns) == 2:
                self.joins.append(pre)
            
    def __str__(self):
        return '\n'.join(["{}: {}".format(k, "[{}]".format(', '.join([s.sql() for s in v])) if (isinstance(v, list) and len(v) != 0 and hasattr(v[0], 'sql')) else v) for k, v in self.__dict__.items()])

class mscnQueryMeta(QueryMetaData):
    def __init__(self, queryString, replace_alias=True) -> None:
        super().__init__(queryString, replace_alias)
        self.conditions_tokens = []
        self._parse_conditions()
        
    def _parse_conditions(self):
        for cond in self.conditions:
            tokens = []
            column = cond.find(exp.Column)
            tokens.append(column.sql())
            op = Tokenizer().tokenize(cond.sql())[-2]
            tokens.append(op.text)
            value = cond.find(exp.Literal)
            if value is None:
                continue
            tokens.append(value.sql())
            # if(not("." in tokens[0] or len(self.tables)==1)): # DEL it after dbg 
            #     print(self.raw)
            # assert "." in tokens[0] or len(self.tables)==1
            # if not '.' in tokens[0]:
            #     tokens[0] = self.tables[0]+"."+tokens[0]
            self.conditions_tokens.append(tokens)

# 覆盖或重新定义 Feature（避免依赖原版对 label 的归一化）,注意1要写成1.0，以保证float类型
CLASS_VALUES = [1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0,10000.0]
NUM_CLASSES = len(CLASS_VALUES)

def value_to_class_index(value):
    """value 就是 CLASS_VALUES中的一个值"""
    index_of_10 = CLASS_VALUES.index(value)
    return index_of_10

def class_index_to_value(idx):
    return CLASS_VALUES[int(idx)]

class Feature:
    def __init__(self):
        self.table2vec = None
        self.column2vec = None
        self.op2vec = None
        self.join2vec = None
        self.column_min_max_vals = None
        self.feature_dim = None
        self.is_test = False
        # 相比于回归模型，去掉了下面的内容
        # self.label_min_val = None
        # self.label_max_val = None

    def fit(self, tokens, labels, schema):
        tables, joins, predicates = tokens
        
        column_names = get_all_column_names(predicates)
        self.column2vec, _ = get_set_encoding(column_names)

        table_names = get_all_table_names(tables)
        self.table2vec, _ = get_set_encoding(table_names)

        operators = get_all_operators(predicates)
        self.op2vec, _ = get_set_encoding(operators)

        join_set = get_all_joins(joins)
        self.join2vec, _ = get_set_encoding(join_set)
        
        sample_feats = len(self.table2vec)
        predicate_feats = len(self.column2vec) + len(self.op2vec) + 1
        join_feats = len(self.join2vec)
        self.feature_dim = (sample_feats, predicate_feats, join_feats)

        self.column_min_max_vals = {}
        for table_name, table_dict in schema.items():
            for col_name, col_dict in table_dict["columns"].items():
                col_fullname = f"{table_name}.{col_name}"

                # ---- FIX: 有些列没有 min/max，比如 text/varchar ----
                min_val = col_dict.get("min", None)
                max_val = col_dict.get("max", None)

                if min_val is None or max_val is None:
                    # 不报错，但给予默认值
                    # 1. 对字符串列：min=0, max=1
                    # 2. 对布尔列：min=0, max=1
                    # 3. 对日期列：转为时间戳，否则也给默认值
                    # 这里我们直接采用最简单，普适的策略：
                    print(f"Warning: column {col_fullname} lacks min/max, using default 0/1", end='\r')
                    min_val, max_val = 0, 1

                self.column_min_max_vals[col_fullname] = [min_val, max_val]

        samples_enc = encode_tables(tables, self.table2vec)
        predicates_enc, joins_enc = encode_conditions(
            predicates, joins, self.column_min_max_vals,
            self.column2vec, self.op2vec, self.join2vec
        )
        
        # 不再归一化 labels！直接转为类别索引,首先确定这个lable是什么？
        # 其实这个 label 是预定义的类别中的一个，已经被归类好了
        class_idx_labels = [value_to_class_index(label) for label in labels]
        
        max_num_predicates = max([len(p) for p in predicates_enc]) if predicates_enc else 1
        max_num_joins = max([len(j) for j in joins_enc]) if joins_enc else 1
        
        train_dataset = make_dataset(samples_enc, predicates_enc, joins_enc, class_idx_labels, max_num_joins, max_num_predicates)
        return train_dataset

    def transform(self, queries):
        tables, joins, predicates = parse_queries(queries, is_test=True)
        samples_enc = encode_tables(tables, self.table2vec)
        predicates_enc, joins_enc = encode_conditions(
            predicates, joins, self.column_min_max_vals,
            self.column2vec, self.op2vec, self.join2vec
        )
        # dummy labels (not used in prediction)
        dummy_labels = [0] * len(queries)
        max_num_predicates = max([len(p) for p in predicates_enc]) if predicates_enc else 1
        max_num_joins = max([len(j) for j in joins_enc]) if joins_enc else 1
        dataset = make_dataset(samples_enc, predicates_enc, joins_enc, dummy_labels, max_num_joins, max_num_predicates)
        return dataset


# DeepDB style: query_no, query_str, true_card
# 这里需要修改一下lable，需要想办法搞到真实值或者预测值才可以才行
def load_queries(file_name):
    queries = []
    labels = []
    print("Load queries: ", file_name)
    with open(file_name) as f:
        lines = f.readlines()
        for i, row in enumerate(lines):
            row = row.split("||")
            if int(row[1]) >0:
                queries.append(row[0])
                labels.append(int(row[1]))
    print("Load {} queries done!".format(len(labels)))
    return queries, labels

def load_schema(db_control, custom_model_training=False, cache_file="/home/pilotscope/PilotScopeCore/test_example_algorithms/schema_info.pkl"):
    """
    加载数据库Schema信息，支持缓存机制。
    
    Args:
        db_control: PostgreSQLController 实例
        custom_model_training (bool): 
            如果为 True (训练模式): 尝试读取缓存，如果不存在则计算并保存缓存。
            如果为 False (非训练/测试模式): 忽略缓存，强制重新计算且不保存。
        cache_file (str): 缓存文件路径
    """
    
    # --- 1. 检查是否有缓存文件 (仅在 custom_model_training=True 时) ---
    if custom_model_training and os.path.exists(cache_file):
        print(f"发现 Schema 缓存文件: {cache_file}，正在加载...")
        try:
            with open(cache_file, 'rb') as f:
                table_2_info = pickle.load(f)
            print("Schema 加载完成！")
            return table_2_info
        except Exception as e:
            print(f"加载 Schema 缓存失败，将重新从数据库获取。错误: {e}")

    # --- 2. 如果没有缓存或不使用缓存，执行原有的计算逻辑 ---
    if custom_model_training:
        print("未发现缓存或加载失败，开始从数据库提取 Schema 信息...")
    else:
        print("非训练模式(custom_model_training=False)，跳过缓存读取，开始从数据库提取 Schema 信息...")

    PG_NUMERIC_TYPES = set(['SMALLINT', 'INTEGER', 'BIGINT', 'DECIMAL', 'NUMERIC', 'REAL', 'DOUBLE PRECISION', 
        'SMALLSERIAL', 'SERIAL', 'BIGSERIAL'])
    PG_TIMESTEMP_TYPES = set(['TIMESTAMP'])

    def get_table_info(table_name):
        res = dict()
        # 注意：这里可能会比较耗时
        res['rows'] = db_control.get_table_row_count(table_name)
        cols = db_control.get_table_columns(table_name)
        res['columns'] = dict()
        for col in cols:
            col_info = dict()
            # 获取 SQLAlchemy table 对象可能需要 try-except 保护，视具体实现而定
            col_info["dtype"] = str(db_control._get_sqla_table(table_name).c[col].type)
            col_info["ndv"] = db_control.get_number_of_distinct_value(table_name, col)
            
            if col_info["dtype"] in PG_NUMERIC_TYPES or col_info["dtype"] in PG_TIMESTEMP_TYPES:
                col_info["max"] = db_control.get_column_max(table_name, col)
                col_info["min"] = db_control.get_column_min(table_name, col)
            res['columns'][col] = col_info
        return res

    table_2_info = {}
    all_tables = db_control.get_all_table_names()
    
    for i, table in enumerate(all_tables):
        print(f"Loading Schema for table: {table} ({i + 1}/{len(all_tables)})", end='\r')
        table_2_info[table] = get_table_info(table)
    
    print("\nSchema 提取完成。")

    # --- 3. 计算完成后，保存结果到文件 (仅在 custom_model_training=True 时) ---
    if not custom_model_training:
        print("非训练模式，不保存 Schema 缓存文件。")
    else:
        print("正在保存 Schema 缓存...")
        # 确保目录存在
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(table_2_info, f)
        print(f"Schema 结果已保存至: {cache_file}")

    return table_2_info

# parse queries into tokens with mscn style
def parse_queries(queries,is_test=True, cache_file="/home/pilotscope/PilotScopeCore/test_example_algorithms/parsed_results.pkl"):
    # --- 1. 检查是否有缓存文件 ---
    if os.path.exists(cache_file) and not is_test:
        print(f"发现缓存文件: {cache_file}，正在加载...")
        try:
            with open(cache_file, 'rb') as f:
                # 直接读取并返回保存的数据
                data = pickle.load(f)
            print("加载完成！")
            return data # data 就是 (tables, joins, predicates)
        except Exception as e:
            print(f"加载缓存失败，将重新计算。错误: {e}")

    # --- 2. 如果没有缓存，执行原有的计算逻辑 ---
    print("未发现缓存或加载失败或正在进行test，开始重新解析...")
    joins = []
    predicates = []
    tables = []
    
    for i, sql in enumerate(queries):
        print(f"Parsing query: {i + 1} / {len(queries)}", end='\r')
        
        # 假设 mscnQueryMeta 是你在外部定义的类
        meta_data = mscnQueryMeta(sql)
        
        join = [join.sql() for join in meta_data.joins]
        predicate = meta_data.conditions_tokens
        
        joins.append(join if len(join) != 0 else [""])
        predicates.append(predicate if len(predicate) != 0 else [""])
        tables.append(meta_data.tables)

    

    # --- 3. 计算完成后，保存结果到文件 ---
    if is_test:
        print("Test模式下，不保存缓存文件。")
    else:
        print("\n解析完成，正在保存缓存...")
        results = (tables, joins, predicates)
        with open(cache_file, 'wb') as f:
            pickle.dump(results, f)
        
        print(f"结果已保存至: {cache_file}")
    
    return tables, joins, predicates
    
# load tokens from token_file(MSCN style) or query_file(DeepDB style)
# if token_file does not exist, load query_file, parse queries into tokens and dump tokens into token_file
def load_tokens(query_file, token_file):
        if os.path.exists(token_file):
            print("Load tokens from: ", token_file)
            tables, joins, predicates, labels = [], [], [], []
            with open(token_file, 'rU') as f:
                data_raw = list(list(rec) for rec in csv.reader(f, delimiter='#'))
                for row in data_raw:
                    tables.append(row[0].split(','))
                    joins.append(row[1].split(','))
                    predicates.append(row[2].split(','))
                    if int(row[3]) < 1:
                        print("Queries must have non-zero cardinalities")
                        exit(1)
                    labels.append(row[3])
            predicates = [list(chunks(d, 3)) for d in predicates]
        else:
            print("Load queries from: ", query_file)
            queries, labels = load_queries(query_file)
            print("Parsing queries ...")
            start = time.time()
            tables, joins, predicates = parse_queries(queries, is_test=True)
            total = time.time()-start
            print("Parsing time per query: {:.2f} ms and all: {:.2f} s".format(total / len(queries) * 1000, total))
            print("Dump tokens to: ", token_file)
            with open(token_file, 'w', newline='') as f:
                w = csv.writer(f, delimiter='#')
                for i in range(len(labels)):
                    table = ",".join(tables[i])
                    join = ",".join(joins[i])
                    preds = [p for pred in predicates[i] for p in pred]
                    pred = ",".join(preds)
                    row = (table, join, pred, labels[i])
                    w.writerow(row)
        print("Loaded tokens")
        tokens = (tables, joins, predicates)
        return tokens, labels

# Convert sql queries with MSCN style to queries with DeepDB style
# MSCN style: query_tables, query_joins, query_filters, true_card
# DeepDB style: query_no, query_str, true_card
def convertQueries(source_file, target_file):
    csv_rows = []
    with open(source_file, 'rU') as f:
        data_raw = list(list(rec) for rec in csv.reader(f, delimiter='#'))
        for i, row in enumerate(data_raw):
            table = row[0].split(',')
            join = row[1].split(',')
            predicate = row[2].split(',')
            label = row[3]
            
            if join[0] == "":
                join = []
            if predicate[0] == "":
                predicate = []
            predicate = ["".join(predicate[i:i+3]) for i in range(0,len(predicate),3)]
            wheres = join + predicate
            query_str = "SELECT COUNT(*) FROM " + ", ".join(table)
            if wheres:
                query_str += (" WHERE " + " AND ".join(wheres))
            # try:
            #     parse_one(query_str)
            #     # print("SUCCESS: ", query_str)
            # except errors.ParseError as e:
            #     print("ERROR: ", query_str)
            #     print(e.errors)
            
            csv_rows.append({'query_no': i,
                         'query': query_str,
                         'cardinality_true': label})
    print("Loaded queries")

    with open(target_file, 'w', newline='') as f:
        w = csv.DictWriter(f, csv_rows[0].keys())
        for i, row in enumerate(csv_rows):
            if i == 0:
                w.writeheader()
            w.writerow(row)


def encode_tables(tables, table2vec):
    tables_enc = []
    for i, query in enumerate(tables):
        tables_enc.append(list())
        for j, table in enumerate(query):
            tables_vec = []
            # Append table one-hot vector
            tables_vec.append(table2vec[table])
            tables_enc[i].append(tables_vec)
    return tables_enc


def encode_conditions(predicates, joins, column_min_max_vals, column2vec, op2vec, join2vec):
    predicates_enc = []
    joins_enc = []
    for i, query in enumerate(predicates):
        predicates_enc.append(list())
        joins_enc.append(list())
        for predicate in query:
            if len(predicate) == 3:
                # Proper predicate
                column = predicate[0]
                operator = predicate[1]
                val = predicate[2]
                try:
                    float(val)
                except:
                    continue

                norm_val = normalize_data(val, column, column_min_max_vals)

                pred_vec = []
                pred_vec.append(column2vec[column])
                pred_vec.append(op2vec[operator])
                pred_vec.append(norm_val)
                pred_vec = np.hstack(pred_vec)
            else:
                pred_vec = np.zeros((len(column2vec) + len(op2vec) + 1))

            predicates_enc[i].append(pred_vec)
        
        # ==========================================================
        # [修复重点] 添加以下代码：防止 predicates_enc[i] 为空
        # 如果循环结束后列表仍然为空（说明 query 是空的或者所有谓词都被跳过了）
        # 我们必须手动添加一个全零向量，否则 np.vstack 会报错
        # ==========================================================
        if len(predicates_enc[i]) == 0:
            pred_vec = np.zeros((len(column2vec) + len(op2vec) + 1))
            predicates_enc[i].append(pred_vec)

        for predicate in joins[i]:
            # Join instruction
            if predicate not in join2vec.keys():
                l = predicate.split(' = ')
                l.reverse()
                predicate = ' = '.join(l)
            if predicate in join2vec.keys(): # NOT SURE: TO IGNORE UNKNOWN JOIN
                join_vec = join2vec[predicate]   
                joins_enc[i].append(join_vec)

        # [建议] 对 Joins 也做同样的防护（虽然你的报错目前只在 Predicates）
        if len(joins_enc[i]) == 0:
             # 如果 join2vec 里的向量长度固定，可以用类似的方法补 0，
             # 或者让 make_dataset 的逻辑去处理 max_num_joins=0 的情况。
             # 这里的报错主要是 predicates 引起的，修复上面即可。
             pass
    return predicates_enc, joins_enc