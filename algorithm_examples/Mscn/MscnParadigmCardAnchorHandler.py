from pilotscope.Anchor.BaseAnchor.BasePushHandler import CardPushHandler
from pilotscope.Factory.DBControllerFectory import DBControllerFactory
from pilotscope.PilotConfig import PilotConfig
from pilotscope.DBInteractor.PilotDataInteractor import PilotDataInteractor
from pilotscope.PilotModel import PilotModel
from pilotscope.PilotTransData import PilotTransData
import csv


class MscnCardPushHandler(CardPushHandler):

    def __init__(self, model: PilotModel, config: PilotConfig) -> None:
        super().__init__(config)
        self.mscn_model = model
        self.config = config
        self.data_interactor = PilotDataInteractor(config)

# 假设您想将文件保存在名为 'cardinality_analysis.csv' 的文件中

    def acquire_injected_data(self, sql):
        '''先执行sql，获得 subquery_2_estCardInPG，然后用 mscn model 重新预测card，最后返回新的 subquery_2_card'''
        self.data_interactor.pull_subquery_card()
        data: PilotTransData = self.data_interactor.execute(sql) # type: ignore
        assert data.subquery_2_card is not None
        subquery_2_card = data.subquery_2_card # 原始基数 (Original Cardinality)
        
        subquery = subquery_2_card.keys()
        oriCards = [float(subquery_2_card[sq]) for sq in subquery]
        
        new_subquery_2_card = {} 
        
        try:
            _, scale_factors, t_total = self.mscn_model.model.predict(subquery) # type: ignore
            new_subquery_2_card = {sq: str(max( 0.0, sf * oc)) for sq, sf, oc in zip(subquery, scale_factors, oriCards)}
            print("MSCN estimates OK")
        except Exception as e:
            # raise e
            print(e)
            # 如果模型预测失败，保持新基数与原始基数相同
            new_subquery_2_card = subquery_2_card
            
        # --- 文件保存逻辑开始 ---
        
        # 1. 准备数据列表
        # 我们将创建一个包含 (子查询, 原始基数, 新基数) 的行列表
        card_data = []
        for sq in subquery:
            original_card = subquery_2_card[sq]
            new_card = new_subquery_2_card[sq]
            # 记录原始基数、新基数以及对应的比例因子（如果计算成功）
            card_data.append({
                'original_card': original_card,
                'new_card': new_card,
                'subquery': sq
            })

        # 2. 定义文件名
        file_path = '/home/pilotscope/PilotScopeCore/test_example_algorithms/cardinality_analysis.csv' 
        
        # 3. 写入 CSV 文件
        # 'a' 模式表示追加 (append)，如果您希望每次运行都覆盖文件，请使用 'w' 模式。
        try:
            with open(file_path, 'a', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['original_card', 'new_card', 'subquery']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                # 仅在文件为空时写入标题行 (仅当使用 'a' 模式且需要标题时)
                if csvfile.tell() == 0:
                    writer.writeheader()

                for row in card_data:
                    writer.writerow(row)
                    
            print(f"Cardinality data successfully saved to {file_path}")

        except IOError as io_e:
            print(f"Error saving file: {io_e}")

        # --- 文件保存逻辑结束 ---

        return new_subquery_2_card
