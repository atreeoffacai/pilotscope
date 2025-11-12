# 导入操作系统相关模块，用于路径拼接等操作
import os

# 从 PilotScope 框架中导入数据管理器基类
from pilotscope.DataManager.DataManager import DataManager

# 从 PilotScope 框架中导入模型基类 PilotModel，用于统一模型接口
from pilotscope.PilotModel import PilotModel

# 导入 MSCN 算法的具体模型实现类
from algorithm_examples.Mscn.source.mscn_model import MscnModel


# 定义 MSCN 模型的封装类，继承自 PilotScope 的通用模型基类 PilotModel
class MscnPilotModel(PilotModel):

    def __init__(self, model_name):
        """
        初始化 MSCN 模型包装器。
        
        :param model_name: 模型文件的名称（不含路径），用于标识和保存/加载模型
        """
        # 调用父类 PilotModel 的初始化方法，注册模型名称
        super().__init__(model_name)
        
        # 定义模型保存的目录路径（相对于当前文件的上级目录）
        self.lero_model_save_dir = "../algorithm_examples/ExampleData/Mscn/Model"
        
        # 拼接完整的模型文件路径：目录 + 模型名
        self.model_path = os.path.join(self.lero_model_save_dir, self.model_name)

    def save_model(self):
        """
        保存当前模型到指定路径。
        调用内部 MSCN 模型的 save 方法，将模型权重等持久化到磁盘。
        """
        self.model.save(self.model_path)

    def load_model(self):
        """
        从磁盘加载已训练好的 MSCN 模型。
        如果加载失败（如文件不存在），则创建一个新的未训练模型作为回退。
        """
        try:
            # 创建一个新的 MSCN 模型实例
            model = MscnModel()
            # 尝试从指定路径加载模型参数
            model.load(self.model_path)
            print(f"模型已成功加载: {self.model_path}")
        except Exception as e:
            # 若加载失败（例如文件不存在或格式错误），则使用新初始化的模型
            print(f"模型加载失败（{e}），使用新初始化的模型。")
            model = MscnModel()
        
        # 将加载（或新建）的模型赋值给实例变量 self.model，供后续使用
        self.model = model
