import os
import sqlglot
from sqlglot import exp

# 定义路径
INPUT_DIR = '/home/pilotscope/PilotScopeCore/queries/join-order-benchmark/'
OUTPUT_DIR = '/home/pilotscope/PilotScopeCore/queries/join-order-benchmark-light/'

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def is_target_predicate(node):
    """
    判断一个节点是否是我们想要删除的目标（Like, In, =String）。
    """
    # 1. LIKE 谓词
    if isinstance(node, exp.Like):
        return True
    
    # 2. IN 谓词
    if isinstance(node, exp.In):
        return True
    
    # 3. = "字符串" 谓词
    if isinstance(node, exp.EQ):
        # 检查右侧是否为字符串字面量
        if isinstance(node.expression, exp.Literal) and node.expression.is_string:
            return True
        # 检查左侧是否为字符串字面量
        if isinstance(node.this, exp.Literal) and node.this.is_string:
            return True
            
    return False

def prune_logic_tree(node):
    """
    递归清理逻辑树。
    返回 None 表示删除。
    返回 新的节点对象 表示保留。
    """
    if not node:
        return None

    # 1. 如果当前节点是我们要删除的目标，直接返回 None
    if is_target_predicate(node):
        return None

    # 2. 处理 AND / OR 逻辑 (Binary 表达式)
    if isinstance(node, (exp.And, exp.Or)):
        # 递归处理左边和右边
        left = prune_logic_tree(node.this)
        right = prune_logic_tree(node.expression)

        if left and right:
            # 两边都幸存，创建一个新的 AND/OR 节点，而不是修改旧的
            # type(node) 会自动识别是 exp.And 还是 exp.Or
            return type(node)(this=left, expression=right)
        elif left:
            # 只有左边幸存，返回左节点
            return left
        elif right:
            # 只有右边幸存，返回右节点
            return right
        else:
            # 两边都死了
            return None

    # 3. 处理 NOT 逻辑 (Unary 表达式)
    if isinstance(node, exp.Not):
        child = prune_logic_tree(node.this)
        if child:
            # 创建新的 Not 节点
            return exp.Not(this=child)
        else:
            return None

    # 4. 处理括号 (Paren)
    if isinstance(node, exp.Paren):
        child = prune_logic_tree(node.this)
        if child:
            # 创建新的 Paren 节点
            return exp.Paren(this=child)
        else:
            return None

    # 5. 其他节点（如连接条件），默认保留
    return node

def process_files():
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.sql')]
    print(f"Processing {len(files)} files...")
    
    for filename in files:
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)
        
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                sql_content = f.read()

            # 解析 SQL
            expression = sqlglot.parse_one(sql_content, read='postgres')
            
            # 找到 WHERE 子句
            where_clause = expression.find(exp.Where)
            
            if where_clause:
                # 修剪逻辑树
                cleaned_condition = prune_logic_tree(where_clause.this)
                
                if cleaned_condition:
                    # 更新 WHERE 的内容。
                    # 注意：如果 where_clause.this 也是只读的，我们需要用 set 方法或替换整个 where 节点
                    # 通常 where_clause.this 是可以通过 setter 修改的，如果报错，请尝试下面的替代方案
                    try:
                        where_clause.this = cleaned_condition
                    except AttributeError:
                        # 备用方案：如果 .this 也是只读，使用 set 方法
                        where_clause.set("this", cleaned_condition)
                else:
                    # 如果没有条件了，移除 WHERE
                    # 注意：pop() 会从父节点移除该节点
                    where_clause.pop()

            # 生成 SQL
            new_sql = expression.sql(dialect='postgres', pretty=True)
            
            # 写入
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(new_sql)
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print("Conversion complete.")

if __name__ == "__main__":
    process_files()