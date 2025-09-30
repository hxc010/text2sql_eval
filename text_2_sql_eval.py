import re
import json
import sqlite3
import pandas as pd
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass
import difflib
from collections import defaultdict
import sqlparse
from sqlparse.sql import IdentifierList, Identifier
from sqlparse.tokens import Keyword, DML

@dataclass
class EvaluationResult:
    """评估结果数据类"""
    exact_match: float
    execution_accuracy: float
    valid_sql_ratio: float
    semantic_similarity: float
    keyword_accuracy: float
    table_accuracy: float
    column_accuracy: float
    detailed_results: List[Dict]

class SQLNormalizer:
    """SQL查询标准化器"""
    
    @staticmethod
    def normalize_sql(sql: str) -> str:
        """标准化SQL查询"""
        if not sql:
            return ""
        
        # 移除多余空格和换行
        sql = re.sub(r'\s+', ' ', sql.strip())
        
        # 转换为小写（保留字符串内容）
        sql = sql.lower()
        
        # 移除末尾分号
        sql = sql.rstrip(';')
        
        # 标准化操作符
        sql = re.sub(r'\s*=\s*', ' = ', sql)
        sql = re.sub(r'\s*>\s*', ' > ', sql)
        sql = re.sub(r'\s*<\s*', ' < ', sql)
        sql = re.sub(r'\s*>=\s*', ' >= ', sql)
        sql = re.sub(r'\s*<=\s*', ' <= ', sql)
        
        return sql.strip()

class SQLParser:
    """SQL查询解析器"""
    
    @staticmethod
    def extract_components(sql: str) -> Dict[str, List[str]]:
        """提取SQL查询的各个组件"""
        components = {
            'select': [],
            'from': [],
            'where': [],
            'join': [],
            'group_by': [],
            'order_by': [],
            'having': []
        }
        
        try:
            parsed = sqlparse.parse(sql)[0]
            current_keyword = None
            
            for token in parsed.flatten():
                if token.ttype is Keyword:
                    keyword = token.value.lower()
                    if keyword in ['select', 'from', 'where', 'join', 'group', 'order', 'having']:
                        current_keyword = keyword
                        if keyword == 'group':
                            current_keyword = 'group_by'
                        elif keyword == 'order':
                            current_keyword = 'order_by'
                elif current_keyword and token.ttype is None and token.value.strip():
                    if ',' in token.value:
                        components[current_keyword].extend([t.strip() for t in token.value.split(',')])
                    else:
                        components[current_keyword].append(token.value.strip())
        except:
            pass
        
        return components

class DatabaseSimulator:
    """数据库模拟器"""
    
    def __init__(self):
        self.connection = sqlite3.connect(':memory:')
        self.setup_sample_database()
    
    def setup_sample_database(self):
        """设置示例数据库"""
        cursor = self.connection.cursor()
        
        # 创建示例表
        cursor.execute('''
            CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                name TEXT,
                department TEXT,
                salary INTEGER,
                hire_date DATE
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE departments (
                id INTEGER PRIMARY KEY,
                name TEXT,
                manager_id INTEGER
            )
        ''')
        
        # 插入示例数据
        cursor.executemany('''
            INSERT INTO employees (name, department, salary, hire_date)
            VALUES (?, ?, ?, ?)
        ''', [
            ('Alice', 'Engineering', 75000, '2020-01-15'),
            ('Bob', 'Sales', 60000, '2019-03-20'),
            ('Charlie', 'Engineering', 80000, '2021-07-10'),
            ('Diana', 'HR', 65000, '2020-11-05')
        ])
        
        cursor.executemany('''
            INSERT INTO departments (name, manager_id)
            VALUES (?, ?)
        ''', [
            ('Engineering', 1),
            ('Sales', 2),
            ('HR', 4)
        ])
        
        self.connection.commit()
    
    def execute_sql(self, sql: str) -> Tuple[bool, Any]:
        """执行SQL查询"""
        try:
            cursor = self.connection.cursor()
            cursor.execute(sql)
            results = cursor.fetchall()
            return True, results
        except Exception as e:
            return False, str(e)

class SalilaText2SQLEvaluator:
    """Salila Text2SQL评估器"""
    
    def __init__(self):
        self.normalizer = SQLNormalizer()
        self.parser = SQLParser()
        self.db_simulator = DatabaseSimulator()
    
    def exact_match_score(self, predicted: str, ground_truth: str) -> bool:
        """计算精确匹配分数"""
        pred_normalized = self.normalizer.normalize_sql(predicted)
        gt_normalized = self.normalizer.normalize_sql(ground_truth)
        return pred_normalized == gt_normalized
    
    def execution_accuracy_score(self, predicted: str, ground_truth: str) -> bool:
        """计算执行准确性分数"""
        pred_success, pred_result = self.db_simulator.execute_sql(predicted)
        gt_success, gt_result = self.db_simulator.execute_sql(ground_truth)
        
        if not pred_success or not gt_success:
            return False
        
        return pred_result == gt_result
    
    def valid_sql_check(self, sql: str) -> bool:
        """检查SQL语法有效性"""
        success, _ = self.db_simulator.execute_sql(sql)
        return success
    
    def semantic_similarity_score(self, predicted: str, ground_truth: str) -> float:
        """计算语义相似度分数"""
        pred_components = self.parser.extract_components(predicted)
        gt_components = self.parser.extract_components(ground_truth)
        
        total_score = 0
        component_count = 0
        
        for component in pred_components:
            if gt_components[component] or pred_components[component]:
                component_count += 1
                if not gt_components[component] and not pred_components[component]:
                    total_score += 1
                elif gt_components[component] and pred_components[component]:
                    # 使用序列匹配器计算相似度
                    similarity = difflib.SequenceMatcher(
                        None, 
                        sorted(pred_components[component]), 
                        sorted(gt_components[component])
                    ).ratio()
                    total_score += similarity
        
        return total_score / component_count if component_count > 0 else 0
    
    def keyword_accuracy_score(self, predicted: str, ground_truth: str) -> float:
        """计算关键词准确性分数"""
        pred_keywords = set(re.findall(r'\b(?:select|from|where|join|group by|order by|having|and|or|not|in|like|between)\b', predicted.lower()))
        gt_keywords = set(re.findall(r'\b(?:select|from|where|join|group by|order by|having|and|or|not|in|like|between)\b', ground_truth.lower()))
        
        if not gt_keywords:
            return 1.0 if not pred_keywords else 0.0
        
        intersection = pred_keywords.intersection(gt_keywords)
        union = pred_keywords.union(gt_keywords)
        
        return len(intersection) / len(union) if union else 0
    
    def table_accuracy_score(self, predicted: str, ground_truth: str) -> float:
        """计算表名准确性分数"""
        pred_tables = set(re.findall(r'\bfrom\s+(\w+)', predicted.lower()))
        pred_tables.update(re.findall(r'\bjoin\s+(\w+)', predicted.lower()))
        
        gt_tables = set(re.findall(r'\bfrom\s+(\w+)', ground_truth.lower()))
        gt_tables.update(re.findall(r'\bjoin\s+(\w+)', ground_truth.lower()))
        
        if not gt_tables:
            return 1.0 if not pred_tables else 0.0
        
        intersection = pred_tables.intersection(gt_tables)
        return len(intersection) / len(gt_tables)
    
    def column_accuracy_score(self, predicted: str, ground_truth: str) -> float:
        """计算列名准确性分数"""
        # 简化的列名提取（实际应用中需要更复杂的解析）
        pred_columns = set(re.findall(r'\bselect\s+(.+?)\s+from', predicted.lower()))
        if pred_columns:
            pred_columns = set([col.strip() for cols in pred_columns for col in cols.split(',')])
        
        gt_columns = set(re.findall(r'\bselect\s+(.+?)\s+from', ground_truth.lower()))
        if gt_columns:
            gt_columns = set([col.strip() for cols in gt_columns for col in cols.split(',')])
        
        if not gt_columns:
            return 1.0 if not pred_columns else 0.0
        
        intersection = pred_columns.intersection(gt_columns)
        return len(intersection) / len(gt_columns) if gt_columns else 0
    
    def evaluate_single(self, predicted: str, ground_truth: str, question: str = "") -> Dict:
        """评估单个预测结果"""
        result = {
            'question': question,
            'predicted_sql': predicted,
            'ground_truth_sql': ground_truth,
            'exact_match': self.exact_match_score(predicted, ground_truth),
            'execution_accuracy': self.execution_accuracy_score(predicted, ground_truth),
            'valid_sql': self.valid_sql_check(predicted),
            'semantic_similarity': self.semantic_similarity_score(predicted, ground_truth),
            'keyword_accuracy': self.keyword_accuracy_score(predicted, ground_truth),
            'table_accuracy': self.table_accuracy_score(predicted, ground_truth),
            'column_accuracy': self.column_accuracy_score(predicted, ground_truth)
        }
        return result
    
    def evaluate_dataset(self, predictions: List[Dict]) -> EvaluationResult:
        """评估整个数据集"""
        detailed_results = []
        
        for item in predictions:
            result = self.evaluate_single(
                item['predicted_sql'],
                item['ground_truth_sql'],
                item.get('question', '')
            )
            detailed_results.append(result)
        
        # 计算总体指标
        total_samples = len(detailed_results)
        exact_match = sum(r['exact_match'] for r in detailed_results) / total_samples
        execution_accuracy = sum(r['execution_accuracy'] for r in detailed_results) / total_samples
        valid_sql_ratio = sum(r['valid_sql'] for r in detailed_results) / total_samples
        semantic_similarity = sum(r['semantic_similarity'] for r in detailed_results) / total_samples
        keyword_accuracy = sum(r['keyword_accuracy'] for r in detailed_results) / total_samples
        table_accuracy = sum(r['table_accuracy'] for r in detailed_results) / total_samples
        column_accuracy = sum(r['column_accuracy'] for r in detailed_results) / total_samples
        
        return EvaluationResult(
            exact_match=exact_match,
            execution_accuracy=execution_accuracy,
            valid_sql_ratio=valid_sql_ratio,
            semantic_similarity=semantic_similarity,
            keyword_accuracy=keyword_accuracy,
            table_accuracy=table_accuracy,
            column_accuracy=column_accuracy,
            detailed_results=detailed_results
        )
    
    def generate_report(self, evaluation_result: EvaluationResult) -> str:
        """生成评估报告"""
        report = f"""
=== Salila Text2SQL 评估报告 ===

总体指标:
- 精确匹配率 (Exact Match): {evaluation_result.exact_match:.3f}
- 执行准确率 (Execution Accuracy): {evaluation_result.execution_accuracy:.3f}
- SQL有效性 (Valid SQL Ratio): {evaluation_result.valid_sql_ratio:.3f}
- 语义相似度 (Semantic Similarity): {evaluation_result.semantic_similarity:.3f}
- 关键词准确率 (Keyword Accuracy): {evaluation_result.keyword_accuracy:.3f}
- 表名准确率 (Table Accuracy): {evaluation_result.table_accuracy:.3f}
- 列名准确率 (Column Accuracy): {evaluation_result.column_accuracy:.3f}

详细分析:
- 总样本数: {len(evaluation_result.detailed_results)}
- 完全正确的查询数: {sum(1 for r in evaluation_result.detailed_results if r['exact_match'])}
- 执行结果正确的查询数: {sum(1 for r in evaluation_result.detailed_results if r['execution_accuracy'])}
- 语法有效的查询数: {sum(1 for r in evaluation_result.detailed_results if r['valid_sql'])}

错误类型分析:
- 语法错误: {sum(1 for r in evaluation_result.detailed_results if not r['valid_sql'])}
- 语义错误: {sum(1 for r in evaluation_result.detailed_results if r['valid_sql'] and not r['execution_accuracy'])}
- 格式差异: {sum(1 for r in evaluation_result.detailed_results if r['execution_accuracy'] and not r['exact_match'])}
"""
        return report

# 模拟运行示例
def run_simulation():
    """运行模拟评估"""
    print("=== Salila Text2SQL 评估系统模拟运行 ===\n")
    
    # 创建评估器
    evaluator = SalilaText2SQLEvaluator()
    
    # 模拟测试数据
    test_data = [
        {
            'question': '查询所有工程部门的员工姓名和薪水',
            'predicted_sql': "SELECT name, salary FROM employees WHERE department = 'Engineering'",
            'ground_truth_sql': "SELECT name, salary FROM employees WHERE department = 'Engineering'"
        },
        {
            'question': '查询薪水最高的员工',
            'predicted_sql': "SELECT name FROM employees ORDER BY salary DESC LIMIT 1",
            'ground_truth_sql': "SELECT name FROM employees WHERE salary = (SELECT MAX(salary) FROM employees)"
        },
        {
            'question': '统计每个部门的员工数量',
            'predicted_sql': "SELECT department, COUNT(*) FROM employees GROUP BY department",
            'ground_truth_sql': "SELECT department, COUNT(*) as count FROM employees GROUP BY department"
        },
        {
            'question': '查询工程部门的平均薪水',
            'predicted_sql': "SELECT AVG(salary) FROM employees WHERE department = 'Engineering'",
            'ground_truth_sql': "SELECT AVG(salary) FROM employees WHERE department = 'Engineering'"
        },
        {
            'question': '查询所有员工信息',
            'predicted_sql': "SELECT * FROM employee",  # 故意的表名错误
            'ground_truth_sql': "SELECT * FROM employees"
        }
    ]
    
    print("测试数据样本:")
    for i, item in enumerate(test_data[:2], 1):
        print(f"{i}. 问题: {item['question']}")
        print(f"   预测SQL: {item['predicted_sql']}")
        print(f"   标准SQL: {item['ground_truth_sql']}\n")
    
    # 执行评估
    print("正在执行评估...")
    evaluation_result = evaluator.evaluate_dataset(test_data)
    
    # 生成并打印报告
    report = evaluator.generate_report(evaluation_result)
    print(report)
    
    # 显示详细结果示例
    print("\n=== 详细评估结果示例 ===")
    for i, result in enumerate(evaluation_result.detailed_results[:3], 1):
        print(f"\n样本 {i}:")
        print(f"问题: {result['question']}")
        print(f"精确匹配: {'✓' if result['exact_match'] else '✗'}")
        print(f"执行准确性: {'✓' if result['execution_accuracy'] else '✗'}")
        print(f"SQL有效性: {'✓' if result['valid_sql'] else '✗'}")
        print(f"语义相似度: {result['semantic_similarity']:.3f}")
        print(f"关键词准确率: {result['keyword_accuracy']:.3f}")
    
    # 展示性能指标对比
    print("\n=== 指标对比分析 ===")
    metrics = {
        '精确匹配率': evaluation_result.exact_match,
        '执行准确率': evaluation_result.execution_accuracy,
        'SQL有效性': evaluation_result.valid_sql_ratio,
        '语义相似度': evaluation_result.semantic_similarity,
        '关键词准确率': evaluation_result.keyword_accuracy,
        '表名准确率': evaluation_result.table_accuracy,
        '列名准确率': evaluation_result.column_accuracy
    }
    
    for metric, score in metrics.items():
        bar_length = int(score * 20)
        bar = '█' * bar_length + '░' * (20 - bar_length)
        print(f"{metric:12} |{bar}| {score:.3f}")
    
    return evaluation_result

if __name__ == "__main__":
    result = run_simulation()