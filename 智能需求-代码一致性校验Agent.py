#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能需求-代码一致性校验 Agent 原型
用法: python consistency_agent.py --code demo_code.py --test test_demo.py
若不提供测试文件，则跳过测试对齐步骤。
"""

import ast
import re
import sys
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path


# ------------------------------------------------------------
# 1. 定义检查点数据结构
# ------------------------------------------------------------
@dataclass
class CheckPoint:
    """从需求中抽取的单一检查点"""
    req_id: str          # 需求编号或短描述
    condition: str       # 条件表达式，如 "stock <= 0"
    expected_action: str # 预期行为，如 "button disabled"
    source_text: str     # 原始需求文本


@dataclass
class CodeBranch:
    """从代码中提取的条件分支"""
    file: str
    line_no: int
    condition: str       # 如 "stock <= 0"
    action_hint: str     # 分支内的关键动作（如 "return", "disable"）


@dataclass
class Conflict:
    """冲突报告"""
    check_point: CheckPoint
    code_branch: Optional[CodeBranch]  # None 代表完全缺失
    conflict_type: str   # "missing_branch" / "logic_conflict" / "redundant_branch"
    suggestion: str


# ------------------------------------------------------------
# 2. 需求解析 Agent
# ------------------------------------------------------------
class RequirementParserAgent:
    """将自然语言需求转为结构化检查点（基于简单规则）"""
    
    # 常用模式：条件 -> 动作
    CONDITION_PATTERNS = [
        (r"当\s*([^时，,]+)\s*时?[,，]\s*([^。]+)", 1, 2),           # 当...时，...
        (r"如果\s*([^，,]+)\s*[,，]\s*则?\s*([^。]+)", 1, 2),        # 如果...，则...
        (r"([^，,]+)时[,，]\s*([^。]+)", 1, 2),                      # ...时，...
    ]
    
    def parse(self, req_text: str, req_id: str = "REQ-001") -> List[CheckPoint]:
        """从一段需求文本中提取所有检查点"""
        points = []
        for pattern, cond_grp, act_grp in self.CONDITION_PATTERNS:
            matches = re.findall(pattern, req_text)
            for match in matches:
                condition = match[cond_grp-1].strip()
                action = match[act_grp-1].strip()
                points.append(CheckPoint(
                    req_id=req_id,
                    condition=condition,
                    expected_action=action,
                    source_text=req_text[:100]
                ))
        # 如果没有匹配到任何模式，则构建一个简单的“存在性”检查点（只要求代码中提及关键词）
        if not points:
            # 简单启发：提取第一个名词短语作为条件，全文本作为动作提示
            words = re.findall(r'[\w]+', req_text)
            if words:
                points.append(CheckPoint(
                    req_id=req_id,
                    condition=words[0],
                    expected_action=req_text[:50],
                    source_text=req_text
                ))
        return points


# ------------------------------------------------------------
# 3. 代码语义检索 Agent (AST 分析)
# ------------------------------------------------------------
class CodeAnalysisAgent:
    """提取 Python 代码中的所有条件分支 (if/elif/else)"""
    
    def extract_branches(self, file_path: str) -> List[CodeBranch]:
        branches = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                source = f.read()
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    # 提取 if 条件
                    cond_str = self._ast_condition_to_str(node.test)
                    # 提取动作关键词（return, raise, 赋值等）
                    action_hint = self._extract_action_hint(node.body)
                    branches.append(CodeBranch(
                        file=file_path,
                        line_no=node.lineno,
                        condition=cond_str,
                        action_hint=action_hint
                    ))
                    # 处理 elif / else (在 ast.If 中 orelse 也是一个 list)
                    for sub_node in node.orelse:
                        if isinstance(sub_node, ast.If):  # 真正的 elif 结构
                            cond_str_elif = self._ast_condition_to_str(sub_node.test)
                            action_hint_elif = self._extract_action_hint(sub_node.body)
                            branches.append(CodeBranch(
                                file=file_path,
                                line_no=sub_node.lineno,
                                condition=cond_str_elif,
                                action_hint=action_hint_elif
                            ))
                        else:
                            # else 分支，condition 记为 "else"
                            action_hint_else = self._extract_action_hint([sub_node] if not isinstance(sub_node, list) else sub_node)
                            branches.append(CodeBranch(
                                file=file_path,
                                line_no=sub_node.lineno if hasattr(sub_node, 'lineno') else node.lineno,
                                condition="else",
                                action_hint=action_hint_else
                            ))
        except Exception as e:
            print(f"[ERROR] 解析代码文件 {file_path} 失败: {e}")
        return branches
    
    def _ast_condition_to_str(self, test_node) -> str:
        """将 AST 条件节点转换为字符串"""
        if isinstance(test_node, ast.Compare):
            left = self._ast_to_simple_str(test_node.left)
            right = self._ast_to_simple_str(test_node.comparators[0])
            op = test_node.ops[0]
            op_str = {
                ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
                ast.Gt: ">", ast.GtE: ">=", ast.Is: "is", ast.IsNot: "is not"
            }.get(type(op), str(op))
            return f"{left} {op_str} {right}"
        elif isinstance(test_node, ast.Name):
            return test_node.id
        elif isinstance(test_node, ast.Constant):
            return str(test_node.value)
        else:
            return ast.unparse(test_node) if hasattr(ast, 'unparse') else str(test_node)
    
    def _ast_to_simple_str(self, node) -> str:
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return str(node.value)
        else:
            return "expr"
    
    def _extract_action_hint(self, body_nodes: List[ast.AST]) -> str:
        """从分支 body 中提取关键动作（return, raise, 特定赋值等）"""
        actions = []
        for node in body_nodes:
            if isinstance(node, (ast.Return, ast.Raise)):
                actions.append(node.__class__.__name__.lower())
            elif isinstance(node, ast.Assign):
                targets = [self._ast_to_simple_str(t) for t in node.targets if isinstance(t, ast.Name)]
                if targets:
                    actions.append(f"assign {','.join(targets)}")
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                if hasattr(node.value.func, 'id'):
                    actions.append(f"call {node.value.func.id}")
        return "; ".join(actions[:3]) if actions else "pass"


# ------------------------------------------------------------
# 4. 长链推理引擎
# ------------------------------------------------------------
class ConsistencyInferenceEngine:
    """对比检查点与代码分支，生成冲突列表"""
    
    def compare(self, check_points: List[CheckPoint], code_branches: List[CodeBranch]) -> List[Conflict]:
        conflicts = []
        
        # 简单匹配：检查每个检查点的条件是否在代码分支中出现（或语义相似）
        for cp in check_points:
            matched = False
            matched_branch = None
            for branch in code_branches:
                if self._conditions_similar(cp.condition, branch.condition):
                    matched = True
                    matched_branch = branch
                    # 进一步检验动作是否匹配（启发式）
                    if not self._action_matches(cp.expected_action, branch.action_hint):
                        conflicts.append(Conflict(
                            check_point=cp,
                            code_branch=branch,
                            conflict_type="logic_conflict",
                            suggestion=f"代码中条件 '{branch.condition}' 对应动作 '{branch.action_hint}'，与需求期望 '{cp.expected_action}' 不符"
                        ))
                    break
            if not matched:
                # 完全缺失该分支
                conflicts.append(Conflict(
                    check_point=cp,
                    code_branch=None,
                    conflict_type="missing_branch",
                    suggestion=f"未找到任何代码分支实现条件 '{cp.condition}' 对应的逻辑"
                ))
        
        # 检查代码中是否存在需求未覆盖的冗余分支（可选）
        used_branches = set()
        for conflict in conflicts:
            if conflict.code_branch:
                used_branches.add(conflict.code_branch)
        for branch in code_branches:
            if branch not in used_branches:
                # 标记为潜在冗余（不强求删除，仅提示）
                conflicts.append(Conflict(
                    check_point=CheckPoint(
                        req_id="[NONE]",
                        condition=branch.condition,
                        expected_action="(无对应需求)",
                        source_text=""
                    ),
                    code_branch=branch,
                    conflict_type="redundant_branch",
                    suggestion="代码中存在条件分支，但需求中没有明确对应的检查点，请确认是否为遗漏的需求"
                ))
        return conflicts


    def _conditions_similar(self, req_cond: str, code_cond: str) -> bool:
        """字符串级别的相似度（忽略空格、大小写，支持子串匹配）"""
        req_clean = re.sub(r'\s+', '', req_cond.lower())
        code_clean = re.sub(r'\s+', '', code_cond.lower())
        if req_clean == code_clean:
            return True
        # 包含关系
        if req_clean in code_clean or code_clean in req_clean:
            return True
        # 简单同义词映射
        synonyms = {
            "小于": "<", "大于": ">", "等于": "==", "不大于": "<=", "不小于": ">="
        }
        for syn, op in synonyms.items():
            if syn in req_clean and op in code_clean:
                return True
            if syn in code_clean and op in req_clean:
                return True
        return False

    def _action_matches(self, expected: str, actual: str) -> bool:
        """检查实际动作是否包含期望动作的关键词"""
        expected_keywords = set(re.findall(r'[\w]+', expected.lower()))
        actual_keywords = set(re.findall(r'[\w]+', actual.lower()))
        # 如果有交集则认为匹配（非常宽松）
        return len(expected_keywords.intersection(actual_keywords)) > 0


# ------------------------------------------------------------
# 5. 测试对齐 Agent（简单检查测试文件）
# ------------------------------------------------------------
class TestAlignmentAgent:
    """检查测试文件中是否提到了需求中的条件或动作"""
    
    def check(self, test_file: str, check_points: List[CheckPoint]) -> List[Tuple[CheckPoint, bool, str]]:
        results = []
        if not test_file or not Path(test_file).exists():
            return [(cp, False, f"测试文件 {test_file} 不存在，跳过测试对齐") for cp in check_points]
        
        try:
            with open(test_file, "r", encoding="utf-8") as f:
                test_source = f.read().lower()
        except Exception as e:
            return [(cp, False, f"读取测试文件失败: {e}") for cp in check_points]
        
        for cp in check_points:
            # 检查需求中的关键词是否出现在测试文件中
            keywords = set(re.findall(r'[\w]+', cp.condition.lower() + " " + cp.expected_action.lower()))
            matched = any(kw in test_source for kw in keywords if len(kw) > 2)
            if matched:
                results.append((cp, True, "测试文件中找到了相关断言或函数"))
            else:
                results.append((cp, False, "未在测试文件中发现相关关键词，建议补充测试用例"))
        return results


# ------------------------------------------------------------
# 6. 输出报告生成器
# ------------------------------------------------------------
def generate_markdown_report(conflicts: List[Conflict], test_results: List[Tuple[CheckPoint, bool, str]]):
    lines = [
        "# 需求-代码一致性校验报告\n",
        "## 1. 逻辑冲突/缺失列表\n",
        "| 需求ID | 条件 | 期望动作 | 冲突类型 | 代码位置 | 修复建议 |",
        "|--------|------|----------|----------|----------|----------|"
    ]
    for con in conflicts:
        req = con.check_point
        loc = f"{con.code_branch.file}:{con.code_branch.line_no}" if con.code_branch else "无对应代码"
        lines.append(f"| {req.req_id} | {req.condition} | {req.expected_action} | {con.conflict_type} | {loc} | {con.suggestion} |")
    
    lines.append("\n## 2. 测试对齐情况\n")
    lines.append("| 需求ID | 条件 | 是否覆盖 | 说明 |")
    lines.append("|--------|------|----------|------|")
    for cp, covered, msg in test_results:
        lines.append(f"| {cp.req_id} | {cp.condition} | {'✅' if covered else '❌'} | {msg} |")
    
    return "\n".join(lines)


# ------------------------------------------------------------
# 7. 主流程（多 Agent 编排）
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="需求-代码一致性校验 Agent")
    parser.add_argument("--code", required=True, help="待检查的 Python 代码文件路径")
    parser.add_argument("--test", help="测试文件路径（可选）")
    parser.add_argument("--req", default="当库存 <= 0 时，按钮置灰；如果用户是 VIP，则显示专属折扣。", 
                        help="需求文本（可简单用自然语言描述）")
    args = parser.parse_args()
    
    # Step 1: 需求解析
    req_agent = RequirementParserAgent()
    check_points = req_agent.parse(args.req, req_id="REQ-DEMO")
    print(f"[Agent] 解析出 {len(check_points)} 个检查点")
    
    # Step 2: 代码分析
    code_agent = CodeAnalysisAgent()
    branches = code_agent.extract_branches(args.code)
    print(f"[Agent] 从代码中提取到 {len(branches)} 个条件分支")
    
    # Step 3: 推理引擎
    engine = ConsistencyInferenceEngine()
    conflicts = engine.compare(check_points, branches)
    
    # Step 4: 测试对齐（若提供测试文件）
    test_agent = TestAlignmentAgent()
    test_results = test_agent.check(args.test, check_points) if args.test else [(cp, False, "未提供测试文件") for cp in check_points]
    
    # Step 5: 生成报告
    report = generate_markdown_report(conflicts, test_results)
    print("\n" + report)
    
    # 可选保存到文件
    output_file = "consistency_report.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存至 {output_file}")


# ------------------------------------------------------------
# 示例代码文件 (demo_code.py) 和 测试文件 (test_demo.py) 生成
# ------------------------------------------------------------
def create_demo_files():
    """创建演示用的示例代码和测试文件，方便直接验证"""
    demo_code = """
def process_order(stock, is_vip):
    if stock <= 0:
        return "disabled"
    if is_vip:
        discount = 0.9
        return f"VIP discount {discount}"
    return "normal"
"""
    demo_test = """
def test_process_order():
    assert process_order(0, False) == "disabled"
    # 缺少对 VIP 折扣的测试
"""
    with open("demo_code.py", "w") as f:
        f.write(demo_code)
    with open("test_demo.py", "w") as f:
        f.write(demo_test)
    print("已生成演示文件: demo_code.py, test_demo.py")


if __name__ == "__main__":
    # 如果直接运行且无参数，自动生成演示文件并运行检查
    if len(sys.argv) == 1:
        create_demo_files()
        sys.argv = ["consistency_agent.py", "--code", "demo_code.py", "--test", "test_demo.py"]
    main()