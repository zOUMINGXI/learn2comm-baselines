import ast
import re

def same_value(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b
def renamed_component(code,name):
    tree=ast.parse(code)
    class Rename(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            if node.name=="f":node.name=name
            return self.generic_visit(node)
        def visit_Name(self,node):
            if node.id=="f":node.id=name
            return node
    return ast.unparse(Rename().visit(tree))
def literal_correct(text,expected):
 tags=re.findall(r"<answer>(.*?)</answer>",text,re.S)
 try:return ast.literal_eval(tags[-1].strip() if tags else text.rsplit("</think>",1)[-1].strip())==expected
 except (ValueError,SyntaxError,TypeError):return False
def message_text(text:str)->str:
 spans=re.findall(r"<answer>(.*?)</answer>",text,re.S)
 if spans:return spans[-1].strip()
 text=re.sub(r"<think>.*?</think>","",text,flags=re.S)
 if "</think>" in text:text=text.rsplit("</think>",1)[-1]
 return re.sub(r"</?answer>","",text).strip()
