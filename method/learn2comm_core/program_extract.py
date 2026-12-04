"""Semantics-preserving program extraction for an already generated response.

Removes only non-Python answer containers and top-level demonstration calls.
Function bodies,indentation/algorithms,host tests and reference outputs are not
repaired. Original source validation still applies after normalization.
"""
import ast
import re
import symtable


def fenced(text):return re.findall(r"```(?:python)?[ \t]*\n(.*?)```",text,re.S)


def _global_references(code):
    refs=set();table=symtable.symtable(code,"<actual_model_response>","exec")
    def visit(child):
        for symbol in child.get_symbols():
            if symbol.is_global()and symbol.is_referenced():refs.add(symbol.get_name())
        for nested in child.get_children():visit(nested)
    for child in table.get_children():visit(child)
    return refs


def extract_construct_program(text):
    raw_blocks=fenced(text)
    if not raw_blocks:raw_blocks=[text.strip()]
    candidates=[]
    for raw in raw_blocks:
        candidate=raw.strip();actions=[]
        try:tree=ast.parse(candidate)
        except SyntaxError:
            clean,n=re.subn(r"<answer>.*?</answer>","",candidate,flags=re.S)
            if not n:continue
            try:tree=ast.parse(clean.strip())
            except SyntaxError:continue
            candidate=clean.strip();actions.append(dict(action="removed_nonPython_answer_containers",count=n))
        entries=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in["f","F"]]
        if entries:candidates.append((raw,candidate,tree,actions))
    if not candidates:
        return dict(raw_extracted_program=raw_blocks[-1]if raw_blocks else"",normalized_extracted_program="",
            program_normalization_actions=[],extraction_reason="no_complete_parseable_function_module")
    raw,code,tree,actions=candidates[-1]
    try:needed=_global_references(code)
    except SyntaxError:
        return dict(raw_extracted_program=raw,normalized_extracted_program="",
            program_normalization_actions=actions,extraction_reason="invalid_module_scope_no_algorithm_repair")
    # Resolve references used in global bindings,including transitive constants.
    while True:
        before=set(needed)
        for node in tree.body:
            if isinstance(node,(ast.Assign,ast.AnnAssign)):
                targets=node.targets if isinstance(node,ast.Assign)else[node.target]
                names={n.id for target in targets for n in ast.walk(target)if isinstance(n,ast.Name)}
                if names&needed:needed.update(n.id for n in ast.walk(node.value)if isinstance(n,ast.Name)and isinstance(n.ctx,ast.Load))
        if needed==before:break
    kept=[]
    for node in tree.body:
        drop=False;reason=None
        if isinstance(node,ast.Expr)and isinstance(node.value,ast.Call):
            call=node.value;name=call.func.id if isinstance(call.func,ast.Name)else None
            if name in["print","f","F"]:
                # A nested unknown call might initialize a real dependency;leave
                # that module untouched for the original validator to decide.
                nested=[n for arg in call.args for n in ast.walk(arg)if isinstance(n,ast.Call)]
                if all(isinstance(n.func,ast.Name)and n.func.id in["f","F"]for n in nested):
                    drop=True;reason="top_level_demo_call"
        elif isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets=node.targets if isinstance(node,ast.Assign)else[node.target]
            names={n.id for target in targets for n in ast.walk(target)if isinstance(n,ast.Name)}
            call=node.value
            if not names&needed and isinstance(call,ast.Call)and isinstance(call.func,ast.Name)and call.func.id in["f","F","print"]:
                drop=True;reason="unused_demo_result_binding"
        if drop:actions.append(dict(action=reason,line=node.lineno,statement=ast.unparse(node)))
        else:kept.append(node)
    tree.body=kept
    lower=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=="f"]
    upper=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=="F"]
    if not lower and len(upper)==1:
        # Do not rename into an existing unrelated f binding.
        if any(isinstance(n,ast.Name)and n.id=="f"for n in ast.walk(tree)):
            return dict(raw_extracted_program=raw,normalized_extracted_program="",
                program_normalization_actions=actions,extraction_reason="F_to_f_name_collision_no_repair")
        class PublicEntry(ast.NodeTransformer):
            def visit_FunctionDef(self,node):
                if node.name=="F":node.name="f"
                return self.generic_visit(node)
            def visit_Name(self,node):
                if node.id=="F":node.id="f"
                return node
        tree=PublicEntry().visit(tree)
        actions.append(dict(action="public_entrypoint_F_renamed_to_f",algorithm_or_body_changed=False))
    normalized=ast.unparse(ast.fix_missing_locations(tree))
    return dict(raw_extracted_program=raw,normalized_extracted_program=normalized,
        program_normalization_actions=actions,extraction_reason="complete_module_with_original_function_bodies",
        extraction_revision="semantic_program_extraction_v2")
