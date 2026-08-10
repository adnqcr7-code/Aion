"""Token-aligned labels for AION's promoted code-native objectives.

The first implementation targets Python because it has a standard AST and
stdlib tokenizer. Other languages can be added behind the same interface.
This module never executes source code; state labels are static data-flow
phases, avoiding arbitrary-code execution during corpus construction.
"""
from __future__ import annotations
import ast, io, tokenize
from typing import Dict, List


def _tok_spans(source: str):
    out=[]
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        if t.type in {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}:
            continue
        out.append((t.start,t.end,t.string))
    return out


def _line_offsets(source: str):
    lines=source.splitlines(True); acc=[0];
    for ln in lines: acc.append(acc[-1]+len(ln))
    return acc


def _abs(off, pos): return off[pos[0]-1]+pos[1]


def build_python_labels(source: str) -> Dict[str,List[int]]:
    """Return token-aligned labels: state phase, entity id, syntax hierarchy."""
    toks=_tok_spans(source); off=_line_offsets(source); tree=ast.parse(source)
    n=len(toks); state=[-100]*n; entity=[-100]*n; hierarchy=[-100]*n
    # Small bounded vocabularies are intentional. Unknown/complex entities are ignored.
    entity_map={}; next_ent=1
    def eid(name):
        nonlocal next_ent
        if name not in entity_map:
            if next_ent>=64: return -100
            entity_map[name]=next_ent; next_ent+=1
        return entity_map[name]
    # Gather names by AST span and assign entity identities.
    spans=[]
    for node in ast.walk(tree):
        if isinstance(node,(ast.Name,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            name=getattr(node,'id',None) or getattr(node,'name',None)
            if name and hasattr(node,'lineno'):
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                    col=getattr(node,'col_offset',0); endcol=col+len(name)
                else:
                    col=getattr(node,'col_offset',0); endcol=col+len(name)
                spans.append((_abs(off,(node.lineno,col)),_abs(off,(node.lineno,endcol)),eid(name)))
    # Hierarchy is AST nesting depth, clipped to the 0..7 head vocabulary.
    def walk(node, depth=0):
        if hasattr(node,'lineno'):
            a=_abs(off,(node.lineno,getattr(node,'col_offset',0)))
            end=getattr(node,'end_lineno',node.lineno); ec=getattr(node,'end_col_offset',0)
            b=_abs(off,(end,ec))
            for i,(ta,tb,_) in enumerate(toks):
                if ta>=a and tb<=b: hierarchy[i]=min(7,depth)
        for ch in ast.iter_child_nodes(node): walk(ch,depth+1)
    walk(tree)
    # State phase is a static statement/data-flow phase, not an execution trace.
    # Each top-level/nested statement increments the phase; later token positions
    # inherit the phase. This gives the model a coarse program-dynamics signal.
    statements=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.stmt) and hasattr(node,'lineno'):
            a=_abs(off,(node.lineno,getattr(node,'col_offset',0))); statements.append((a,node))
    statements.sort(); phase=0; si=0
    for i,(ta,tb,_) in enumerate(toks):
        while si<len(statements) and ta>=statements[si][0]: phase=min(15,phase+1); si+=1
        state[i]=phase
    for i,(ta,tb,txt) in enumerate(toks):
        for a,b,e in spans:
            if ta>=a and tb<=b: entity[i]=e; break
    return {"state":state,"entity":entity,"hierarchy":hierarchy}
