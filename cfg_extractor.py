"""Small CFG helpers for Python source and Capstone-disassembled code."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import networkx as nx


def extract_python_cfg(source: str, function_name: str | None = None) -> nx.MultiDiGraph:
    """Build a statement-level CFG for a Python module or one named function."""
    tree = ast.parse(source)
    if function_name is not None:
        candidates = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
        ]
        if not candidates:
            raise ValueError(f"Function not found: {function_name}")
        statements = candidates[0].body
    else:
        statements = tree.body

    graph = nx.MultiDiGraph()
    graph.graph.update(source_type="python", function=function_name)
    counter = 0

    def add_block(node: ast.stmt, kind: str, code: str) -> str:
        nonlocal counter
        block_id = f"src:{counter:04d}"
        counter += 1
        graph.add_node(
            block_id,
            kind=kind,
            code=code,
            start_line=getattr(node, "lineno", None),
            end_line=getattr(node, "end_lineno", None),
        )
        return block_id

    def connect(
        source_id: str,
        target_id: str | None,
        *,
        edge_type: str = "unconditional",
        condition: str | None = None,
        branch: str | None = None,
    ) -> None:
        if target_id is not None:
            graph.add_edge(
                source_id,
                target_id,
                edge_type=edge_type,
                condition=condition,
                branch=branch,
            )

    def build_sequence(
        body: list[ast.stmt],
        following: str | None,
        break_target: str | None = None,
        continue_target: str | None = None,
    ) -> str | None:
        entry = following
        for stmt in reversed(body):
            if isinstance(stmt, ast.If):
                condition = ast.unparse(stmt.test)
                branch = add_block(stmt, "branch", condition)
                true_entry = build_sequence(stmt.body, entry, break_target, continue_target)
                false_entry = build_sequence(stmt.orelse, entry, break_target, continue_target)
                connect(branch, true_entry, edge_type="conditional", condition=condition,
                        branch="true")
                connect(branch, false_entry, edge_type="conditional", condition=condition,
                        branch="false")
                entry = branch
            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                condition = (
                    ast.unparse(stmt.test) if isinstance(stmt, ast.While)
                    else f"next({ast.unparse(stmt.iter)})"
                )
                header = add_block(stmt, "loop", condition)
                loop_else = build_sequence(stmt.orelse, entry, break_target, continue_target)
                body_entry = build_sequence(stmt.body, header, entry, header)
                connect(header, body_entry, edge_type="conditional", condition=condition,
                        branch="true")
                connect(header, loop_else, edge_type="conditional", condition=condition,
                        branch="false")
                entry = header
            elif isinstance(stmt, ast.Break):
                block = add_block(stmt, "break", "break")
                connect(block, break_target)
                entry = block
            elif isinstance(stmt, ast.Continue):
                block = add_block(stmt, "continue", "continue")
                connect(block, continue_target)
                entry = block
            elif isinstance(stmt, (ast.Return, ast.Raise)):
                label = ast.unparse(stmt)
                entry = add_block(stmt, "exit", label)
            else:
                code = ast.get_source_segment(source, stmt) or ast.unparse(stmt)
                block = add_block(stmt, "statement", code)
                connect(block, entry)
                entry = block
        return entry

    graph.graph["entry"] = build_sequence(statements, None)
    return graph


def extract_binary_cfg(
    data: bytes,
    *,
    arch: int,
    mode: int,
    base_address: int = 0,
) -> nx.MultiDiGraph:
    """Disassemble one byte range with Capstone and link its basic blocks."""
    try:
        import capstone
    except ImportError as exc:
        raise RuntimeError("Binary CFG extraction requires Capstone; install the 'cfg' extra.") from exc

    decoder = capstone.Cs(arch, mode)
    decoder.detail = True
    instructions = list(decoder.disasm(data, base_address))
    graph = nx.MultiDiGraph()
    graph.graph.update(source_type="binary", base_address=base_address)
    if not instructions:
        return graph

    address_set = {insn.address for insn in instructions}
    leaders = {instructions[0].address}
    for index, insn in enumerate(instructions):
        next_address = insn.address + insn.size
        is_jump = insn.group(capstone.CS_GRP_JUMP)
        is_call = insn.group(capstone.CS_GRP_CALL)
        is_return = insn.group(capstone.CS_GRP_RET)
        if is_jump and insn.operands and insn.operands[0].type == getattr(capstone, "CS_OP_IMM", 2):
            target = insn.operands[0].imm
            if target in address_set:
                leaders.add(target)
        if (is_jump or is_call or is_return) and index + 1 < len(instructions):
            leaders.add(instructions[index + 1].address)

    blocks: list[list[Any]] = []
    current: list[Any] = []
    for insn in instructions:
        if current and (
            insn.address in leaders
            or current[-1].address + current[-1].size != insn.address
            or current[-1].group(capstone.CS_GRP_JUMP)
            or current[-1].group(capstone.CS_GRP_CALL)
            or current[-1].group(capstone.CS_GRP_RET)
        ):
            blocks.append(current)
            current = []
        current.append(insn)
    if current:
        blocks.append(current)

    block_ids: dict[int, str] = {}
    for block in blocks:
        start = block[0].address
        block_id = f"0x{start:x}"
        block_ids[start] = block_id
        graph.add_node(
            block_id,
            kind="basic_block",
            start_address=start,
            end_address=block[-1].address + block[-1].size,
            instructions=[f"{insn.mnemonic} {insn.op_str}".rstrip() for insn in block],
            jump_targets=[],
        )

    def target_id(address: int) -> str:
        if address in block_ids:
            return block_ids[address]
        node_id = f"0x{address:x}"
        if node_id not in graph:
            graph.add_node(node_id, kind="external_target", start_address=address, decoded=False)
        return node_id

    unconditional_names = {"j", "jmp", "ljmp", "b", "br", "bx", "jr"}
    for index, block in enumerate(blocks):
        source_id = block_ids[block[0].address]
        last = block[-1]
        next_address = last.address + last.size
        is_jump = last.group(capstone.CS_GRP_JUMP)
        is_call = last.group(capstone.CS_GRP_CALL)
        is_return = last.group(capstone.CS_GRP_RET)
        target = None
        if (
            (is_jump or is_call)
            and last.operands
            and last.operands[0].type == getattr(capstone, "CS_OP_IMM", 2)
        ):
            target = last.operands[0].imm

        if target is not None:
            jump_targets = graph.nodes[source_id]["jump_targets"]
            jump_targets.append(target)
            target_node = target_id(target)
            conditional = is_jump and last.mnemonic not in unconditional_names
            graph.add_edge(
                source_id,
                target_node,
                edge_type="conditional" if conditional else "unconditional",
                condition=last.mnemonic if conditional else None,
                flow="call" if is_call else "branch",
                jump_target=target,
            )
        elif is_jump or is_call:
            operand = last.op_str or "unknown"
            unresolved_id = f"indirect:{source_id}:{operand}"
            graph.add_node(unresolved_id, kind="indirect_target", decoded=False, operand=operand)
            graph.add_edge(
                source_id,
                unresolved_id,
                edge_type="conditional" if is_jump and last.mnemonic not in unconditional_names
                else "unconditional",
                condition=last.mnemonic if is_jump and last.mnemonic not in unconditional_names
                else None,
                flow="call" if is_call else "branch",
                jump_target=operand,
            )

        has_fallthrough = not is_return and (
            not is_jump or last.mnemonic not in unconditional_names or is_call
        )
        if has_fallthrough and next_address in block_ids:
            conditional = is_jump and last.mnemonic not in unconditional_names
            graph.add_edge(
                source_id,
                block_ids[next_address],
                edge_type="conditional" if conditional else "unconditional",
                condition=f"not ({last.mnemonic})" if conditional else None,
                flow="fallthrough",
            )
        elif not (is_jump or is_call or is_return) and index + 1 < len(blocks):
            following = blocks[index + 1][0].address
            if following in block_ids:
                graph.add_edge(source_id, block_ids[following], edge_type="unconditional",
                               flow="fallthrough")

    graph.graph["entry"] = block_ids[instructions[0].address]
    return graph


def cfg_metadata(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Return a JSON-ready node/edge representation of a CFG."""
    def node_order(item: tuple[Any, dict[str, Any]]) -> tuple[int, float | str, str]:
        node_id, attributes = item
        position = attributes.get("start_address", attributes.get("start_line"))
        if isinstance(position, (int, float)):
            return 0, float(position), str(node_id)
        return 1, str(position or ""), str(node_id)

    nodes = [
        {"id": node_id, **attributes}
        for node_id, attributes in sorted(graph.nodes(data=True), key=node_order)
    ]
    edges = []
    for source_id, target_id, key, attributes in graph.edges(keys=True, data=True):
        edges.append({
            "source": source_id,
            "target": target_id,
            "key": key,
            **attributes,
        })
    edges.sort(key=lambda edge: (str(edge["source"]), str(edge["target"]), edge["key"]))
    return {"schema_version": 1, **graph.graph, "nodes": nodes, "edges": edges}


def write_cfg_json(graph: nx.MultiDiGraph, path: str | Path) -> None:
    """Write CFG metadata as indented UTF-8 JSON."""
    Path(path).write_text(
        json.dumps(cfg_metadata(graph), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
