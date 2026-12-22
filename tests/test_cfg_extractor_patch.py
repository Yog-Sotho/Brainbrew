import json

import pytest

from cfg_extractor import cfg_metadata, extract_binary_cfg, extract_python_cfg


def test_python_cfg_keeps_branch_condition_and_json_edges():
    graph = extract_python_cfg(
        "if ready:\n"
        "    run()\n"
        "else:\n"
        "    wait()\n"
    )

    branches = [
        edge for _, _, edge in graph.edges(data=True) if edge["edge_type"] == "conditional"
    ]
    assert {edge["branch"] for edge in branches} == {"true", "false"}
    assert all(edge["condition"] == "ready" for edge in branches)
    assert json.loads(json.dumps(cfg_metadata(graph)))["schema_version"] == 1


def test_binary_cfg_tracks_conditional_target_and_fallthrough():
    capstone = pytest.importorskip("capstone")
    graph = extract_binary_cfg(
        bytes.fromhex("85 ff 74 02 90 90 c3"),
        arch=capstone.CS_ARCH_X86,
        mode=capstone.CS_MODE_64,
        base_address=0x1000,
    )

    block_edges = [
        edge for source, _, edge in graph.edges(data=True) if source == "0x1000"
    ]
    assert {edge["edge_type"] for edge in block_edges} == {"conditional"}
    assert {edge.get("jump_target") for edge in block_edges} == {0x1006, None}
