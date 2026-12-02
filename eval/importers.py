"""Common plain-tree converters for Mapsy mind maps and NotebookLM exports."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any


def mindmap_to_plain_tree(mindmap: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge Mapsy's per-section maps under one document root: (id, label, parent, depth)."""
    if not mindmap:
        return []
    root_id = "__doc_root__"
    tree = [{"id": root_id, "label": str(mindmap.get("title") or "Document"), "parent": None, "depth": 0}]
    for t_idx, topic in enumerate(mindmap.get("sections") or mindmap.get("topics") or []):
        prefix = f"t{t_idx}_"
        for n in topic.get("nodes") or []:
            nid = prefix + str(n.get("id", ""))
            parent = (prefix + str(n["parent"])) if n.get("parent") else root_id
            depth = int(n.get("depth") or 0) + 1
            tree.append({"id": nid, "label": str(n.get("label", "")).strip(), "parent": parent, "depth": depth})
    return tree


def parse_notebooklm_markdown(md_text: str) -> list[dict[str, Any]]:
    """Convert NotebookLM Chrome-extension Markdown outline into common plain tree."""
    tree: list[dict[str, Any]] = []
    stack: list[tuple[int, str]] = []
    for line in md_text.splitlines():
        m = re.match(r"^(\s*)([-*]|\#+)\s+(.*)$", line)
        if not m:
            continue
        indent_str, marker, label = m.groups()
        depth = len(marker) - 1 if marker.startswith("#") else (len(indent_str) // 2) + 1
        while stack and stack[-1][0] >= depth:
            stack.pop()
        parent = stack[-1][1] if stack else None
        nid = f"nlm_{len(tree)}"
        tree.append({"id": nid, "label": label.strip(), "parent": parent, "depth": len(stack)})
        stack.append((depth, nid))
    return tree


def parse_notebooklm_opml(xml_text: str) -> list[dict[str, Any]]:
    """Convert FreeMind/OPML XML export into common plain tree."""
    root = ET.fromstring(xml_text)
    tree: list[dict[str, Any]] = []

    def walk(elem: ET.Element, parent_id: str | None, depth: int) -> None:
        label = elem.attrib.get("text") or elem.attrib.get("TEXT") or elem.attrib.get("title")
        cur_parent, cur_depth = parent_id, depth
        if label:
            nid = f"nlm_{len(tree)}"
            tree.append({"id": nid, "label": label.strip(), "parent": parent_id, "depth": depth})
            cur_parent, cur_depth = nid, depth + 1
        for child in elem:
            walk(child, cur_parent, cur_depth)

    walk(root, None, 0)
    return tree


def parse_notebooklm_json(raw_json: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    """Convert hierarchical JSON export ({name/label/title, children}) into common plain tree."""
    tree: list[dict[str, Any]] = []

    def walk(node: Any, parent_id: str | None, depth: int) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, parent_id, depth)
            return
        if not isinstance(node, dict):
            return
        label = node.get("label") or node.get("name") or node.get("title") or node.get("text")
        cur_parent, cur_depth = parent_id, depth
        if label:
            nid = f"nlm_{len(tree)}"
            tree.append({"id": nid, "label": str(label).strip(), "parent": parent_id, "depth": depth})
            cur_parent, cur_depth = nid, depth + 1
        for child in node.get("children") or node.get("nodes") or []:
            walk(child, cur_parent, cur_depth)

    walk(raw_json, None, 0)
    return tree
