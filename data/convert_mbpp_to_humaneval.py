
import os, json, re, ast, textwrap
from typing import List, Dict, Any

def first_def_line(code: str):
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                break
    except Exception:
        pass
    match = re.search(r"(?m)^\s*def\s+\w+\s*\(.*\)\s*:", code or "")
    return match.group(0).strip() if match else None

def entry_point_from_def(def_line: str):
    m = re.match(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", def_line or "")
    return m.group(1) if m else None

def indent_block(block: str, n_spaces: int = 4) -> str:
    return textwrap.indent(block.rstrip("\n"), " " * n_spaces) + "\n"

def build_prompt(def_line: str, description: str) -> str:
    description = (description or "").strip().rstrip("\n")
    def_line = (def_line or "").strip()
    doc = '\"\"\"\\n' + description + "\\n\"\"\""
    return f"{def_line}\\n{indent_block(doc, 4)}{indent_block('pass', 4)}"

def normalize_test_fields(item: Dict[str, Any]):
    imports = item.get("test_imports") or item.get("imports") or ""
    if isinstance(imports, list):
        imports = "\\n".join(imports)
    test = item.get("test") or ""
    test_list = item.get("test_list") or item.get("tests") or []
    if isinstance(test_list, str):
        lines = [ln.strip() for ln in re.split(r"[\\n;]+", test_list) if ln.strip()]
        test_list = [ln for ln in lines if ln.startswith("assert ")]
    elif not isinstance(test_list, list):
        test_list = []
    if not test:
        if test_list:
            test = "\\n".join(test_list)
    else:
        if isinstance(test, list):
            test = "\\n".join(test)
    return {"imports": imports or "", "test": test or "", "test_list": test_list}

def convert_mbpp_to_humaneval(input_paths, output_path):
    records = []
    for p in input_paths:
        if p.endswith(".json"):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    records.extend(data)
                elif isinstance(data, dict) and "data" in data:
                    records.extend(data["data"])
                else:
                    raise ValueError(f"Unexpected JSON structure in {p}")
        else:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))

    out = []
    for i, item in enumerate(records):
        raw_id = item.get("task_id") or item.get("id") or item.get("idx") or item.get("source_id") or str(i)
        try:
            raw_id_str = str(int(raw_id))
        except Exception:
            raw_id_str = str(raw_id)

        description = item.get("text") or item.get("prompt") or item.get("description") or ""
        code = item.get("code") or item.get("canonical_solution") or item.get("solution") or ""
        if not code and isinstance(item.get("code"), dict):
            code = item["code"].get("text", "")

        def_line = first_def_line(code)
        if not def_line:
            continue
        entry_point = entry_point_from_def(def_line)
        if not entry_point:
            continue

        tests_norm = normalize_test_fields(item)
        imports = tests_norm["imports"]
        test_body = tests_norm["test"].strip()
        test_list = tests_norm["test_list"]
        test_full = (imports + "\\n" + test_body).strip() if imports else test_body

        prompt = build_prompt(def_line, description or f"Implement function `{entry_point}`.")

        out.append({
            "task_id": f"MBPP/{raw_id_str}",
            "prompt": prompt,
            "canonical_solution": code,
            "test": test_full,
            "entry_point": entry_point,
            "test_list": test_list,
            "test_imports": imports,
            "def_line": def_line,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="Paths to sanitized-mbpp.json and/or mbpp.jsonl")
    ap.add_argument("--output", required=True, help="Path to write HumanEval-style JSONL")
    args = ap.parse_args()
    convert_mbpp_to_humaneval(args.input, args.output)
