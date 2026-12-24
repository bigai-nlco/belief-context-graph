"""Publish Task State exhibits from paired historical Studio requests and graph snapshots."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from html import unescape
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))
RUN = "RUN-0054"
ATTEMPTS = "### Blocked or failed attempts (do not repeat as-is)"
ATTEMPT = re.compile(r'^- \[B(\d+)\](?: \(\+(\d+) similar\))? (web_(?:search|fetch)): "(.*)" → (blocked|failed)$')
# Editorial titles only. The actual row text, group counts, statuses and citations come from the logs.
EXAMPLES = {
    "119": {
        "title": "天气与美国户外休闲活动",
        "summary": "从两条被拦截的搜索，到相似搜索被归并、网页抓取失败。直到最后一次调用，Agent 看到的仍是尝试记录；气温阈值等五项的覆盖结论来自报告完成后的归档。",
        "calls": {5: "两条搜索被拦截", 7: "相似搜索归并，三次抓取失败", 38: "最后一次调用：八条尝试记录"},
        "attempts": {45: "户外参与度与天气", 47: "露营与气温阈值", 54: "户外活动的温度阈值", 56: "帐篷与房车露营",
                     66: "滑雪与气候网页", 67: "ScienceDirect 论文 5556", 68: "ScienceDirect 论文 1240",
                     88: "分活动气温阈值", 165: "休闲需求与林业资料", 210: "气候评估与旅游资料", 239: "林业与国家公园资料"},
        "archive_title": "五项交付均标为已覆盖",
        "deliverables": {
            "综合分析：气温升高对不同户外活动参与度的总体趋势及过热临界点": "气温与过热阈值",
            "综合分析：降雨、降雪对不同活动的差异影响": "降雨与降雪",
            "综合分析：气候变化对东北部、西南部等地区及不同活动的长期影响": "地区长期差异",
            "关键影响因素表：覆盖一般性游览、钓鱼、雪上活动、水上活动、露营、自行车和高尔夫，并列出高温方向、具体摄氏温度阈值、降水方向及补充说明": "分活动影响因素表",
            "报告说明阈值、参与度指标及气候情景估计的适用范围和局限": "指标与情景的局限",
        },
    },
    "23": {
        "title": "固态电池的成本与市场格局",
        "summary": "被拦截的价格预测搜索逐渐扩展到原料和市场资料的抓取。报告结束后，交付清单标出了仍缺的内容：预测数值、传统锂电池历史价格序列和可比的成本拆分。",
        "calls": {3: "价格预测搜索被拦截", 11: "出现论文和行业资料抓取失败", 18: "最后一次调用：六条尝试记录"},
        "attempts": {26: "价格与 2030 年成本预测", 105: "固态电解质原料成本", 115: "成本论文与技术资料",
                     116: "行业与政府资料", 164: "市场预测与成本文献", 218: "市场与厂商技术资料"},
        "archive_title": "两项已覆盖，三项部分覆盖",
        "deliverables": {
            "固态电池成本与价格现状及预测：整理Allied Market Research、Ampcera等机构或公司的具体预测数值，并区分BloombergNEF的LIB预测与SSB预测。": "固态电池成本预测",
            "对比传统锂离子电池2010年至今的历史价格与未来预测，并分析与SSB经济性的差异。": "传统锂电池价格对照",
            "拆解SSB成本构成，涵盖正极、隔膜、固态电解质及无机SSE金属原料成本估算。": "材料与组件成本拆分",
            "分析规模经济、涂布速度、资本支出及不同电解质路线对生产成本的影响。": "生产成本影响因素",
            "按高分子基、氧化物基、硫化物基制作全球主要参与者表格，列出技术动态、产能或进展及OEM合作伙伴，并注明截至2023年底的阶段。": "厂商、技术与合作伙伴",
        },
    },
}


def rows(path: Path) -> Iterator[tuple[int, dict]]:
    from workflows._shared.snapshot_files import open_text
    with open_text(path) as src:
        for line, raw in enumerate(src, 1):
            if raw.strip():
                yield line, json.loads(raw)


def match_snapshot(saved: dict, problem: str, call: int, turns: int) -> dict:
    snap = saved["snapshot"]
    if not (saved.get("snapshot_scope") == "acknowledged_update" and saved["call"] == call
            and saved["problem_id"] == snap["problem_id"] == problem
            and saved["stream_turn_index"] + 1 == snap["n_turns_ingested"] == turns):
        raise ValueError("Snapshot does not match the problem, call and ingested message count")
    return snap


def cited_beliefs(nodes: dict, ids: set) -> dict:
    if not ids <= nodes.keys():
        raise ValueError("Unresolved citation in this snapshot")
    return {i: {"text": nodes[i].get("belief") or nodes[i]["decision"], "role": nodes[i]["role"]} for i in sorted(ids)}


def before_frame(audit: dict, saved: dict, labels: dict, title: str) -> dict:
    snap = match_snapshot(saved, audit["problem_id"], audit["call"], audit["graph_n_turns_ingested"])
    msg, meta = audit["task_state_message"], audit["task_state"]
    if msg["role"] != "user" or not meta["injected"] or audit.get("fallback") is not None:
        raise ValueError("No Task State injection in this request")
    injection = msg["content"]
    lines = injection.splitlines()
    if not (lines[0] == "<task_state>" and lines[-1] == "</task_state>"
            and [s for s in lines if s.startswith("### ")] == [ATTEMPTS]):
        raise ValueError("Unexpected injected sections; review this exhibit")
    nodes = {n["id"]: n for n in snap["nodes"]}
    items, ids = [], []
    for line in lines[lines.index(ATTEMPTS) + 1:-1]:
        m = ATTEMPT.fullmatch(line)
        if not m:
            raise ValueError("Unrecognized attempt in actual injection")
        id_, similar, tool, target, status = m.groups()
        ref = int(id_)
        if ref not in labels or nodes.get(ref, {}).get("tool_name") != tool:
            raise ValueError("Tool call does not match the cited belief")
        items.append({"label": labels[ref], "text": unescape(target), "refs": [ref], "status": status,
                      "tool": tool, "similar": int(similar or 0)})
        ids.append(ref)
    if not ids or ids != meta["source_node_ids"] or len(set(ids)) != len(ids):
        raise ValueError("Displayed attempts do not match the request's source node IDs")
    return {"phase": "before", "call": audit["call"], "title": title, "ingested": snap["n_turns_ingested"],
            "items": items, "beliefs": cited_beliefs(nodes, set(ids)), "injection": injection}


def archive_frame(last: dict, flush: dict, saved: dict, labels: dict, title: str) -> dict:
    if not (flush.get("event") == "final_graph_flush" and flush.get("status") == "ok"
            and flush.get("problem_id") == last["problem_id"] and flush.get("graph_turns_written", 0) > 0):
        raise ValueError("No successful final graph flush for this problem")
    turns = last["graph_n_turns_ingested"] + flush["graph_turns_written"]
    snap = match_snapshot(saved, last["problem_id"], last["call"], turns)
    organized = snap["task_state"]["organized"]
    items = []
    for entry in organized["deliverables"]:
        name, status = entry["item"], entry["status"]
        if name not in labels or status not in {"partial", "covered", "blocked", "missing"}:
            raise ValueError("Unexpected final deliverable")
        items.append({"label": labels[name], "text": name, "status": status,
                      "refs": entry["evidence_ids"], "gap": entry.get("missing_detail", "")})
    if len(items) != len(labels) or {x["text"] for x in items} != labels.keys():
        raise ValueError("Final checklist membership changed")
    nodes = {n["id"]: n for n in snap["nodes"]}
    return {"phase": "archive", "afterCall": last["call"], "title": title, "ingested": turns, "items": items,
            "beliefs": cited_beliefs(nodes, {i for item in items for i in item["refs"]}), "organized": organized}


def build_case(run: Path, task: str, spec: dict) -> dict:
    trial = run / "drb2/trials" / task
    result = json.loads((trial / "result.json").read_bytes())
    if result["status"] != "completed" or str(result["task_id"]) != task:
        raise ValueError(f"Expected a completed drb2:{task}")
    logs = trial / "agent/bcg"
    audits, flushes, observed, request_lines = {}, [], set(), {}
    for line, event in rows(logs / "requests.jsonl"):
        call = event.get("call")
        if isinstance(call, int):
            observed.add(call)
        if call in spec["calls"]:
            if call in audits and audits[call] != event:
                raise ValueError(f"Conflicting request records for call {call}")
            audits[call] = event  # Identical retry logs represent the same input; keep both source lines.
            request_lines.setdefault(call, []).append(line)
        if event.get("event") == "final_graph_flush":
            flushes.append((line, event))
    if audits.keys() != spec["calls"].keys() or max(observed) != max(audits) or len(flushes) != 1:
        raise ValueError("Missing selected calls, last call, or unique final flush")
    last_call = max(observed)
    flush_line, flush = flushes[0]
    if flush_line <= max(request_lines[last_call]):
        raise ValueError("Final flush predates the final request")
    stages, archive = {}, None
    for line, record in rows(logs / "graph_snapshots.jsonl"):
        call = record["call"]
        turns = record["snapshot"]["n_turns_ingested"]
        if call in audits and turns == audits[call]["graph_n_turns_ingested"]:
            if call in stages:
                raise ValueError("Ambiguous pre-call snapshot")
            stages[call] = {**before_frame(audits[call], record, spec["attempts"], spec["calls"][call]),
                            "requestLines": request_lines[call], "snapshotLine": line}
        if record["snapshot"]["task_state"].get("organized"):
            if archive is not None or last_call not in stages or line <= stages[last_call]["snapshotLine"]:
                raise ValueError("The deliverable checklist is not exclusive to the post-report snapshot")
            archive = {**archive_frame(audits[last_call], flush, record, spec["deliverables"], spec["archive_title"]),
                       "flushLine": flush_line, "snapshotLine": line}
    if stages.keys() != spec["calls"].keys() or archive is None:
        raise ValueError(f"Missing historical snapshots for drb2:{task}")
    question = json.loads((run / "drb2/_cases" / f"{task}.json").read_bytes())["question"]
    return {"id": task, "title": spec["title"], "summary": spec["summary"], "questionLead": question.splitlines()[0],
            "stages": [stages[call] for call in sorted(stages)] + [archive]}


def build(run: Path) -> dict:
    if run.name != RUN:
        raise ValueError(f"Exhibits are curated for {RUN}")
    return {"run": run.name, "benchmark": "drb2", "cases": [build_case(run, t, s) for t, s in EXAMPLES.items()]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio-results", type=Path, default=HERE.parents[1] / "results/studio")
    parser.add_argument("--output", type=Path, default=HERE / "task-state-examples.json")
    parser.add_argument("--check", action="store_true", help="Compare with the published artifact; write nothing")
    args = parser.parse_args()
    content = json.dumps(build(args.studio_results / RUN), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if content != args.output.read_text(encoding="utf-8"):
            raise SystemExit("Published Task State examples differ from the source records")
    else:
        args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
