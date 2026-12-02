"""Mode names shared by the research workflow, benchmark runner and Studio."""

GRAPH_MODES = ("bcg", "bcg_no_retrieval", "bcg_compaction")
FRONTIER_BASELINES = ("simple_default", "benchmark_default")
GRAPH_FREE_REACT_MODES = ("default", *FRONTIER_BASELINES, "quest")
REACT_MODES = (*GRAPH_MODES, *GRAPH_FREE_REACT_MODES)
REPORT_MODES = (*REACT_MODES, "clm")
