# BCG monotonic prefix graph

One graph builder serves the agent, batch replay and SDK. The HTTP protocol
continues to use `unified`, `engine: belief_v2` and `compaction_route: prefix_graph`.
These values also identify existing snapshots and experiment profiles.

## Source map

| Area | File |
| --- | --- |
| Step extraction, evidence spans, edge recall and merging | [graph_builder.py](construct/unified/graph_builder.py) |
| Fold judge, task state, pruning and catch-up | [task_organizer.py](construct/unified/task_organizer.py) |
| Nodes, edges and snapshots | [graph.py](construct/unified/graph.py) |
| Builder settings | [options.py](construct/unified/options.py) |
| Online sessions | [online.py](construct/unified/online.py) |
| Batch replay | [pipeline.py](construct/unified/pipeline.py) |
| Prefix projection and evidence recovery | [prefix_graph.py](../workflows/stateful_react_agent/bcg/prefix_graph.py) |
| Step admission, checkpoints and request assembly | [runtime.py](../workflows/stateful_react_agent/bcg/runtime.py) |
| Input accounting and overflow handling | [window.py](../workflows/stateful_react_agent/bcg/window.py) |

## Running locally

Use the [project installation guide](../README.md) and configure the graph
model, embedding model and credentials in a separate workspace. To inspect the
available options without contacting a model, run these commands from the project root.

```bash
python -m bcg.construct server unified --help
python -m bcg.apps.run unified --help
python -m bcg.apps.online_driver unified --help
python -m pytest -q tests/test_prefix_graph.py tests/test_prefix_counter.py
```

Use a dedicated graph output directory for each installation. Batch processing
writes one result.json per item. Each live session publishes its latest snapshot
in belief_graph_latest.json. The client stores its frozen recovery snapshot,
confirmed steps and committed task state in its own state.json.
