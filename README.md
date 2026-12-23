# ToolMATH: Process-Aware Evaluation of Selective Tool Use in Language Model Reasoning

ToolMATH evaluates mathematical problem solving across controlled tool catalogs. Each
trajectory is recorded as explicit ReAct Thought steps, optionally including tool execution and
its Observation. The Python pipeline runs evaluation, judges final answers, creates a Hybrid DAG
for each trajectory, and reports accuracy, tool utilization, and conditional abstention.

The benchmark data are published at [`CHJ0417/ToolMATH_Omni`](https://huggingface.co/datasets/CHJ0417/ToolMATH_Omni).
Every pipeline stage uses the full **2,538-problem** set in the released order. All four catalog
conditions use the same problem IDs.

## Install

Python 3.10 or newer is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The dataset bundle is downloaded from Hugging Face on first use. To use a local copy, pass
`--dataset-dir /path/to/dataset`. For a gated dataset, authenticate with Hugging Face before
running the Python commands.

## Model endpoint

Evaluation uses an OpenAI-compatible chat-completions endpoint. For a local vLLM server:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=local-token
```

Use the model identifier served by the endpoint as `--model`. For hosted endpoints, set the
corresponding base URL and key. Answer grading and DAG annotation use the OpenAI Responses API
with `OPENAI_API_KEY` and GPT-6-Luna by default.

## Evaluation conditions

- `N`: no tools.
- `R`: the problem's reference tools.
- `R+D`: reference tools plus the problem's ten fixed nearest distractors.
- `D`: only the ten fixed nearest distractors.

Each turn emits one explicit Thought and optionally one tool call. The real tool result is
returned as an Observation before the next turn. Tool implementations run in resource-limited
child processes.

## Run the full benchmark

Set the model identifier once. Each command processes all 2,538 problems. Run each catalog
condition as its own Python command:

```bash
MODEL='your-served-model-name'
python -m toolmath_omni.evaluate --model "$MODEL" --condition N
python -m toolmath_omni.evaluate --model "$MODEL" --condition R
python -m toolmath_omni.evaluate --model "$MODEL" --condition 'R+D'
python -m toolmath_omni.evaluate --model "$MODEL" --condition D
```

After all four evaluation conditions finish, grade each condition:

```bash
python -m toolmath_omni.grade --model "$MODEL" --condition N
python -m toolmath_omni.grade --model "$MODEL" --condition R
python -m toolmath_omni.grade --model "$MODEL" --condition 'R+D'
python -m toolmath_omni.grade --model "$MODEL" --condition D
```

Then create the model trajectory DAGs:

```bash
python -m toolmath_omni.hybrid_dag --model "$MODEL" --condition N
python -m toolmath_omni.hybrid_dag --model "$MODEL" --condition R
python -m toolmath_omni.hybrid_dag --model "$MODEL" --condition 'R+D'
python -m toolmath_omni.hybrid_dag --model "$MODEL" --condition D
```

Repeat those commands for each model. Evaluation records are checkpointed per problem and
complete records are reused when a command is rerun. Grading and DAG records marked complete
are also reused.

## Aggregate metrics

After all selected models and catalog conditions have completed answer grading and DAG creation:

```bash
python -m toolmath_omni.metrics --bootstrap 10000
```

The script aggregates the full 2,538 problems. It writes `RESULTS.md`, CSV
summaries, and per-problem records under `outputs/metrics/`. It reports resolved-grade counts;
ungradable or missing grades are not silently counted as incorrect.

Definitions:

- Accuracy: correct answers among resolved grades.
- (E): reference-tool call nodes that are ancestors of the final-answer node.
- (R): answer-ancestor reasoning nodes, excluding distractor-call context nodes.
- (A): all actual tool calls, including calls to distractors.
- Tool Step Share (TSS): per-problem (E/(E+R)), with zero when (E+R=0).
- Call Utilization Rate (CUR): per-problem (E/A), with zero when (A=0).
- Conditional abstention: among N-correct problems, the D no-call rate and the D no-call-and-
  correct rate; their difference is reported as TAR − SAR.

TSS and CUR are unweighted process metrics; accuracy is reported separately. Bootstrap intervals
resample problems within each reported group. Catalog accuracy changes use paired problem
resampling. Intervals reflect problem-sampling variability, not judge or DAG annotation
uncertainty.

## Output layout

```text
outputs/
  evaluations/<model>/<catalog>/<problem_id>.json
  grades/<model>/<catalog>/<problem_id>.json
  dags/<model>/<catalog>/<problem_id>.json
  metrics/{RESULTS.md,summary.csv,paired_accuracy_differences.csv,conditional_abstention.csv,per_problem.csv}
```

## DAG annotation and tool execution

The Hybrid DAG is generated from model trajectories; it is not a reference DAG. Each Thought is
one node, the final answer is a separate node, and omitted pair decisions default to NO. Edges
are transitively reduced. Distractor-call Thoughts remain as reasoning context nodes but are
excluded from the reasoning-step count used by TSS; distractor calls remain included in (A).
Review generated annotations for the intended research use.

The child-process tool runner applies resource limits but is not a complete operating-system
sandbox. Run tool code in an isolated environment and keep API keys in environment variables,
not in result files.

## Citation

The benchmark problem source is Omni-MATH-2. Please cite the dataset and its upstream work as
described on the [dataset repository](https://huggingface.co/datasets/CHJ0417/ToolMATH_Omni).
