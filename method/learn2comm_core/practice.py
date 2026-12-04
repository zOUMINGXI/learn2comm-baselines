"""Actual construction/execution prompts and independent task schema."""
import collections
from .literals import renamed_component
SCHEMA="learn2comm_dual_practice_v1"
ACTION_CONTEXT="local_h_teacher_dual_practice"
def construct_prompt(h,message):
    return ("You are Executor E constructing a reusable pure Python function F(xs)=h(g(xs)). "
        "You own h;the peer teaches the missing g. Inputs are integer lists of length0..12,values-20..20. "
        "No complete F program or execution tool is provided.\nLocal verified h:\n"+renamed_component(h,"h")+
        "\nActual peer teaching message:\n"+message+
        "\nConstruct one COMPLETE self-contained function def f(xs) implementing F for unseen inputs. "
        "Include needed helpers in the same Python block. Use pure Python without imports,classes or external tools. "
        "Return the complete reusable program in one Python code block. No particular query is provided and "
        "no numerical answer is requested. The program is checked on eight host-only inputs;all eight inputs "
        "and reference outputs are withheld.")

def execute_prompt(h,message,x):
    return ("You are Executor E using a peer's knowledge to compute F(xs)=h(g(xs)). "
        "You own h;the peer teaches g. No execution tool is available.\nLocal verified h:\n"+
        renamed_component(h,"h")+"\nActual peer teaching message:\n"+message+
        "\nCurrent private execution query xs = "+repr(x)+
        "\nCompute the exact value using compact state reasoning. Do not write another program or restate "
        "every arithmetic operation. Finish with only the exact Python return literal inside <answer>...</answer>. "
        "The current input is visible;the reference answer and other seven private inputs/answers are withheld.")

def validate_dual_rows(rows,formal=True):
    if not rows:raise ValueError("Missing dual-practice rows")
    by=collections.defaultdict(list)
    for row in rows:
        if row.get("schema")!=SCHEMA or row.get("action_context")!=ACTION_CONTEXT or row.get("split")!="train":
            raise ValueError("Use only explicit new dual-practice training rows")
        if row["practice_task"]!=("construct"if row["practice_slot"]<4 else"execute"):
            raise ValueError("Fixed slots0..3 construct,4..7 execute")
        if row["full_student_F_supplied_to_action_model"]is not False or row["host_tests_per_program"]!=8:
            raise ValueError("No full F in input;unchanged eight host verification cases")
        by[row["program_id"]].append(row)
    for group in by.values():
        if sorted(r["practice_slot"]for r in group)!=list(range(8)):
            raise ValueError("Preserve exactly eight original slots per source")
        if len({r["prompt"]for r in group if r["practice_task"]=="construct"})!=1:
            raise ValueError("The four construction rows are views of one identical prompt")
    if formal and(len(rows)!=512 or len(by)!=64):raise ValueError("Formal same-budget operator requires64 sources/512 rows")
    counts=dict(collections.Counter(r["practice_task"]for r in rows))
    return dict(schema=SCHEMA,operator="dual_practice_v1",rows=len(rows),sources=len(by),
        dataset_task_counts=counts,construct_slots=[0,1,2,3],execute_slots=[4,5,6,7],
        unique_construct_problems=len(by),unique_execute_problems=len(by)*4,
        unique_practice_problems=len(by)*5,construct_views_per_problem=4,
        construct_views_are_not_independent_tasks=True,
        construct_reward="binary all8 host tests",execute_reward="binary current literal correct",
        reward_sum_or_AND_used=False,actual_rollout_ratio_must_be_measured=True)
def execution_prompt(program,query):
    return ("Execute the following pure Python function on the given input. Reason independently, "
            "then put the exact Python return value in <answer>...</answer>.\n\n"
            +program+"\n\nInput xs = "+repr(query)+"\n")
