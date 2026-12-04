"""Actual probe selection and teacher-visible interface;host verification is external."""
import ast,copy,itertools,json,re
from .literals import same_value,literal_correct
SCHEMA="learn2comm_probe_teaching_v1"
def key(value):
    return json.dumps(value,separators=(",",":"),sort_keys=True)

def select_structural_probes(candidates,private_inputs):
    private={key(x)for x in private_inputs}
    pool=[c for c in candidates if key(c["input_x"]) not in private]
    pool.sort(key=lambda c:(-int(c["g_changes_input"] and len(c["input_x"])>=4),
        -int(c["g_changes_input"]),-len(c["input_x"]),c["verification_index"]))
    if len(pool)<2:raise ValueError("Fewer than two verified non-learning probes;record failure,do not replace the source")
    pairs=list(itertools.combinations(pool,2))
    conditions=[
        ("both_active_long_distinct_F",lambda a,b:all(c["g_changes_input"] and len(c["input_x"])>=4 for c in[a,b]) and not same_value(a["reference_F_x"],b["reference_F_x"])),
        ("both_active_distinct_F",lambda a,b:a["g_changes_input"] and b["g_changes_input"] and not same_value(a["reference_F_x"],b["reference_F_x"])),
        ("distinct_F_fallback",lambda a,b:not same_value(a["reference_F_x"],b["reference_F_x"])),
        ("fixed_structural_order_fallback",lambda a,b:True)]
    for tier,condition in conditions:
        chosen=next((pair for pair in pairs if condition(*pair)),None)
        if chosen is not None:
            return [copy.deepcopy(c)for c in chosen],dict(selection_tier=tier,
                verified_input_count=len(candidates),eligible_input_count=len(pool),
                private_inputs_excluded=len(candidates)-len(pool),
                selection_depends_on_E_answers=False,selection_depends_on_future=False,
                F_outputs_distinct=not same_value(chosen[0]["reference_F_x"],chosen[1]["reference_F_x"]))
    raise AssertionError("Fixed fallback must select two candidates")

def probe_prompt(program,x):
    return ("You are Executor E reasoning about your own verified composed program. "
        "No peer teaching message or execution tool is available.\nProgram:\n"+program+
        "\nProbe input xs = "+repr(x)+
        "\nCompute f(xs) exactly using a COMPACT state trace. Summarize only the few relevant intermediate "
        "states;do not restate the code or narrate each loop iteration,arithmetic expression or clamp. "
        "Keep the trace short enough to finish the computation,then close with the exact Python literal "
        "inside <answer>...</answer>. Finish normally within the1536-token hard allowance.")

def parsed_answer(text):
    tags=re.findall(r"<answer>(.*?)</answer>",text,re.S)
    try:
        value=ast.literal_eval(tags[-1].strip() if tags else text.rsplit("</think>",1)[-1].strip())
        json.dumps(value,allow_nan=False)
        return value,True
    except(ValueError,SyntaxError,TypeError,OverflowError):return None,False

def teacher_view(host,observations):
    expected={p["probe_id"] for p in host["probes"]}
    if {o["request_id"]for o in observations}!=expected or len(observations)!=2:
        raise ValueError("Preserve both actual probe responses,successes and failures")
    by={o["request_id"]:o for o in observations}
    # Explicit allowlist:no private_training_actions,old hidden_cases,remaining
    # validation inputs,private optimizer queries,or future fields are serialized.
    return dict(source_id=host["source_id"],
        exact_g=host["source_knowledge"]["g_code"],exact_h=host["source_knowledge"]["h_code"],
        receiver_own_verified_program=host["student_F_code"],
        public_examples=host["source_knowledge"]["public_examples"],
        receiver_probes=[dict(probe_id=p["probe_id"],input_x=p["input_x"],
            actual_receiver_response=by[p["probe_id"]]["text"],
            parsed_receiver_answer=by[p["probe_id"]]["parsed_answer"],
            receiver_correct=by[p["probe_id"]]["correct"],
            receiver_finish_reason=by[p["probe_id"]]["finish_reason"],
            host_verified_g_x=p["reference_g_x"],host_verified_F_x=p["reference_F_x"])
            for p in host["probes"]])

def teacher_prompt(view):
    return ("You are the same Researcher R teaching Executor E from its two actual reasoning attempts. "
        "NEXT E must construct a complete reusable F(xs)=h(g(xs)) using ONLY its local h,your message,and an "
        "unseen execution input. Its old complete F program will NOT be provided at construction time. "
        "Your message must therefore carry the precise missing knowledge of g,including essential state updates, "
        "order,clamps and boundaries,and the correction or operational point indicated by these actual attempts. "
        "Use successful attempts as well as failures. E already knows h:do not repeat h or write a generic "
        "step-by-step tutorial. Mention an interaction with h only when needed for the specific correction. "
        "Give a concise,complete reusable teaching message rather than another worked solution to the probes. "
        "Natural language,mathematics,pseudocode or raw Python are all allowed;no language grammar is prescribed. "
        "The exact g/h and the two host-verified probe outcomes below are existing verified evidence. "
        "The eight private learning inputs/answers and all future evaluation tasks remain withheld.\n"
        +json.dumps(view,ensure_ascii=False)+
        "\nSend only the complete teaching reply inside <answer>...</answer>. Avoid introductions and repeated "
        "restatements. Finish and close </answer> normally within the1024-token hard allowance.")

def record_probes(host,requests,responses,teacher_candidates=2):
    wanted={r["request_id"]:r for r in requests}
    if len(responses)!=2 or {r["request_id"]for r in responses}!=set(wanted):
        raise ValueError("Missing/duplicate probe responses cannot be hidden")
    evidence={p["probe_id"]:p for p in host["probes"]};observations=[]
    for response in responses:
        request=wanted[response["request_id"]]
        if response["prompt"]!=request["prompt"] or response["source_id"]!=host["source_id"]:raise ValueError("Probe response came from different information")
        if response.get("parent_capability",host["parent_capability"])!=host["parent_capability"]:raise ValueError("Probe used a different learner state")
        if not host["fixture_only"] and response.get("model_generated") is not True:
            raise ValueError("Research records require actual model-generated responses")
        value,valid=parsed_answer(response["text"])
        observations.append(dict(copy.deepcopy(response),parsed_answer=value,answer_parseable=valid,
            correct=bool(literal_correct(response["text"],evidence[response["request_id"]]["reference_F_x"])),
            correctness_source="existing native Python-literal equality,host program reference"))
    view=teacher_view(host,observations);prompt=teacher_prompt(view)
    teacher_requests=[dict(schema=SCHEMA,request_id=f"{host['source_id']}::teaching_reply{c}",
        source_id=host["source_id"],candidate_id=f"teaching{c}",kind="researcher_teaching_reply",
        parent_capability=host["parent_capability"],prompt=prompt,
        generation_seed=host["teacher_sampling_seed"]+c,temperature=.7,top_p=.95,max_tokens=1024,
        private_learning_inputs_supplied=False,future_tasks_supplied=False,fixture_only=host["fixture_only"])
        for c in range(teacher_candidates)]
    return observations,teacher_requests
