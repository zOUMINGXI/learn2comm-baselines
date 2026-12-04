"""Synthetic CPU example;no training and no research scores."""
import json
from .teaching import teacher_view,teacher_prompt
from .preferences import build_batch_preferences

def main():
    probes=[dict(probe_id="demo::"+str(i),input_x=x,reference_g_x=list(reversed(x)),reference_F_x=sum(x))
            for i,x in enumerate([[1,2],[3,4]])]
    host=dict(source_id="demo",source_knowledge=dict(g_code="def f(xs): return xs[::-1]",
        h_code="def f(xs): return sum(xs)",public_examples=[]),student_F_code="def f(xs): return sum(xs)",
        probes=probes,private_training_actions=[{"private":"not serialized"}])
    obs=[dict(request_id=p["probe_id"],text="<answer>0</answer>",parsed_answer=0,
        correct=False,finish_reason="stop") for p in probes]
    view=teacher_view(host,obs)
    req=[dict(request_id="demo::"+c,source_id="demo",candidate_id=c,prompt=teacher_prompt(view),
        private_learning_inputs_supplied=False,future_tasks_supplied=False) for c in ["teaching0","teaching1"]]
    resp=[dict(r,model_generated=True,text="<answer>"+c+"</answer>",finish_reason="stop")
          for r,c in zip(req,["Reverse first,then apply h.","Apply h directly."])]
    feedback=dict(status="complete",parent_repeat_differences=0,
        all_actual_U2_endpoints_validated=True,coupled_reader=True,preference_pair_eligible=True,
        preference=dict(winner="teaching0",loser="teaching1"),
        primary=dict(parent=.4,theta2_teaching0=.6,theta2_teaching1=.5))
    pairs,audit=build_batch_preferences(feedback,req,resp,
        {"teaching0":[dict(source_id="demo",task_correct=True,finish_reason="stop")]},["demo"],0)
    print(json.dumps(dict(synthetic_fixture=True,not_research_results=True,
        teacher_visible_fields=list(view),pairs=pairs,audit=audit),indent=2))
if __name__=="__main__":main()
