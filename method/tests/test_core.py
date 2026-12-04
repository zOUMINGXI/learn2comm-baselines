import unittest
from learn2comm_core.program_extract import extract_construct_program
from learn2comm_core.teaching import teacher_view,select_structural_probes
from learn2comm_core.preferences import build_batch_preferences
from learn2comm_core.pairing import summarize_pairing

class CoreTests(unittest.TestCase):
    def test_extraction_preserves_helpers_and_referenced_globals(self):
        source="K=2\ndef helper(x): return x+K\ndef F(xs): return [helper(x) for x in xs]\nprint(F([1]))"
        result=extract_construct_program(source)
        scope={};exec(result["normalized_extracted_program"],scope)
        self.assertEqual(scope["f"]([3]),[5])
        self.assertNotIn("print(",result["normalized_extracted_program"])
    def test_extract_rejects_incomplete_program(self):
        self.assertEqual(extract_construct_program("def f(xs):\n  return [")["normalized_extracted_program"],"")
    def test_teacher_view_hides_learning_data(self):
        host=dict(source_id="s",source_knowledge=dict(g_code="g",h_code="h",public_examples=[]),
            student_F_code="F",private_training_actions=["SECRET"],
            probes=[dict(probe_id=str(i),input_x=[i],reference_g_x=[i],reference_F_x=i) for i in range(2)])
        obs=[dict(request_id=str(i),text="x",parsed_answer=None,correct=False,finish_reason="stop") for i in range(2)]
        view=teacher_view(host,obs)
        self.assertNotIn("private_training_actions",view)
        self.assertEqual((view["exact_g"],view["exact_h"]),("g","h"))
        self.assertEqual(len(view["receiver_probes"]),2)
    def test_probes_exclude_private_inputs(self):
        rows=[dict(input_x=[i],g_changes_input=True,reference_F_x=i,verification_index=i) for i in range(4)]
        probes,_=select_structural_probes(rows,[[0],[1]])
        self.assertEqual({p["input_x"][0] for p in probes},{2,3})
    def test_preferences_share_batch_credit_and_require_verified_support(self):
        f=dict(status="complete",parent_repeat_differences=0,all_actual_U2_endpoints_validated=True,coupled_reader=True,
            preference_pair_eligible=True,preference=dict(winner="teaching0",loser="teaching1"),
            primary=dict(parent=.4,theta2_teaching0=.6,theta2_teaching1=.5))
        req=[dict(request_id=s+c,source_id=s,candidate_id=c,prompt=s,
            private_learning_inputs_supplied=False,future_tasks_supplied=False)
            for s in ["a","b"] for c in ["teaching0","teaching1"]]
        resp=[dict(r,model_generated=True,text="<answer>"+r["candidate_id"]+"</answer>",finish_reason="stop") for r in req]
        pairs,audit=build_batch_preferences(f,req,resp,{"teaching0":[dict(source_id="a",task_correct=True,finish_reason="stop")]},["a","b"],3)
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0]["independent_utility_observation"],3)
        self.assertEqual(audit["excluded"]["no_verified_preferred_receiver_program"],1)
        f["preference_pair_eligible"]=False
        self.assertEqual(build_batch_preferences(f,req,resp,{},["a","b"],3)[0],[])
    def test_cross_pair_interaction_and_missing_cells(self):
        rows=[dict(source_id="s",task_type="construct",sender=s,reader=r,task_correct=ok)
              for s,r,ok in [("s0",0,False),("s2",0,False),("s0",2,False),("s2",2,True)]]
        self.assertEqual(summarize_pairing(rows)["summary"]["construct"]["mean_interaction_pp"],100)
        with self.assertRaises(ValueError):summarize_pairing(rows[:-1])
if __name__=="__main__":unittest.main()
