"""Matched-source effects adapted from summarize_cross_pairs."""
from collections import defaultdict

def summarize_pairing(rows):
    groups=defaultdict(list)
    for row in rows:
        if type(row["task_correct"]) is not bool:raise ValueError("Scored Boolean required")
        groups[(row["source_id"],row["task_type"],row["sender"],row["reader"])].append(int(row["task_correct"]))
    required=[("s0",0),("s2",0),("s0",2),("s2",2)]
    cases=sorted({(sid,kind) for sid,kind,_,_ in groups});effects=[]
    for sid,kind in cases:
        cells=[groups.get((sid,kind,sender,reader),[]) for sender,reader in required]
        if not cells[0] or len({len(cell) for cell in cells}) != 1:
            raise ValueError("Missing or unequal crossed cells")
        old,send,read,new=[sum(cell)/len(cell) for cell in cells]
        record=dict(source_id=sid,task_type=kind,original_pair=old,adapted_pair=new,
            pair_gain=new-old,no_new_reader_gain=send-old,reader_only_gain=read-old,
            interaction=new-send-read+old,responses_per_cell=len(cells[0]))
        for sender,field in [("s2_canonical","canonical_delta"),("s2_plain","prose_delta")]:
            cell=groups.get((sid,kind,sender,2))
            if cell:
                if len(cell)!=len(cells[0]):raise ValueError("Unequal rewrite sample count")
                record[field]=sum(cell)/len(cell)-new
        effects.append(record)
    summary={}
    for kind in sorted({x["task_type"] for x in effects}):
        subset=[x for x in effects if x["task_type"]==kind]
        summary[kind]=dict(sources=len(subset),
            mean_pair_gain_pp=100*sum(x["pair_gain"] for x in subset)/len(subset),
            mean_interaction_pp=100*sum(x["interaction"] for x in subset)/len(subset))
    return dict(effects=effects,summary=summary,
        interpretation="Descriptive matched-source effects;interaction indicates compatibility,not proof of a novel language. Prose rewrites are exploratory;canonicalization covers parseable AST only.")
