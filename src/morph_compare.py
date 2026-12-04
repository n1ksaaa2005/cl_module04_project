PYMORPHY_TO_UPOS={
    "NOUN":"NOUN","ADJF":"ADJ","ADJS":"ADJ","COMP":"ADJ",
    "VERB":"VERB","INFN":"VERB","PRTF":"VERB","PRTS":"VERB","GRND":"VERB",
    "NUMR":"NUM","ADVB":"ADV","NPRO":"PRON","PRED":"ADV",
    "PREP":"ADP","CONJ":"CCONJ","PRCL":"PART","INTJ":"INTJ"
}
MYSTEM_TO_UPOS={
    "S":"NOUN","A":"ADJ","V":"VERB","ADV":"ADV","SPRO":"PRON","APRO":"DET",
    "ADVPRO":"ADV","NUM":"NUM","ANUM":"ADJ","PR":"ADP","CONJ":"CCONJ",
    "PART":"PART","INTJ":"INTJ"
}

def norm(s):
    return (s or "").strip().casefold().replace("ё","е")

def pymorphy_analysis(morph,target):
    ps=morph.parse(target); p=ps[0]
    return {"lemma":p.normal_form,"upos":PYMORPHY_TO_UPOS.get(p.tag.POS,"X"),"raw":str(p.tag),
            "confidence":float(p.score),
            "alternatives":" || ".join(f"{x.normal_form}:{x.tag}:{x.score:.3f}" for x in ps[:5])}

def spacy_analysis(nlp,sentence,target):
    doc=nlp(sentence)
    candidates=[t for t in doc if norm(t.text)==norm(target)]
    if not candidates:
        return {"lemma":"","upos":"X","raw":"TARGET_NOT_ALIGNED","confidence":"","alternatives":""}
    t=candidates[0]
    return {"lemma":t.lemma_,"upos":t.pos_ or "X","raw":str(t.morph),"confidence":"","alternatives":""}

def mystem_analysis(mystem,sentence,target):
    items=mystem.analyze(sentence)
    candidates=[x for x in items if norm(x.get("text",""))==norm(target) and x.get("analysis")]
    if not candidates:
        return {"lemma":"","upos":"X","raw":"TARGET_NOT_ALIGNED","confidence":"","alternatives":""}
    item=candidates[0]; a=item["analysis"][0]; gr=a.get("gr","")
    pos=gr.split(",",1)[0].split("=",1)[0]
    return {"lemma":a.get("lex",""),"upos":MYSTEM_TO_UPOS.get(pos,"X"),"raw":gr,"confidence":"",
            "alternatives":" || ".join(f"{x.get('lex','')}:{x.get('gr','')}" for x in item.get("analysis",[])[:5])}

def prediction_rows(rows,morph,nlp,mystem):
    out=[]
    for r in rows:
        for tool,fn in [
            ("pymorphy3",lambda r=r: pymorphy_analysis(morph,r["target"])),
            ("spacy",lambda r=r: spacy_analysis(nlp,r["sentence"],r["target"])),
            ("mystem",lambda r=r: mystem_analysis(mystem,r["sentence"],r["target"]))
        ]:
            try:
                a=fn(); err=""
            except Exception as e:
                a={"lemma":"","upos":"X","raw":"","confidence":"","alternatives":""}
                err=f"{type(e).__name__}: {e}"
            out.append({
                "case_id":r["case_id"],"case_type":r["case_type"],"sentence":r["sentence"],"target":r["target"],
                "tool":tool,"pred_lemma":a["lemma"],"pred_upos":a["upos"],"raw_features":a["raw"],
                "confidence":a["confidence"],"alternatives":a["alternatives"],"tool_error":err
            })
    return out

def evaluate(gold_rows,pred_rows,allowed_tools=None):
    gold_ids=[r["case_id"] for r in gold_rows]
    if len(gold_ids)!=len(set(gold_ids)):
        raise ValueError("Duplicate gold case_id")
    valid_upos={"ADJ","ADP","ADV","AUX","CCONJ","DET","INTJ","NOUN","NUM","PART","PRON","PROPN","PUNCT","SCONJ","SYM","VERB","X"}
    for g in gold_rows:
        if g["gold_status"].strip().upper() not in {"FIXED","NEEDS_REVIEW"}:
            raise ValueError("Invalid gold_status")
        if g["gold_status"].strip().upper()=="FIXED" and (not g["gold_lemma"].strip() or g["gold_upos"].strip().upper() not in valid_upos):
            raise ValueError("Invalid fixed gold lemma/UPOS")
    if allowed_tools is not None and {r["tool"] for r in pred_rows}!=set(allowed_tools):
        raise ValueError("Unexpected prediction tool")
    keys=[(r["case_id"],r["tool"]) for r in pred_rows]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate case_id/tool prediction")
    expected={r["case_id"] for r in gold_rows}
    observed={r["case_id"] for r in pred_rows}
    if observed!=expected:
        raise ValueError("Prediction case_id set differs from gold")
    tools={r["tool"] for r in pred_rows}
    if any({r["tool"] for r in pred_rows if r["case_id"]==case_id} != tools for case_id in expected):
        raise ValueError("Incomplete case_id/tool prediction matrix")
    gold={r["case_id"]:r for r in gold_rows if r["gold_status"].strip().upper()=="FIXED"}
    details=[]
    for p in pred_rows:
        g=gold.get(p["case_id"])
        if not g: continue
        valid_result=not p["tool_error"] and p["raw_features"]!="TARGET_NOT_ALIGNED"
        lemma_ok=valid_result and norm(p["pred_lemma"])==norm(g["gold_lemma"])
        pos_ok=valid_result and p["pred_upos"].strip().upper()==g["gold_upos"].strip().upper()
        if p["tool_error"]: err="TOOL_FAILURE"
        elif p["raw_features"]=="TARGET_NOT_ALIGNED": err="TOKENIZATION_ALIGNMENT"
        elif not lemma_ok and not pos_ok: err="LEMMA_AND_POS"
        elif not lemma_ok: err="LEMMA_ERROR"
        elif not pos_ok: err="POS_ERROR"
        else: err="OK"
        details.append({**p,"gold_lemma":g["gold_lemma"],"gold_upos":g["gold_upos"],
                        "lemma_ok":lemma_ok,"pos_ok":pos_ok,"joint_ok":lemma_ok and pos_ok,
                        "error_type":err})
    summary=[]
    for tool in sorted(set(x["tool"] for x in details)):
        xs=[x for x in details if x["tool"]==tool]; n=len(xs)
        summary.append({
            "tool":tool,"n_fixed":n,
            "lemma_accuracy":sum(x["lemma_ok"] for x in xs)/n if n else "",
            "upos_accuracy":sum(x["pos_ok"] for x in xs)/n if n else "",
            "joint_accuracy":sum(x["joint_ok"] for x in xs)/n if n else "",
            "tool_failures":sum(bool(x["tool_error"]) for x in xs),
            "alignment_failures":sum(x["raw_features"]=="TARGET_NOT_ALIGNED" for x in xs)
        })
    return details,summary
