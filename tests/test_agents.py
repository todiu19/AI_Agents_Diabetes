import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents import *

class Graph:
    def patient(self, pid):
        if pid != 1: raise KeyError(pid)
        return dict(SCHEMA["example"], Patient_ID=1)

class RAG:
    def __init__(self): self.questions=[]
    def answer(self, question, **kwargs):
        self.questions.append((question,kwargs))
        return {"answer":"Giải thích dựa trên nguồn thử nghiệm.","sources":[]}

def runner(rows):
    return [[.1,.2,.7] for _ in rows]

def test_combined_workflow_and_followup():
    rag=RAG()
    supervisor=SupervisorAgent(Graph(), RiskAgent(runner),rag)
    state=ConversationState()
    answer=supervisor.handle("Phân loại hồ sơ mẫu số 1 và giải thích kết quả",state,k=1,exact=True)
    assert state.prediction["predicted_class"]=="High"
    assert [t["agent"] for t in answer["trace"] if t["agent"]!="RoutingPolicy"]==["SupervisorAgent","PatientAgent","RiskAgent","SupervisorAgent","RAGAgent"]
    supervisor.handle("Kết quả này nghĩa là gì?",state)
    assert "High" in rag.questions[-1][0]
    assert rag.questions[0][1]["exact"]

def test_input_requires_confirmation():
    answer=SupervisorAgent(Graph(),RiskAgent(runner),RAG()).handle("Age=40; BMI=25",ConversationState())
    assert answer["open_form"] and answer["draft"]["Age"]==40
    assert answer["prediction"] is None

def test_input_checks():
    with pytest.raises(ValueError):InputAgent().validate({})
    with pytest.raises(ValueError):InputAgent().validate({"Age":float("nan")})
    with pytest.raises(ValueError):InputAgent().validate({"Blood_Pressure_Systolic":80,"Blood_Pressure_Diastolic":90})

def test_session_isolation_and_reset():
    first,second=ConversationState(),ConversationState()
    supervisor=SupervisorAgent(Graph(),RiskAgent(runner),RAG())
    supervisor.handle("Phân loại hồ sơ số 1",first)
    assert second.prediction is None
    supervisor.handle("Tra hồ sơ số 1",first)
    assert first.prediction is None

def test_missing_patient_and_followup():
    s=SupervisorAgent(Graph(),RiskAgent(runner),RAG())
    with pytest.raises(KeyError):s.handle("Hồ sơ số 2",ConversationState())
    assert "Chưa có kết quả" in s.handle("Kết quả này",ConversationState())["answer"]

def test_perturbation_batch():
    calls=[]
    def capture(rows):
        calls.append(rows)
        return [[.1,.2,.7]]+[[.1,.4,.5] for _ in rows[1:]]
    risk=RiskAgent(capture)
    result=risk.explain({"values":SCHEMA["example"],"predicted_class":"High"})
    assert result and abs(result[0]["score_change"]-.2)<1e-8
    assert len(calls[0])==1+len(result)
