"""Tests demonstrate that the learned policy controls actual tool dispatch."""
import copy
import hashlib
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents import SupervisorAgent, ConversationState, RiskAgent, SCHEMA
from qlearning_routing import RoutingPolicy, train, evaluate, allowed_actions, STATES, ACTIONS, POLICY_PATH

class Graph:
    def __init__(self): self.lookups=[]
    def patient(self,pid):
        self.lookups.append(pid)
        return dict(SCHEMA['example'])

class RAG:
    def __init__(self):self.calls=[]
    def answer(self,question,**kwargs):
        self.calls.append((question,kwargs))
        return {'answer':'Nguồn mô phỏng cho kiểm thử điều phối.','sources':[]}

class Runner:
    def __init__(self):self.calls=[]
    def __call__(self,rows):
        self.calls.append(rows)
        return [[.1,.2,.7] for _ in rows]

def actions(result):return [d['action'] for d in result['routing']]

def test_policy_is_learned_multistep_and_masks_leave_a_choice():
    artifact=train(seed=2026,episodes=6000)
    assert evaluate(artifact)['completed_simulator_states']==len(STATES)
    assert all(len(allowed_actions(s))>=2 for s in STATES)
    q=np.asarray(artifact['q'])
    # Bellman bootstrap for lookup -> predict -> rag; not a terminal lookup label.
    assert q[STATES.index('patient_classify'),ACTIONS.index('lookup')]>3.1
    assert q[STATES.index('patient_classify'),ACTIONS.index('lookup')]>q[STATES.index('patient_lookup'),ACTIONS.index('lookup')]

@pytest.mark.parametrize('question,sequence',[
    ('Bệnh tiểu đường là gì?',['rag']),
    ('Đánh giá nguy cơ mắc bệnh của tôi',['open_form']),
    ('Age=40; BMI=25',['open_form']),
    ('Tra hồ sơ mẫu số 1',['lookup']),
    ('Phân loại hồ sơ mẫu số 1',['lookup','predict','rag']),
    ('Kết quả này nghĩa là gì?',['open_form']),
    ('Chỉ số nào ảnh hưởng nhiều nhất?',['open_form']),
])
def test_actual_dispatch_sequences(question,sequence):
    runner=Runner();rag=RAG();graph=Graph()
    result=SupervisorAgent(graph,RiskAgent(runner),rag).handle(question,ConversationState())
    assert actions(result)==sequence
    assert bool(runner.calls)==('predict' in sequence)
    assert bool(rag.calls)==('rag' in sequence)
    assert bool(graph.lookups)==('lookup' in sequence)
    assert all(d['policy']=='Q-learning' and not d['exploration'] for d in result['routing'])

def test_confirmation_then_followup_and_high_explanation():
    runner=Runner();rag=RAG();state=ConversationState();supervisor=SupervisorAgent(Graph(),RiskAgent(runner),rag)
    out=supervisor.handle('Gửi hồ sơ',state,confirmed_values={'Age':42,'BMI':32})
    assert actions(out)==['predict','rag'] and state.values['Age']==42
    followup=supervisor.handle('Kết quả này nghĩa là gì?',state)
    assert actions(followup)==['explain','rag']
    high=supervisor.handle('Chỉ số nào làm tăng nguy cơ cao?',state)
    assert actions(high)==['explain','rag']
    assert all(row['target_class']=='High' for row in high['sensitivity'])
    assert rag.calls[-1][1]['personal_context']['confirmed_profile']['Age']==42


def test_changing_q_values_changes_the_executed_action():
    # Both open_form and predict are eligible for confirmed input. Raising Q for
    # open_form must actually open the form, not just change the displayed trace.
    artifact=copy.deepcopy(RoutingPolicy().artifact)
    artifact['q'][STATES.index('confirmed_input')][ACTIONS.index('open_form')]=100
    runner=Runner();rag=RAG()
    out=SupervisorAgent(Graph(),RiskAgent(runner),rag,RoutingPolicy(artifact=artifact)).handle(
        'Gửi hồ sơ',ConversationState(),confirmed_values={'Age':45})
    assert actions(out)==['open_form'] and out['open_form']
    assert out['draft']['Age']==45
    assert not runner.calls and not rag.calls


def test_policy_cannot_bypass_confirmation_even_if_it_requests_predict():
    class BadPolicy:
        def choose(self,state):return {'action':'predict'}
    runner=Runner()
    with pytest.raises(RuntimeError,match='chưa đủ điều kiện'):
        SupervisorAgent(Graph(),RiskAgent(runner),RAG(),BadPolicy()).handle('Age=40',ConversationState())
    assert not runner.calls


def test_live_routing_does_not_update_q_table_or_train():
    before=hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest()
    for _ in range(3):
        SupervisorAgent(Graph(),RiskAgent(Runner()),RAG()).handle('Bệnh tiểu đường là gì?',ConversationState())
    assert hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest()==before


def test_corrupt_or_missing_policy_does_not_silently_use_rules(tmp_path):
    with pytest.raises(FileNotFoundError):RoutingPolicy(tmp_path/'missing.json')
    artifact=copy.deepcopy(RoutingPolicy().artifact)
    artifact['q'][0][0]=float('nan')
    with pytest.raises(ValueError):RoutingPolicy(artifact=artifact)
