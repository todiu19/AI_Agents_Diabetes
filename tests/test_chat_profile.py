"""Conversation regressions: personal data, target class and session isolation."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents import ConversationState, SupervisorAgent, RiskAgent, SCHEMA

class Graph:
    def patient(self, pid):
        return dict(SCHEMA['example'])

class RAG:
    def __init__(self): self.calls=[]
    def answer(self, question, **kwargs):
        self.calls.append((question,kwargs))
        return {'answer':'Diễn giải thử nghiệm có nguồn.', 'sources':[]}

def runner(rows):
    # A change raises Moderate but lowers High: these need distinct rankings.
    return [[.1, .6 + float(row['BMI'] or 0)/1000, .3 - float(row['BMI'] or 0)/1000] for row in rows]

def test_open_form_without_any_graph_access():
    class Unavailable:
        def __getattr__(self,name): raise AssertionError('Form must not connect to Neo4j')
    state=ConversationState()
    out=SupervisorAgent(Unavailable(),RiskAgent(runner),RAG()).handle('đánh giá nguy cơ mắc bệnh của tôi',state)
    assert out['open_form'] and state.prediction is None

def test_confirmed_profile_is_passed_to_followup_without_changing_values():
    state=ConversationState();rag=RAG();agent=SupervisorAgent(Graph(),RiskAgent(runner),rag)
    values=dict(SCHEMA['example'],Age=41,BMI=34)
    agent.handle('Gửi hồ sơ',state,confirmed_values=values)
    answer=agent.handle('HbA1c của tôi có ý nghĩa gì?',state)
    context=rag.calls[-1][1]['personal_context']
    assert context['confirmed_profile']['Age']==41
    assert context['confirmed_profile']['BMI']==34
    assert context['prediction']['predicted_class']=='Moderate'
    assert '41' not in rag.calls[-1][0]  # Personal numbers are separate from the retrieval question.
    assert state.values==values

def test_high_question_measures_high_even_when_prediction_is_moderate():
    state=ConversationState();rag=RAG();agent=SupervisorAgent(Graph(),RiskAgent(runner),rag)
    agent.handle('Gửi',state,confirmed_values=dict(SCHEMA['example'],BMI=40))
    normal=agent.handle('Chỉ số nào ảnh hưởng nhiều nhất?',state)
    high=agent.handle('Chỉ số nào làm tăng nguy cơ cao?',state)
    assert {r['target_class'] for r in normal['sensitivity']}=={'Moderate'}
    assert {r['target_class'] for r in high['sensitivity']}=={'High'}
    bmi=next(r for r in high['sensitivity'] if r['field']=='BMI')
    assert bmi['score_change']<0
    assert 'chưa thấy biến' in high['answer']

def test_new_profile_replaces_personal_context_and_other_session_stays_empty():
    state=ConversationState();other=ConversationState();rag=RAG();agent=SupervisorAgent(Graph(),RiskAgent(runner),rag)
    agent.handle('Gửi',state,confirmed_values={'Age':50})
    agent.handle('Gửi',state,confirmed_values={'BMI':25})
    assert state.values['Age'] is None and state.values['BMI']==25
    assert not other.values and other.prediction is None
    agent.handle('Kết quả này',state)
    assert rag.calls[-1][1]['personal_context']['confirmed_profile']['Age'] is None

def test_rag_failure_keeps_computed_prediction():
    class Broken:
        def answer(self,*a,**kw): raise RuntimeError('Neo4j unavailable')
    state=ConversationState()
    out=SupervisorAgent(Graph(),RiskAgent(runner),Broken()).handle('Gửi',state,confirmed_values={'Age':35})
    assert out['prediction'] and state.prediction
    assert 'Chưa lấy được' in out['answer'] and not out['sources']

def test_llm_payload_has_profile_but_search_uses_only_question():
    from runtime import KG_RAG_ROOT
    sys.path.insert(0,str(KG_RAG_ROOT))
    from assistant import KnowledgeAssistant
    class KB:
        def active(self):return {'revision':'test'}
    class Retriever:
        def search(self,question,*args,**kwargs):
            assert question=='HbA1c của tôi là gì?'
            return [{'id':'c1','source_id':'s1','text':'HbA1c test information','title':'Test','url':'https://example.org'}]
    context={'confirmed_profile':{'Age':41,'HbA1c':6.5}}
    def chat(url,request):
        payload=json.loads(request['messages'][1]['content'])
        assert payload['personal_context']==context
        assert 'personal_context' in request['messages'][0]['content']
        return json.dumps({'claims':[{'text':'Diễn giải từ bằng chứng.','citations':['S1']}],'insufficient_evidence':False})
    with patch('assistant._ollama_chat',chat):
        out=KnowledgeAssistant(Retriever(),KB()).answer('HbA1c của tôi là gì?',mode='vector',personal_context=context)
    assert out['answer']=='Diễn giải từ bằng chứng.' and out['sources'][0]['source_id']=='s1'
