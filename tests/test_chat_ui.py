import sys,json
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from streamlit.testing.v1 import AppTest
from agents import RAGAgent, SCHEMA

def fake_answer(self,question,**kwargs):
    assert kwargs.get('personal_context')
    return {'answer':'Diễn giải thử nghiệm trên hồ sơ đã xác nhận.', 'sources':[{'source_id':'TEST','title':'Nguồn kiểm thử UI','text':'Nội dung nguồn được mô phỏng cho kiểm thử giao diện.','url':'https://example.org'}]}
def test_chat_form_prediction_sources_and_followups():
    with patch.object(RAGAgent,'answer',fake_answer):
        at=AppTest.from_file(str(root/'app.py')).run(timeout=30)
        assert not at.exception,at.exception
        at.chat_input[0].set_value('đánh giá nguy cơ mắc bệnh của tôi').run(timeout=30)
        assert not at.exception,at.exception
        assert len(at.number_input)==11 # Patient_ID + 10 measurements
        assert len(at.session_state.messages)==2 and at.session_state.context.prediction is None
        assert at.session_state.messages[-1]['result']['routing'][0]['action']=='open_form'
        assert any(e.label=='RL đã chọn hành động nào?' for e in at.expander)
        # Missing confirmation leaves form open and runs no model.
        next(b for b in at.button if b.label=='Gửi hồ sơ và đánh giá').click().run(timeout=30)
        assert at.session_state.context.prediction is None and at.warning
        at.checkbox(key='known_Age').check()
        at.number_input(key='value_Age').set_value(42.0)
        at.checkbox(key='known_BMI').check()
        at.number_input(key='value_BMI').set_value(32.0)
        at.checkbox(key='profile_acknowledged').check()
        next(b for b in at.button if b.label=='Gửi hồ sơ và đánh giá').click().run(timeout=120)
        assert not at.exception,at.exception
        assert not at.session_state.form_open
        assert at.session_state.context.values['Age']==42
        assert at.session_state.context.prediction['model']=='A03 PyTorch MLP'
        assert [d['action'] for d in at.session_state.messages[-1]['result']['routing']]==['predict','rag']
        assert any(e.label.startswith('[1] Nguồn kiểm thử UI') for e in at.expander)
        at.chat_input[0].set_value('Chỉ số nào ảnh hưởng nhiều nhất?').run(timeout=120)
        assert not at.exception,at.exception
        assert at.session_state.messages[-1]['result']['sensitivity']
        assert [d['action'] for d in at.session_state.messages[-1]['result']['routing']]==['explain','rag']
        at.chat_input[0].set_value('Chỉ số nào làm tăng nguy cơ cao?').run(timeout=120)
        assert not at.exception,at.exception
        assert {r['target_class'] for r in at.session_state.messages[-1]['result']['sensitivity']}=={'High'}
        assert at.session_state.messages[-1]['result']['profile_snapshot']['Age']==42
        # Updating form preloads confirmed values but doesn't count unfilled fields as known.
        next(b for b in at.button if b.label=='Cập nhật chỉ số').click().run(timeout=30)
        assert not at.exception,at.exception
        assert at.number_input(key='value_Age').value==42
        assert not at.checkbox(key='known_HbA1c').value
        next(b for b in at.button if b.label=='＋ Cuộc trò chuyện mới').click().run(timeout=30)
        assert not at.exception and not at.session_state.context.values and not at.session_state.messages
