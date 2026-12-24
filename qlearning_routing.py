"""Offline tabular Q-learning policy used by the live Supervisor.

The MDP rewards completing a requested workflow, not health outcomes.
Import/loading never trains or modifies A03, Neo4j, or user profiles.
"""
# Chính sách điều phối Q-learning dạng bảng được huấn luyện offline trên MDP mô phỏng workflow.
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
POLICY_PATH = ROOT / 'policy/routing_q.json'
# 11 trạng thái quan sát của bộ điều phối và 5 hành động công cụ tương ứng.
STATES = ['knowledge_question', 'risk_request', 'needs_prediction', 'patient_lookup',
          'patient_classify', 'sample_ready', 'confirmed_input', 'influence_ready',
          'followup_ready', 'prediction_ready', 'explanation_ready']
ACTIONS = ['open_form', 'lookup', 'predict', 'rag', 'explain']
ACTION_LABELS = {'open_form': 'Mở form', 'lookup': 'Tra hồ sơ', 'predict': 'Phân loại A03',
                 'rag': 'Truy xuất KG & RAG', 'explain': 'Giải thích kết quả/model'}
# Prerequisite masks are independent of learned preference. At least two actions
# remain eligible in every state, so the mask does not determine the chosen tool.
# Mặt nạ điều kiện tiên quyết: lọc các hành động hợp lệ ở mỗi state (luôn còn >= 2 lựa chọn để Q-table quyết định).
def allowed_actions(state):
    if state not in STATES:raise ValueError('Unknown routing state: ' + str(state))
    valid = ['open_form', 'rag']
    if state in ('patient_lookup', 'patient_classify'):valid.append('lookup')
    if state in ('sample_ready', 'confirmed_input'):valid.append('predict')
    if state in ('influence_ready', 'followup_ready', 'prediction_ready'):valid.append('explain')
    return [a for a in ACTIONS if a in valid]

# Desired task outcomes define the simulator reward/transition. This mapping is
# used only for training/evaluation; Supervisor executes the action from Q(s,a).
# Bảng chuyển tiếp & hành động đích chỉ dùng khi train/đánh giá trong simulator mô phỏng.
GOALS = {
    'knowledge_question': ('rag', None), 'risk_request': ('open_form', None),
    'needs_prediction': ('open_form', None), 'patient_lookup': ('lookup', None),
    'patient_classify': ('lookup', 'sample_ready'), 'sample_ready': ('predict', 'prediction_ready'),
    'confirmed_input': ('predict', 'prediction_ready'),
    'influence_ready': ('explain', 'explanation_ready'),
    'followup_ready': ('explain', 'explanation_ready'),
    'prediction_ready': ('rag', None), 'explanation_ready': ('rag', None),
}


# Một bước mô phỏng MDP: trả về (trạng_thái_tiếp, reward, đã_kết_thúc).
def environment_step(state, action):
    wanted, next_state = GOALS[state]
    if action not in allowed_actions(state):return None, -5.0, True
    if action != wanted:return None, -1.05, True
    return next_state, (2.95 if next_state is None else .45), next_state is None


# Huấn luyện Q-table bằng Q-learning (alpha=0.15, gamma=0.9, epsilon giảm dần theo episode).
def train(seed=42, episodes=6000):
    rng = np.random.default_rng(seed)
    q = np.zeros((len(STATES), len(ACTIONS)), dtype=float)
    returns = []
    for episode in range(episodes):
        state = str(rng.choice(STATES))
        epsilon = max(.05, .8 * (.999 ** episode))
        total = 0.0
        for _ in range(5):
            valid = allowed_actions(state)
            if rng.random() < epsilon:
                action = str(rng.choice(valid))
            else:
                action = max(valid, key=lambda a: q[STATES.index(state), ACTIONS.index(a)])
            next_state, reward, done = environment_step(state, action)
            si, ai = STATES.index(state), ACTIONS.index(action)
            future = 0.0 if done else max(q[STATES.index(next_state), ACTIONS.index(a)] for a in allowed_actions(next_state))
            q[si, ai] += .15 * (reward + .9 * future - q[si, ai])
            total += reward
            if done:break
            state = next_state
        returns.append(total)
    result = {'format': 'workflow-q-v1', 'seed': seed, 'episodes': episodes,
              'alpha': .15, 'gamma': .9, 'epsilon_training': 'max(0.05, 0.8 * 0.999**episode)',
              'states': STATES, 'actions': ACTIONS, 'q': q.tolist(),
              'reward': {'successful_terminal': 2.95, 'successful_step': .45,
                         'wrong_task': -1.05, 'prerequisite_violation': -5.0},
              'training_mean_return_last_100': float(np.mean(returns[-100:])),
              'scope': 'Offline synthetic multi-step workflow MDP; not patient outcomes, not a learned medical policy.',
              'deployment': 'Supervisor selects greedy eligible action from this Q-table; no online exploration or learning.'}
    result.update(evaluate(result))
    return result


# Đánh giá greedy policy trên toàn bộ 11 trạng thái khởi đầu của simulator.
def evaluate(artifact):
    q = np.asarray(artifact['q'], dtype=float)
    outcomes = []
    for initial in STATES:
        state, actions, completed = initial, [], False
        for _ in range(5):
            action = max(allowed_actions(state), key=lambda a: q[STATES.index(state), ACTIONS.index(a)])
            actions.append(action)
            next_state, reward, done = environment_step(state, action)
            if done:
                completed = reward > 0
                break
            state = next_state
        outcomes.append({'initial_state': initial, 'actions': actions, 'completed_simulator_goal': completed})
    correct = sum(o['completed_simulator_goal'] for o in outcomes)
    return {'completed_simulator_states': correct, 'total_simulator_states': len(STATES),
            'greedy_simulator_rollouts': outcomes}


# Lớp nạp Q-table đã học từ JSON và chọn hành động greedy argmax khi chạy trên web.
class RoutingPolicy:
    def __init__(self, path=None, artifact=None):
        if artifact is None:
            path = Path(path) if path else POLICY_PATH
            raw = path.read_bytes()  # Báo lỗi rõ nếu thiếu file policy; không âm thầm quay về luật cứng.
            artifact = json.loads(raw)
            self.digest = hashlib.sha256(raw).hexdigest()
        else:
            self.digest = hashlib.sha256(json.dumps(artifact,sort_keys=True).encode()).hexdigest()
        if artifact.get('format') != 'workflow-q-v1' or artifact.get('states') != STATES or artifact.get('actions') != ACTIONS:
            raise ValueError('Policy Q-learning không khớp schema điều phối')
        self.q = np.asarray(artifact['q'], dtype=float)
        if self.q.shape != (len(STATES),len(ACTIONS)) or not np.isfinite(self.q).all():
            raise ValueError('Q-table sai kích thước hoặc chứa NaN/Infinity')
        self.artifact = artifact

    # Chọn hành động có Q(state, a) cao nhất trong tập allowed_actions(state); không thăm dò ngẫu nhiên.
    def choose(self, state):
        eligible = allowed_actions(state)
        values = {a: float(self.q[STATES.index(state), ACTIONS.index(a)]) for a in eligible}
        ranked = sorted(eligible, key=lambda a: values[a], reverse=True)
        return {'policy': 'Q-learning', 'state': state, 'action': ranked[0],
                'action_label': ACTION_LABELS[ranked[0]], 'eligible_actions': eligible,
                'masked_actions': [a for a in ACTIONS if a not in eligible],
                'q_values': values, 'q_selected': values[ranked[0]],
                'q_margin': values[ranked[0]]-values[ranked[1]],
                'policy_sha256': self.digest, 'exploration': False}


# Huấn luyện 5 seed và lưu Q-table mặc định (seed 42) cùng báo cáo đánh giá.
def save_default():
    results = [train(seed) for seed in (42,11,22,33,44)]
    if any(r['completed_simulator_states'] != len(STATES) for r in results):
        raise RuntimeError('Policy chưa hoàn thành tất cả kịch bản mô phỏng')
    POLICY_PATH.parent.mkdir(exist_ok=True)
    POLICY_PATH.write_text(json.dumps(results[0],ensure_ascii=False,indent=2))
    (ROOT/'evaluation/qlearning_training.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true',help='Train only the routing Q-table in the offline simulator')
    args = parser.parse_args()
    if args.train:
        print([(r['seed'],r['completed_simulator_states']) for r in save_default()])
    else:
        print(json.dumps(evaluate(RoutingPolicy().artifact),ensure_ascii=False,indent=2))
