"""Check linked assignment paths and frozen artifacts without connecting to services."""
# Kiểm tra đường dẫn liên kết sang A03/KG_RAG, hash artifact và policy Q-learning mà không cần bật Neo4j/Ollama.
import hashlib
import inspect
import json
from runtime import ROOT, A03_ROOT, KG_RAG_ROOT, MODELS, require_file, external_module, load_schema


# Đối chiếu SHA256 4 file A03, kiểm tra interface personal_context của assistant.py và xác minh RoutingPolicy.
def check_links():
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
    for name in ['risk_mlp.pt', 'metadata.json', 'preprocessor.joblib', 'preprocessor_state.json']:
        path = require_file(MODELS / name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['frozen_model_checksums'][name]:
            raise RuntimeError('Artifact không trùng A03 đã chốt: ' + str(path))
    require_file(A03_ROOT / 'risk_support.py')
    schema = load_schema()
    for name in ('config', 'graph_store', 'embedding', 'retrieval', 'assistant'):
        external_module(name, KG_RAG_ROOT)
    from assistant import KnowledgeAssistant
    if 'personal_context' not in inspect.signature(KnowledgeAssistant.answer).parameters:
        raise RuntimeError('Ghép bản vá KG_RAG_Neo4j/assistant.py trước khi dùng chat theo hồ sơ.')
    from qlearning_routing import RoutingPolicy, evaluate
    policy = RoutingPolicy()
    return {'routing_policy': {'kind':'Q-learning', 'sha256':policy.digest, 'trained_in':'offline workflow MDP', 'simulator_states_completed':evaluate(policy.artifact)['completed_simulator_states']}, 'project': str(ROOT), 'A03': str(A03_ROOT), 'KG_RAG': str(KG_RAG_ROOT),
            'features': len(schema['features']), 'classes': schema['classes'],
            'checkpoint': str(MODELS / 'risk_mlp.pt'), 'model_checksum': 'unchanged',
            'local_model_copy': (ROOT / 'models').exists(), 'local_kg_copy': (ROOT / 'kg_rag').exists(),
            'services_connected': False, 'retrained': False, 'rebuilt_kb': False}

if __name__ == '__main__':
    print(json.dumps(check_links(), ensure_ascii=False, indent=2))
