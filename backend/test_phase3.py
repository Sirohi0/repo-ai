from app.embeddings.embedder import embed_text, embed_chunks
from app.embeddings.vector_store import store_chunks, search, list_repos

# Test 1 — embed a query
vec = embed_text('function that authenticates a user')
print(f'Query vector length: {len(vec)}')
print(f'First 5 values: {vec[:5]}')

# Test 2 — embed + store chunks
test_chunks = [
    {
        'chunk_id': 'test__authenticate__10',
        'text_for_embedding': 'function: authenticate',
        'content': 'def authenticate(user, password): pass',
        'name': 'authenticate',
        'type': 'function',
        'file': 'auth.py',
        'language': 'python',
        'start_line': 10,
        'end_line': 20,
        'docstring': 'Authenticates a user'
    },
    {
        'chunk_id': 'test__parse_request__30',
        'text_for_embedding': 'function: parse_request',
        'content': 'def parse_request(data): pass',
        'name': 'parse_request',
        'type': 'function',
        'file': 'utils.py',
        'language': 'python',
        'start_line': 30,
        'end_line': 40,
        'docstring': 'Parses HTTP request data'
    },
]

embedded = embed_chunks(test_chunks)
stored = store_chunks('test_repo', embedded)
print(f'Chunks stored: {stored}')

# Test 3 — search
results = search('test_repo', embed_text('authenticate a user'), top_k=2)
print('Search results:')
for r in results:
    print(f'  {r["name"]} — score: {r["score"]}')

print(f'Repos in DB: {list_repos()}')