"""Live Builder HTTP smoke test with a disposable synthetic scene and local mock LLM."""
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

received = []

class MockLLM(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        received.append(body)
        response = {'scenes': [{'scene': 1, 'story_slice': 'A performer enters a room.', 'spot': 'Room',
            'mood': 'calm', 'performance': 'story', 'continues': False, 'continuation': 'They stop.',
            'cast': ['Performer'], 'performer': '', 'interaction': '', 'director_note': 'A quiet arrival.',
            'video_note': 'A slow push follows the performer.', 'planning_note': 'The door remains open.'}]}
        data = json.dumps({'choices': [{'message': {'role': 'assistant', 'content': json.dumps(response)}}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

server = HTTPServer(('127.0.0.1', 0), MockLLM)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    payload = {
        'text_runner': 'own_server', 'own_server_url': f'http://127.0.0.1:{server.server_port}/v1',
        'own_server_model': 'synthetic-test', 'own_server_timeout': 60,
        'scenes': [{'id': 'scene1', 'start': 0, 'end': 4, 'lyrics': 'A line'}],
        'story_layer': {'story_flow_version': 2,
            'story_book': {'title': 'Test', 'premise': 'A performer enters.', 'chapters': [
                {'id': 'ch1', 'title': 'Arrival', 'setting_id': 'set1', 'paragraphs': ['A performer enters.']}]},
            'story_settings': [{'id': 'set1', 'name': 'Room', 'look': ''}],
            'story_acts': [{'id': 'act1', 'chapter_id': 'ch1', 'title': 'Enter', 'summary': 'Enter.',
                            'scene_ids': ['scene1'], 'cast_ids': ['performer']}]},
        'reference_builder': {'subjects': [{'id': 'performer', 'name': 'Performer'}]},
        'act_id': 'act1', 'scene_ids': ['scene1'],
    }
    req = urllib.request.Request('http://127.0.0.1:8188/vrgdg/storyboard/story_mode/plan',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=90) as response:
        result = json.load(response)
    expected = {'timeline_note': 'A quiet arrival.', 'i2v_notes': 'A slow push follows the performer.',
                'notes': 'The door remains open.'}
    assert received, 'The mock LLM did not receive a request'
    assert result['scene_note_updates']['scene1'] == expected, result
    assert not result['scene_note_warnings'], result
    print('PASS: live Builder plan route requested and returned all three synthetic notes; no project saved.')
finally:
    server.shutdown()
    server.server_close()
    thread.join()
