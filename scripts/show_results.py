"""Read the saved decisions without inference, training or video access."""
import hashlib
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((root / name).read_text(encoding='utf-8'))
s = read('self_test.json')
sel = read('results/course_v4/selection.json')
digest = hashlib.sha256((root / sel['checkpoint']).read_bytes()).hexdigest()
if digest != sel['checkpoint_sha256'] or digest != s['checkpoint_sha256']:
    raise ValueError('Checkpoint hash mismatch')
print('Frozen E07 / saved UCF101 cumulative test')
ucf = read('results/course_v4/final_test_update/combined_test_predictions.json')
for row in ucf:
    print(row['video_id'], s['classes'][row['true']], '=>', s['classes'][row['predicted']], format(row['confidence'], '.2%'))
print('Correct', sum(row['correct'] for row in ucf), '/', len(ucf))
print('Self recordings / saved independent evaluation')
for row in s['records']:
    score = 'N/A' if row['confidence'] is None else format(row['confidence'], '.2%')
    print(row['video_id'], row['truth'], '=>', row['predicted'] or 'QUALITY REJECT', score, 'valid', row['valid_frames'], '/', row['frames'])
print('Classified accuracy', format(s['classified_accuracy'], '.2%'))
print('All attempts correctly recognized', format(s['end_to_end_success'], '.2%'))
