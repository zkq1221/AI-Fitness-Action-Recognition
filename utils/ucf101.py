"""UCF source groups are not participant identities or independent clips."""
from pathlib import Path
import re

CLASSES = {'JumpingJack': ('jumping_jack', 0),
           'BodyWeightSquats': ('squat', 1), 'Lunges': ('lunge', 2)}


def parse_video(path):
    match = re.fullmatch(r'v_(JumpingJack|BodyWeightSquats|Lunges)_g(\d{2})_c(\d{2})\.avi', Path(path).name)
    if not match:
        raise ValueError('Not a supported UCF101 video filename')
    action, group, clip = match.groups()
    if not 1 <= int(group) <= 25 or int(clip) < 1:
        raise ValueError('Invalid UCF101 group or clip')
    name, label = CLASSES[action]
    return {'class_name': name, 'class_id': label, 'source_group': f'UCF101:{action}:g{group}',
            'clip_id': clip, 'participant_identity': 'not_provided_by_dataset'}


def validate_source_groups(rows):
    """Reject same-source cross-partition clips independently of participant IDs."""
    assignments = {}
    for row in rows:
        group = row.get('source_group')
        video_id = row.get('video_id', '')
        if any(video_id.startswith('v_'+action+'_g') for action in CLASSES):
            derived = parse_video(video_id if video_id.endswith('.avi') else video_id+'.avi')['source_group']
            if group and group != derived:
                raise ValueError('Source-group metadata disagrees with UCF filename')
            group = derived
        if not group:
            continue
        if group in assignments and assignments[group] != row['split']:
            raise ValueError(f'Source-group leakage across splits: {group}')
        assignments[group] = row['split']
