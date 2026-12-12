"""UCF101 filename and leakage tests; no action-performance claims."""
import unittest
from utils.ucf101 import parse_video, validate_source_groups


class UCFTests(unittest.TestCase):
    def test_classes(self):
        for action, label in [('JumpingJack', 0), ('BodyWeightSquats', 1), ('Lunges', 2)]:
            self.assertEqual(parse_video(f'v_{action}_g01_c01.avi')['class_id'], label)

    def test_clips_share_group_not_person(self):
        first = parse_video('v_JumpingJack_g01_c01.avi')
        second = parse_video('v_JumpingJack_g01_c02.avi')
        self.assertEqual(first['source_group'], second['source_group'])
        self.assertEqual(first['participant_identity'], 'not_provided_by_dataset')

    def test_group_leakage(self):
        with self.assertRaisesRegex(ValueError, 'Source-group leakage'):
            validate_source_groups([{'source_group': 'UCF101:JumpingJack:g01', 'split': split}
                                    for split in ['train', 'test']])

    def test_group_number_is_class_scoped(self):
        validate_source_groups([{'source_group': f'UCF101:{action}:g01', 'split': split}
                                for action, split in [('JumpingJack', 'train'), ('Lunges', 'val')]])

    def test_bad_name(self):
        for name in ['v_JumpingJack_g26_c01.avi', 'v_ArmRaise_g01_c01.avi', 'unknown.mp4']:
            with self.assertRaises(ValueError):
                parse_video(name)

    def test_missing_group_column_cannot_bypass_guard(self):
        with self.assertRaisesRegex(ValueError, 'Source-group leakage'):
            validate_source_groups([
                {'video_id': 'v_Lunges_g08_c01', 'split': 'train'},
                {'video_id': 'v_Lunges_g08_c02', 'split': 'test'}])

    def test_wrong_group_metadata_rejected(self):
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            validate_source_groups([{'video_id': 'v_Lunges_g08_c01', 'split': 'train',
                                     'source_group': 'UCF101:Lunges:g09'}])
