"""Software fixtures only: these tests are NOT collected action videos or results."""
import importlib.util
import json
import csv
import io
from contextlib import redirect_stdout
from unittest.mock import patch
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.core import LABELS,fill_short_gaps,preprocess,windows,validate_manifest,baseline_class,load_npz


class PipelineTests(unittest.TestCase):
    def test_bounded_gaps_only(self):
        points=np.broadcast_to(np.arange(20)[:,None,None],(20,33,3)).astype(float).copy()
        points[0]=np.nan; points[3:5]=np.nan; points[9:14]=np.nan
        result=fill_short_gaps(points,3)
        self.assertTrue(np.isnan(result[0]).all())
        self.assertTrue(np.isnan(result[9:14]).all())
        np.testing.assert_allclose(result[3:5,0,0],[3,4])

    def test_visibility_and_long_failure_rejected(self):
        with self.assertRaises(ValueError):
            preprocess(np.ones((40,33,3)),np.zeros((40,33)),25)

    def test_no_ground_anchoring(self):
        points=np.ones((70,33,3)); points[:,:,1]=np.arange(70)[:,None]/25
        result,valid=preprocess(points,np.ones((70,33)),25,smooth=False)
        np.testing.assert_array_equal(result,points)
        self.assertTrue(valid.all())

    def test_windows_never_cross_long_gap(self):
        points=np.ones((100,33,3)); valid=np.ones(100,dtype=bool); valid[35:55]=False
        sequence,spans=windows(points,valid,25)
        self.assertEqual(sequence.shape[1:],(30,99))
        self.assertTrue(all(end<35/25 or start>=55/25 for start,end in spans))

    def test_empty_manifest_blocks_training(self):
        with self.assertRaisesRegex(ValueError,'No approved'):
            validate_manifest([])

    def test_duplicate_source_blocks_leakage(self):
        row=dict(quality_status='approved',video_id='a',original_id='same',source_url='self_recorded',
                 author='participant_P01',license='consented',participant_id='P01',session_id='S01',
                 sha256='a'*64,keypoints_path='a.npz',class_name='squat',class_id='1',split='train',
                 rights_verified='yes',full_body_reviewed='yes')
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            validate_manifest([row,dict(row,video_id='b',split='val')],())

    def test_baseline_forward_backward(self):
        import torch
        torch.manual_seed(42)
        model=baseline_class()(num_classes=3)
        features=torch.randn(4,30,99)
        targets=torch.tensor([0,1,2,0])
        logits=model(features)
        self.assertEqual(tuple(logits.shape),(4,3))
        loss=torch.nn.functional.cross_entropy(logits,targets); loss.backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_savgol_preserves_linear_motion(self):
        points=np.broadcast_to(np.arange(70)[:,None,None]/25,(70,33,3)).copy()
        actual,valid=preprocess(points,np.ones((70,33)),25,smooth=True)
        np.testing.assert_allclose(actual,points,rtol=1e-10,atol=1e-10)
        self.assertTrue(valid.all())

    def test_training_checkpoint_reload_fixture_only(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from p3_train import train
        import torch
        generator=np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); dataset=root/'fixture.npz'
            arrays={}
            for split in ['train','val']:
                arrays['X_'+split]=generator.normal(size=(6,30,99)).astype(np.float32)
                arrays['y_'+split]=np.array([0,1,2,0,1,2],dtype=np.int64)
                arrays['ids_'+split]=np.array([f'{split}_{index}' for index in range(6)])
            np.savez(dataset,**arrays,mean=np.zeros((1,1,99),dtype=np.float32),scale=np.ones((1,1,99),dtype=np.float32))
            dataset.with_suffix('.json').write_text(json.dumps({'length':30,'labels':LABELS}))
            with redirect_stdout(io.StringIO()):
                train(dataset,root/'run',epochs=1,diagnosis='SOFTWARE FIXTURE ONLY',change='Checkpoint roundtrip')
            state=torch.load(root/'run/best_mlp.pth',weights_only=True)
            self.assertEqual(state['epoch'],1)
            self.assertTrue((root/'run/validation_confusion_matrix.png').exists())
            self.assertTrue((root/'run/training_curves.png').exists())

    def test_builder_uses_train_stats_and_never_opens_test(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        import p2_dataset
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); rows=[]
            for split,offset in [('train',0),('val',1000),('test',2000)]:
                for label,name in enumerate(['jumping_jack','squat','lunge']):
                    video=f'{split}_{label}'
                    row=dict(quality_status='approved',video_id=video,original_id=video,
                        source_url='software_fixture',author='fixture',license='fixture',
                        participant_id='fixture_'+split,session_id=split,sha256=video,keypoints_path=video+'.npz',
                        class_name=name,class_id=label,split=split,rights_verified='yes',full_body_reviewed='yes')
                    rows.append(row)
                    if split!='test':
                        points=np.broadcast_to((np.arange(60)/25+offset+label)[:,None,None],(60,33,3)).copy()
                        np.savez(root/(video+'.npz'),positions=points,visibility=np.ones((60,33)),fps=25,
                                 source_sha256=video)
            manifest=root/'manifest.csv'
            with manifest.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            with patch.object(p2_dataset,'ROOT',root):
                p2_dataset.build(manifest,root/'dataset.npz')
            data=load_npz(root/'dataset.npz')
            self.assertLess(float(data['mean'].max()),5)
            np.testing.assert_allclose(data['X_train'].mean(axis=(0,1)),0,atol=2e-6)
            self.assertGreater(float(data['X_val'].mean()),100)


    def test_synchronized_views_cannot_leak_participants(self):
        row=dict(quality_status='approved',video_id='front',original_id='front_source',
                 source_url='fixture',author='fixture',license='fixture',participant_id='P01',
                 session_id='S01',sha256='a'*64,keypoints_path='a.npz',class_name='lunge',
                 class_id='2',split='train',rights_verified='yes',full_body_reviewed='yes')
        second=dict(row,video_id='side',original_id='side_source',sha256='b'*64,split='test')
        with self.assertRaisesRegex(ValueError,'Participant leakage'):
            validate_manifest([row,second],())


if __name__=='__main__': unittest.main()
