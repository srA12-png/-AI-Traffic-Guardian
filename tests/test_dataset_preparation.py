import unittest
from train.compile_reviewed_data import source_splits

class SourceSplitTests(unittest.TestCase):
 def test_shared_camera_and_video_never_cross_splits(self):
  rows=[dict(id=str(i),camera_id=f'camera_{i}',original_video_id=f'video_{i}') for i in range(8)]
  rows.extend([dict(id='copy',camera_id='camera_0',original_video_id='another_video'),dict(id='shared-video',camera_id='camera_7',original_video_id='video_1')])
  splits=source_splits(rows)
  self.assertEqual(splits['0'],splits['copy'])
  self.assertEqual(splits['1'],splits['7'])
  self.assertEqual(splits['7'],splits['shared-video'])
  self.assertEqual(set(splits.values()),{'train','validation','test'})
 def test_unknown_identity_blocks_training(self):
  with self.assertRaises(ValueError):source_splits([dict(id='x',camera_id=None,original_video_id='a')])
 def test_one_camera_cannot_become_three_independent_splits(self):
  with self.assertRaises(ValueError):source_splits([dict(id=str(i),camera_id='same',original_video_id=str(i)) for i in range(9)])

if __name__=='__main__':unittest.main()
