from pathlib import Path
import tempfile
import unittest
from PIL import Image
from streamlit.testing.v1 import AppTest


class PresentationTests(unittest.TestCase):
    def test_gallery_pages_and_severity_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'evidence').mkdir()
            for i in range(25):
                Image.new('RGB',(24,16)).save(root/'evidence'/f'video101_{i}_MODERATE.jpg')
            app=AppTest.from_string(f'''
from pathlib import Path
from src.dashboard_ui import show_gallery
show_gallery([(Path({str(root)!r}),{{}},[])],None)
''').run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get('image')),24)
            app.button(key='next_evidence_page').click().run()
            self.assertEqual(app.session_state['evidence_page'],1)
            self.assertEqual(len(app.get('image')),1)
            self.assertTrue(app.button(key='next_evidence_page').disabled)
            app.button(key='previous_evidence_page').click().run()
            self.assertEqual(len(app.get('image')),24)
            app.selectbox[1].set_value('MODERATE').run()
            self.assertEqual(len(app.get('image')),24)
            self.assertFalse(app.exception)

    def test_attention_sound_once_per_incident_and_visual_fallback(self):
        app=AppTest.from_string('''
from src.attention_alert import notify_incident
alert=dict(incident_id='test',severity='SERIOUS',timestamp_sec=3.2)
notify_incident(alert)
notify_incident(alert)
notify_incident(dict(incident_id='normal',severity='NORMAL',timestamp_sec=4))
''').run()
        self.assertEqual(len(app.get('audio')),1)
        self.assertEqual(len(app.warning),1)
        app.run()
        self.assertEqual(len(app.get('audio')),0)
