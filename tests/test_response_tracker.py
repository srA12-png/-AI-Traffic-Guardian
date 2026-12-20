import tempfile,unittest
from pathlib import Path
from src.response_tracker import register,apply,history,authenticate
class ResponseTests(unittest.TestCase):
 def test_lifecycle_and_replays(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/"db"
   register("incident","execution","agent","simulated",p)
   def update(stamp, status="completed", **fields):
    return apply(dict(id="execution",agent_id="agent",updated_at=stamp,status=status,
     extracted_data={"CCAI Response":fields}),p)
   self.assertTrue(update("2026-12-17T10:00:00Z"))
   self.assertEqual([r["status"] for r in history(p)],["completed"])
   self.assertTrue(update("2026-12-17T10:00:01Z",acknowledged="yes",dispatch_status="pending"))
   self.assertTrue(update("2026-12-17T10:00:02Z",acknowledged="yes",ambulance_available="yes",dispatch_status="reported",eta_minutes=12))
   self.assertFalse(update("2026-12-17T10:00:02Z"))
   self.assertFalse(update("2026-12-17T09:00:00Z"))
   for state in ("en_route","arrived"):
    update("2026-12-17T10:01:00Z" if state=="en_route" else "2026-12-17T10:02:00Z",dispatch_status=state)
   with self.assertRaises(ValueError):update("2026-12-17T10:03:00Z",ambulance_available="no",dispatch_status="reported")
   with self.assertRaises(ValueError):update("2026-12-17T10:03:00Z",eta_minutes=-1)
 def test_unanswered_unavailable_and_authentication(self):
  self.assertFalse(authenticate("wrong","a"*32))
  self.assertTrue(authenticate("a"*32,"a"*32))
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/"db"
   for key,status,fields in [("a","no-answer",{}),("b","completed",{"ambulance_available":"no"})]:
    register(key,key,"agent","simulated",p)
    apply(dict(id=key,agent_id="agent",updated_at="2026-12-17T10:00:00Z",status=status,extracted_data={"CCAI Response":fields}),p)
   self.assertEqual([r["status"] for r in history(p)],["no-answer","completed","unavailable"])
if __name__=="__main__":unittest.main()
