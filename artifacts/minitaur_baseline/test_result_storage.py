#!/usr/bin/env python3
import csv,tempfile,unittest
from pathlib import Path
from result_storage import ResultSink,append_failure,RESULT_FIELDS

class ResultStorageTests(unittest.TestCase):
    def test_incremental_write_resume_and_duplicate_prevention(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'results.csv';sink=ResultSink(p)
            row={'unique_prompt_id':'p1','prompt_variant':'full_prefix','inference_status':'ok','model_revision':'r1'}
            self.assertTrue(sink.write(row));self.assertFalse(sink.write(row));sink.close()
            resumed=ResultSink(p);self.assertIn(('p1','full_prefix'),resumed.completed)
            self.assertFalse(resumed.write(row));resumed.close()
            with p.open(newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),1)
    def test_schema_mismatch_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'old.csv';original='old_header\nold_value\n';p.write_text(original)
            with self.assertRaisesRegex(ValueError,'schema differs'):ResultSink(p)
            self.assertEqual(p.read_text(),original)
    def test_failed_contexts_append_independently(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'failed.csv';base={'unique_prompt_id':'p1','prompt_variant':'full_prefix','error_type':'OOM',
              'error_message':'cuda oom','model_id':'m','model_revision':'r','dtype':'bfloat16','device':'cuda','timestamp_utc':'t'}
            append_failure(p,base);append_failure(p,{**base,'unique_prompt_id':'p2'})
            with p.open(newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual([x['unique_prompt_id'] for x in rows],['p1','p2'])

if __name__=='__main__':unittest.main(verbosity=2)
