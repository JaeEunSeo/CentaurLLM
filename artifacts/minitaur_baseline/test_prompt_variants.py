#!/usr/bin/env python3
"""Tests for unchanged pilot IDs and instruction-preserving prompt variants."""
import csv,re,unittest
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

class PromptVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=read(HERE/'pilot_contexts.csv');cls.rows=read(HERE/'pilot_contexts_v2.csv')
        cls.tok=Tokenizer.from_file(str(HERE/'model_assets'/'tokenizer.json'))
    def test_same_400_unique_context_ids_and_split(self):
        self.assertEqual(len(self.rows),400)
        self.assertEqual([r['unique_prompt_id'] for r in self.rows],[r['unique_prompt_id'] for r in self.old])
        for a,b in zip(self.old,self.rows):
            self.assertEqual(a['split'],b['split']);self.assertEqual(a['participant_group_id'],b['participant_group_id'])
    def test_instruction_prefix_is_original_prefix_before_game_one(self):
        for r in self.rows:
            m=re.search(r'(?m)^Game\s+1\.',r['full_prefix_prompt'])
            self.assertIsNotNone(m,r['unique_prompt_id'])
            self.assertEqual(r['task_instructions_prefix'],r['full_prefix_prompt'][:m.start()])
            self.assertEqual(r['game_local_with_instructions_prompt'],r['task_instructions_prefix']+r['game_local_prompt'])
    def test_prompt_variants_stop_before_current_response(self):
        for r in self.rows:
            self.assertTrue(r['full_prefix_prompt'].endswith('You press'))
            self.assertTrue(r['game_local_prompt'].endswith('You press'))
            self.assertTrue(r['game_local_with_instructions_prompt'].endswith('You press'))
            self.assertTrue(r['full_prefix_prompt'].endswith(r['game_local_prompt']))
            self.assertIn(r['target_human_choice'],{r['arm_a_original_label'],r['arm_b_original_label']})
            self.assertEqual(r['candidate_continuation_arm_a'],f" <<{r['arm_a_original_label']}>>")
            self.assertEqual(r['candidate_continuation_arm_b'],f" <<{r['arm_b_original_label']}>>")
    def test_all_variant_boundaries_and_roundtrips(self):
        columns=['full_prefix_prompt','game_local_prompt','game_local_with_instructions_prompt']
        for r in self.rows:
            for col in columns:
                text=r[col];p=self.tok.encode(text,add_special_tokens=True)
                self.assertEqual(self.tok.decode(p.ids,skip_special_tokens=True),text,r['unique_prompt_id'])
                for name in ['candidate_continuation_arm_a','candidate_continuation_arm_b']:
                    c=r[name];cids=self.tok.encode(c,add_special_tokens=False)
                    self.assertEqual(self.tok.decode(cids.ids,skip_special_tokens=True),c)
                    joined=self.tok.encode(text+c,add_special_tokens=True)
                    self.assertEqual(joined.ids,p.ids+cids.ids,(r['unique_prompt_id'],col,name))

if __name__=='__main__':unittest.main(verbosity=2)
