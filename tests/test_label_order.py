"""Synthetic structural checks for arm-label order; no study prompts or outcomes."""
import csv, json, sys, tempfile, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from centaur_pipeline.label_order import inspect_arm_label_order
from scripts.validate_arm_label_order import validate_contexts


class ArmLabelOrderTests(unittest.TestCase):
    def test_valid_a_b_and_non_a_b_order_before_game_one(self):
        self.assertEqual(inspect_arm_label_order('The arms are labeled A and B.\nGame 1.', 'A','B')['status'],'validated')
        self.assertEqual(inspect_arm_label_order('The arms are labeled F and J.\nGame 1.', 'F','J')['status'],'validated')

    def test_reversed_missing_ambiguous_and_mismatched_labels_fail_closed(self):
        self.assertEqual(inspect_arm_label_order('Arms are labeled B and A.\nGame 1.','A','B')['status'],'reversed')
        self.assertEqual(inspect_arm_label_order('Choose one arm.\nGame 1.','A','B')['status'],'missing')
        self.assertEqual(inspect_arm_label_order('Arms labeled A and B; also labeled C and D.\nGame 1.','A','B')['status'],'ambiguous')
        self.assertEqual(inspect_arm_label_order('Arms labeled X and Y.\nGame 1.','A','B')['status'],'mismatch')
        self.assertEqual(inspect_arm_label_order('Arms labeled A and A.\nGame 1.','A','B')['status'],'ambiguous')

    def test_game_body_labels_do_not_replace_missing_instruction_labels(self):
        self.assertEqual(inspect_arm_label_order('Game 1. The arms are labeled A and B.','A','B')['status'],'missing')

    def test_aggregate_report_passes_only_all_valid_rows_and_contains_no_ids(self):
        fields=['unique_prompt_id','split','full_prefix_prompt','arm_a_original_label','arm_b_original_label']
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'contexts.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                w.writerow({'unique_prompt_id':'synthetic-secret-id','split':'Feature Validation',
                    'full_prefix_prompt':'Arms labeled F and J.\nGame 1.','arm_a_original_label':'F','arm_b_original_label':'J'})
            report=validate_contexts(path,'Feature Validation')
            self.assertEqual(report['status'],'PASS')
            self.assertEqual(report['n_rows'],1)
            self.assertNotIn('synthetic-secret-id',json.dumps(report))


if __name__=='__main__':unittest.main(verbosity=2)
