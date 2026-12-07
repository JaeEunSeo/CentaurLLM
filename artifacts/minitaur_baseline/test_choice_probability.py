#!/usr/bin/env python3
"""Synthetic causal-LM fixture tests; these are not Minitaur inference tests."""
import math,unittest
from choice_probability import first_divergence,restricted_softmax,sequence_choice_probabilities

def log_probs(logits):
    m=max(logits);z=m+math.log(sum(math.exp(x-m) for x in logits));return [x-z for x in logits]

class TinyCausalLM:
    """Deterministic next-token model with an immutable tuple KV-cache stand-in."""
    def __init__(self):self.calls=0
    def logits(self,context):
        self.calls+=1;last=context[-1]
        x=[-4.0]*8
        if last==1: x[2]=2.0;x[3]=2.0;x[0]=-6.0
        elif last==2: x[4]=2.5
        elif last==3: x[4]=-1.0
        else:
            x=[-3.0+0.07*((i+2*last+len(context))%8) for i in range(8)];x[1]=2.0
        return x
    def step(self,input_ids,past=()):
        context=tuple(past)+tuple(input_ids)
        return self.logits(context),context

def naive_sequence_logprob(model,prompt,candidate):
    total=0.0
    for i,token in enumerate(candidate):
        lp=log_probs(model.logits(tuple(prompt)+tuple(candidate[:i])))
        total+=lp[token]
    return total

def cached_pair(model,prompt,a,b):
    logits,cache=model.step(prompt)
    k=first_divergence(a,b);la=lb=0.0
    for tok in a[:k]:
        lp=log_probs(logits);la+=lp[tok];lb+=lp[tok];logits,cache=model.step([tok],cache)
    lp=log_probs(logits);ia,ib=a[k],b[k]
    branch_probs=restricted_softmax(logits[ia],logits[ib]);mass=math.exp(lp[ia])+math.exp(lp[ib])
    la+=lp[ia];lb+=lp[ib]
    def rest(branch,tail):
        score=0.0
        if not tail:return score
        next_logits,next_cache=model.step([branch],cache)
        for j,tok in enumerate(tail):
            score+=log_probs(next_logits)[tok]
            if j+1<len(tail):next_logits,next_cache=model.step([tok],next_cache)
        return score
    la+=rest(ia,a[k+1:]);lb+=rest(ib,b[k+1:])
    return la,lb,branch_probs,mass

class ChoiceProbabilityTests(unittest.TestCase):
    def test_branch_and_sequence_probabilities_are_distinct_quantities(self):
        p_a,p_b=restricted_softmax(0.0,0.0)
        s_a,s_b=sequence_choice_probabilities(-0.2,-2.1)
        self.assertAlmostEqual(p_a,0.5);self.assertAlmostEqual(p_b,0.5)
        self.assertAlmostEqual(s_a+s_b,1.0);self.assertGreater(s_a,p_a)

    def test_kv_cached_scores_match_naive_teacher_forcing(self):
        prompt=[0,1];candidate_a=[7,2,4];candidate_b=[7,3,4]
        naive=TinyCausalLM();n_a=naive_sequence_logprob(naive,prompt,candidate_a);n_b=naive_sequence_logprob(naive,prompt,candidate_b)
        cached=TinyCausalLM();c_a,c_b,branch,mass=cached_pair(cached,prompt,candidate_a,candidate_b)
        self.assertAlmostEqual(n_a,c_a,places=12);self.assertAlmostEqual(n_b,c_b,places=12)
        self.assertAlmostEqual(sum(branch),1.0,places=12)
        self.assertGreater(mass,0.0);self.assertLessEqual(mass,1.0)
        self.assertLess(cached.calls,naive.calls,'common-prefix KV reuse should avoid redundant next-token forwards')

    def test_first_divergence(self):
        self.assertEqual(first_divergence([8,10,11],[8,10,12]),2)
        self.assertEqual(first_divergence([8,10],[8,10]),2)

if __name__=='__main__':unittest.main(verbosity=2)
