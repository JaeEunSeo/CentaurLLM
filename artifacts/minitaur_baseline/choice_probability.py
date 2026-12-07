"""Pure probability calculations shared by the evaluator and synthetic tests."""
import math

def logsumexp(values):
    m=max(values)
    return m+math.log(sum(math.exp(x-m) for x in values))

def log_softmax_values(values):
    z=logsumexp(values)
    return [x-z for x in values]

def restricted_softmax(logit_a,logit_b):
    la,lb=log_softmax_values([float(logit_a),float(logit_b)])
    return math.exp(la),math.exp(lb)

def sequence_choice_probabilities(logprob_a,logprob_b):
    la,lb=log_softmax_values([float(logprob_a),float(logprob_b)])
    return math.exp(la),math.exp(lb)

def first_divergence(ids_a,ids_b):
    i=0
    while i<min(len(ids_a),len(ids_b)) and ids_a[i]==ids_b[i]: i+=1
    return i

def vocabulary_mass(log_probs,token_id_a,token_id_b):
    """Mass at a single next-token decision assigned to two distinct choice tokens."""
    if token_id_a==token_id_b: raise ValueError('candidate tokens have not diverged')
    return math.exp(log_probs[token_id_a])+math.exp(log_probs[token_id_b])
