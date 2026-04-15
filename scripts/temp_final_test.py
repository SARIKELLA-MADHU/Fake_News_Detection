import string
import difflib

def verify(claim, title):
    sim = difflib.SequenceMatcher(None, claim.lower(), title.lower()).ratio()
    c_words = claim.lower().translate(str.maketrans('', '', string.punctuation)).split()
    t_words = title.lower().translate(str.maketrans('', '', string.punctuation)).split()
    stop_words = {"the", "a", "an", "is", "are", "will", "be", "to", "of", "and", "in", "that", "it", "for", "on", "with", "as", "by", "at", "this", "but", "from", "they", "we", "he", "she", "his", "hers", "has", "have", "not", "been"}
    c_set = set(w for w in c_words if w not in stop_words and len(w) > 2)
    t_set = set(w for w in t_words if w not in stop_words and len(w) > 2)
    
    missing_tokens = c_set - t_set
    unmatched_count = 0
    for w in missing_tokens:
        if not any(w in tw or tw in w for tw in t_set):
            unmatched_count += 1
            
    penalty = unmatched_count * 0.35
    sim = max(0.0, sim - penalty)
    return sim

title = "Israel-Iran war LIVE updates: Donald Trump warns Iran boats breaching U.S. blockade will be ‘eliminated’"
claim_fake = "Donald Trump assures Iran boats breaching U.S. blockade will be ‘protected’"
claim_real = "Donald Trump warns Iran boats breaching U.S. blockade will be ‘eliminated’!"

print("Fake claim sim:", verify(claim_fake, title))
print("Real claim sim:", verify(claim_real, title))
