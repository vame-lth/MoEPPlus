#This function generates a list of word count thresholds at which to save checkpoints during training. 
#The thresholds are set at 1 million word intervals up to 10 million, and then at 10 million word intervals up to 100 million, as per BabyLM evaluation requirements.
def make_babylm_thresholds():
    thresholds = []
    thresholds += [1_000_000 * i for i in range(1, 11)]
    thresholds += [10_000_000 * i for i in range(2, 11)]
    return sorted(set(thresholds))