class TrainConfig:
    model_dim = 384
    seq_len = 512
    batch_size = 16
    epochs = 10
    lr = 3e-4
    weight_decay = 0.1
    warmup_steps = 800
    grad_accum_steps = 1
    save_every = 1000           
    device = "cpu"    
    logging_steps = 100    
    fp16 = False
    save_tensors = False     
    optimizer = "adamw_torch"
    scheduler = "cosine"
