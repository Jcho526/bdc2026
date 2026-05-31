# 配置参数
sequence_length = 60
feature_num = '158+39'
config = {
    'sequence_length': sequence_length,
    'd_model': 256,
    'nhead': 8,
    'num_layers': 4,
    'dim_feedforward': 512,
    'batch_size': 4,
    'accumulation_steps': 4,    # Effective batch = 16
    'num_epochs': 60,           # More epochs with cosine annealing
    'learning_rate': 1e-4,      # Higher initial LR with warmup
    'dropout': 0.2,
    'feature_num': feature_num,
    'max_grad_norm': 5.0,

    # ---- Stock Embedding ----
    'stock_emb_dim': 32,

    # ---- GRU auxiliary encoder ----
    'gru_hidden': 128,

    # ---- Loss weights ----
    'pairwise_weight': 1.0,
    'base_weight': 1.0,
    'top5_weight': 2.0,
    'lambda_weight': 0.4,       # LambdaRank loss weight
    'ranking_weight': 0.6,      # WeightedRanking loss weight

    # ---- LR schedule ----
    'warmup_epochs': 5,
    'weight_decay': 1e-5,

    'output_dir': f'./model/{sequence_length}_{feature_num}_optimized',
    'data_path': './data',
}